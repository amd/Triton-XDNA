"""The vision encoder with the four GEMMs of every ViT block on the NPU.

The GEMMs (qkv, attention output, fc1 with its bias and GELU, fc2) are ops
of the superkernel in vision_gemm.py, built as one device per slice size. The
iGPU keeps the rest: the LayerNorm and bfp16 packing of A (`_pack_a`), rotary,
attention, and the epilogues that add biases, residuals and fc2's four
partial sums (`_epilogue`). All hand-off buffers are SharedBuffers (XRT
pages mapped into HIP), so nothing is copied between the two devices.

Rows go to the NPU in slices of 4096, 2048 or 1024 (whichever takes the least
NPU time for the image; a device per slice size, since a slice size is a
different runtime sequence). Above 1024 rows the rows are split in two halves
of whole slices, so that one half's GEMMs run on the NPU while the iGPU works
on the other half's attention and epilogues.

`submit(patches, grids)` returns a Future of (embeddings, deepstack features).
"""

import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
import time

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from omni_igpu.launch import launch

from . import nn, npu_c2w
from .vision_gemm import GemmShape, vision_gemm

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEDULE = os.path.join(HERE, "..", "transform_vision_gemm_aie2p.mlir")
SLICES = (4096, 2048, 1024)
# relative NPU cost of a layer's 7 GEMM runs per slice size; only their ratios
# matter: they pick the slice size
LAYER_US = {4096: 7856, 2048: 4620, 1024: 3012}
K1, NK = 1152, 18  # K of every op (fc2 in chunks of K1) and its K steps
QLD = 74  # fc1's output row: 72 K steps + 2 spare
UNIT = 4608
PNS = dict(qkv=7, o=3, fc2=3)  # column passes (N / 512)
NREAL = dict(qkv=3456, o=1152, fc2=1152)
OPS = [("qkv", "qkv", 0), ("o", "o", 0), ("fc1", "fc1", 0)] + [
    (f"fc2_{q}", "fc2", q) for q in range(4)
]
SHAPES = {
    ms: {g: GemmShape(g, ms) for g in ("qkv", "o", "fc1", "fc2")} for ms in SLICES
}


def a_bytes(ms):
    return ms // 64 * NK * 4608


def q_bytes(ms):
    return ms * QLD * 72


def c_bytes(g, ms):
    return PNS[g] * (ms // 512) * 8 * 16 * UNIT


def plan_rows(n):
    """(slice rows, padded rows) for n rows: the least NPU time, ties to the
    bigger slice."""
    ms = min(SLICES, key=lambda m: (-(-n // m) * LAYER_US[m], -m))
    return ms, -(-n // ms) * ms


def plan_split(n):
    """(slice rows, padded rows) for the split: at least 2 slices."""
    ms = min(SLICES, key=lambda m: (max(2, -(-n // m)) * LAYER_US[m], -m))
    return ms, max(2, -(-n // ms)) * ms


def slice_of(mt):
    """The slice size of `mt` padded rows (plan_rows' choice)."""
    return next(m for m in SLICES if mt % m == 0)


def _wait(run):
    """Wait for an XRT run, polling without a sleep and without the GIL."""
    import triton.backends.amd_triton_npu.multilaunch as ML

    while True:
        st = int(run.state())
        if st not in ML._PENDING_STATES:
            break
        time.sleep(0)
    if st != ML._COMPLETED_STATE:
        raise RuntimeError(f"NPU run ended in state {run.state()}")


@triton.jit
def _pack_a(
    X,
    S_X,
    LW,
    LB,
    OUT,
    n,
    KREAL,
    eps,
    MODE: tl.constexpr,
    KB_PER: tl.constexpr,
    SLR: tl.constexpr,
):
    """A's bfp16 tiles (vision_gemm's layout) for 32 rows x KB_PER K steps.
    MODE 0: LayerNorm(X) with weights LW / LB, X f32; MODE 1: X bf16 as it is.
    Rows >= n are zero."""
    blk = tl.program_id(0)
    t = tl.arange(0, 32)[:, None, None]
    cg = tl.arange(0, 8)[None, :, None]
    e = tl.arange(0, 8)[None, None, :]
    rows = blk * 32 + t
    rok = rows < n
    if MODE == 0:
        cc = tl.arange(0, 64)[None, :]
        r2 = blk * 32 + tl.arange(0, 32)[:, None]
        ok2 = r2 < n
        s = tl.zeros([32, 64], tl.float32)
        for kb in range(0, 18):
            s += tl.load(X + r2 * S_X + kb * 64 + cc, mask=ok2, other=0.0)
        mean = tl.sum(s, 1) / KREAL
        s = tl.zeros([32, 64], tl.float32)
        for kb in range(0, 18):
            d = (
                tl.load(X + r2 * S_X + kb * 64 + cc, mask=ok2, other=0.0)
                - mean[:, None]
            )
            s += d * d
        rstd = tl.rsqrt(tl.sum(s, 1) / KREAL + eps)
        mean3 = tl.reshape(mean, [32, 1, 1])
        rstd3 = tl.reshape(rstd, [32, 1, 1])
    # block (i, j, r) x (cg, e): row t = i*16 + j*8 + r, column cg*8 + e; in a
    # tile, row block pair i takes 2304 bytes and its 32-row half h starts
    # 1152 bytes later: byte = 9 * (((i*8 + cg)*2 + j)*8 + r) + (i + h)*1152
    i = t // 16
    j = (t // 8) % 2
    r = t % 8
    bpos = ((i * 8 + cg) * 2 + j) * 8 + r
    t2 = tl.arange(0, 32)[:, None]
    bpos2 = (
        ((t2 // 16) * 8 + tl.arange(0, 8)[None, :]) * 2 + (t2 // 8) % 2
    ) * 8 + t2 % 8
    r0 = blk * 32
    sl = r0 // SLR
    rl = r0 % SLR
    pm = rl // 512
    c = (rl % 512) // 64
    hh = (rl % 64) // 32
    for q in range(0, KB_PER):
        kb = tl.program_id(1) * KB_PER + q
        col = kb * 64 + cg * 8 + e
        if MODE == 0:
            x = tl.load(X + rows * S_X + col, mask=rok, other=0.0)
            x = (x - mean3) * rstd3 * tl.load(LW + col) + tl.load(LB + col)
            x = tl.where(rok, x, 0.0)
        else:
            x = tl.load(X + rows * S_X + col, mask=rok, other=0.0).to(tl.float32)
        ex = ((x.to(tl.uint32, bitcast=True) >> 23) & 0xFF).to(tl.int32)
        e2 = tl.max(ex, 2)
        e3 = e2[:, :, None]
        inv = tl.where(e3 >= 7, tl.exp2((133 - tl.maximum(e3, 7)).to(tl.float32)), 0.0)
        m = libdevice.rint(x * inv)
        over2 = tl.max(tl.abs(m), 2) > 127.0
        m = tl.where(over2[:, :, None], libdevice.rint(x * inv * 0.5), m)
        e2 = tl.where(over2, e2 + 1, e2)
        m = tl.minimum(tl.maximum(m, -128.0), 127.0)
        tile = (
            OUT
            + sl * (SLR // 64 * 18 * 4608)
            + ((pm * 8 + c) * 18 + kb) * 4608
            + hh * 1152
        )
        tl.store(tile + bpos2 * 9 + (t2 // 16) * 1152, tl.minimum(e2, 255).to(tl.uint8))
        tl.store(
            tile + bpos * 9 + i * 1152 + 1 + e,
            m.to(tl.int32).to(tl.int8).to(tl.uint8, bitcast=True),
        )


@triton.jit
def _epilogue(
    O,
    BIAS,
    OUT,
    S_O,
    n,
    NREAL,
    PN,
    NCHUNK,
    CHUNK,
    SL,
    RES: tl.constexpr,
    SLR: tl.constexpr,
):
    """O: the GEMM's C (bf16; a unit is 2304 elements), slices SL elements
    apart. A program: one 32-row stripe x 128 columns. RES 0: OUT = O + bias;
    RES 1: OUT += the sum of NCHUNK outputs (CHUNK apart) + bias, in f32."""
    pid = tl.program_id(0)
    ncb = PN * 4
    cbk = pid % ncb
    r0 = (pid // ncb) * 32
    sl = r0 // SLR
    rl = r0 % SLR
    pm = rl // 512
    c = (rl % 512) // 64
    hh = (rl % 64) // 32
    pn = cbk // 4
    r = cbk % 4
    t = tl.arange(0, 32)[:, None]
    mb = t // 8
    rr = t % 8
    col = tl.arange(0, 128)[None, :]
    j = col // 64
    nb = (col % 64) // 8
    cc = col % 8
    unit = (((pn * (SLR // 512) + pm) * 8 + c) * 4 + r) * 4 + hh * 2 + j
    off = sl * SL + unit * 2304 + ((nb * 4 + mb) * 8 + rr) * 8 + cc
    rows = r0 + t
    cols = cbk * 128 + col
    ok = (rows < n) & (cols < NREAL)
    v = tl.load(BIAS + cols, mask=cols < NREAL, other=0.0) + tl.zeros(
        [32, 128], tl.float32
    )
    for q in range(0, NCHUNK):
        v += tl.load(O + q * CHUNK + off, mask=ok, other=0.0).to(tl.float32)
    o = OUT + rows * S_O + cols
    if RES:
        v += tl.load(o, mask=ok, other=0.0)
    tl.store(o, v.to(OUT.dtype.element_ty), mask=ok)


def _source_key():
    """What a built device depends on: the superkernel, its schedule and the
    compiler."""
    h = hashlib.sha256()
    for f in (os.path.join(HERE, "vision_gemm.py"), SCHEDULE):
        with open(f, "rb") as fh:
            h.update(fh.read())
    for pkg in ("triton-xdna", "mlir-air"):
        try:
            h.update(importlib.metadata.version(pkg).encode())
        except importlib.metadata.PackageNotFoundError:
            h.update(pkg.encode())
    return h.hexdigest()[:16]


def _op_args(ms, g, q):
    """(arguments, constexprs) of op `g` (chunk q for fc2) at slices of ms
    rows. The buffers are placeholders: only their element types matter."""
    m = SHAPES[ms][g]
    a_ld, a_k0 = (QLD, 18 * q) if g == "fc2" else (m.NK, 0)
    bufs = [torch.empty(1, dtype=torch.int8) for _ in range(4)]
    args = (*bufs, m.PM * m.PN, m.NK // 2, 1, m.FL)
    ce = dict(
        PM=m.PM,
        PN=m.PN,
        NKC=m.NK,
        STK=3072,
        OUT=m.FL,
        A_LD=a_ld,
        A_K0=a_k0,
        QLD=QLD,
        S=SCHEDULE,
    )
    return args, ce


def build_device(ms, cache_dir=None):
    """The device of the 7 ops at slices of ms rows: {xclbin, header, ops},
    ops the runtime arguments of each op's sequence. Built once per source
    key into `cache_dir` (default: under Triton's cache directory)."""
    from triton.backends.amd_triton_npu.config import config_context
    from triton.backends.amd_triton_npu.driver_scope import driver_scope
    from triton.backends.amd_triton_npu.fused_device import FusedDevice
    from triton.backends.amd_triton_npu.superkernel_jit import _aircc_options, read

    key = _source_key()
    cache_dir = cache_dir or os.path.join(triton.knobs.cache.dir, "qwen3_omni_vision")
    proj = os.path.join(cache_dir, f"{key}_m{ms}")
    done = os.path.join(proj, "built.json")
    if os.path.exists(done):
        with open(done) as f:
            return json.load(f)
    dev, opts = FusedDevice(f"vision_m{ms}", proj), None
    for name, g, q in OPS:
        args, ce = _op_args(ms, g, q)
        with driver_scope("npu"), config_context(compile_only=True):
            c = vision_gemm.warmup(*args, grid=(1, 1, 1), **ce)
        ttir = c.asm["ttsharedir"]
        ttir = ttir.decode() if isinstance(ttir, bytes) else ttir
        sk = read(ttir, os.path.join(proj, name), c.metadata.enable_fp_fusion)[0]
        opts = _aircc_options(sk.backend)
        dev.add_air(name, sk.module_text(opts["stack_size"]))
    xclbin, header = dev.compile(
        runtime_loop_tiling_sizes=(),
        extra_args=[*opts["feed_args"], *opts["extra_args"]],
        stack_size=opts["stack_size"],
    )
    ops = {}
    for name, g, _ in OPS:
        m = SHAPES[ms][g]
        ops[name] = (m.PM * m.PN, m.NK // 2, 1, m.FL)
    built = dict(xclbin=xclbin, header=header, ops=ops)
    with open(done, "w") as f:
        json.dump(built, f)
    return built


class _SharedDevice:
    """A built device on the runtime's NPU device (npu_c2w._NPU), whose
    buffers the iGPU shares; each op's instruction stream in a buffer of its
    own."""

    def __init__(self, built):
        import pyxrt
        from air.backend.txn_builder import TxnBuilder

        self.x = pyxrt
        self.dev = npu_c2w._NPU
        self.xb = pyxrt.xclbin(built["xclbin"])
        self.dev.register_xclbin(self.xb)
        self.ctx = pyxrt.hw_context(self.dev, self.xb.get_uuid())
        self.kern = pyxrt.kernel(self.ctx, "MLIR_AIE")
        txn = TxnBuilder(built["header"])
        self.ins = {}
        for op, rt in built["ops"].items():
            words = np.asarray(txn(f"seg_{op}", *rt), np.uint32)
            bo = pyxrt.bo(
                self.dev, words.nbytes, pyxrt.bo.cacheable, self.kern.group_id(1)
            )
            bo.write(words.tobytes(), 0)
            bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
            self.ins[op] = (bo, words.size)
        self.dummy = [self.bo(4096, i) for i in range(4)]

    def bo(self, nbytes, arg, data=None):
        nbytes = data.nbytes if data is not None else nbytes
        b = self.x.bo(
            self.dev,
            max(int(nbytes), 4096),
            self.x.bo.host_only,
            self.kern.group_id(3 + arg),
        )
        if data is not None:
            b.write(data.tobytes(), 0)
            b.sync(self.x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return b

    def start(self, op, a, w, c, q):
        ib, n = self.ins[op]
        return self.kern(
            3,
            ib,
            n,
            a,
            w,
            c if c is not None else self.dummy[2],
            q if q is not None else self.dummy[3],
        )


class NpuVision:
    def __init__(self, vision, max_rows=8192):
        from triton.backends.amd_triton_npu import shared

        assert npu_c2w._NPU is not None, "call npu_c2w.open_npu_first() first"
        assert max_rows % 4096 == 0
        self.v, self.max_rows = vision, max_rows
        D, F = vision.D, vision.blocks[0]["fc1_w"].shape[0]
        assert (D, F) == (1152, 4304), (D, F)
        t = time.time()
        self.devs = {ms: _SharedDevice(build_device(ms)) for ms in SLICES}
        self.dev = self.devs[4096]
        self.build_s = time.time() - t
        G = SHAPES[4096]  # the W layout does not depend on the slice size

        def sbuf(nbytes):
            return shared.zeros(
                nbytes, dtype=torch.uint8, device="xrt:0", share="hip:0"
            )

        ns = max_rows // 4096  # bytes per row do not depend on the slice size
        self.A = {"x": sbuf(ns * a_bytes(4096)), "a": sbuf(ns * a_bytes(4096))}
        self.Q = sbuf(ns * q_bytes(4096))
        self.C = {
            "qkv": sbuf(ns * c_bytes("qkv", 4096)),
            "o": sbuf(ns * c_bytes("o", 4096)),
            "fc2": sbuf(4 * ns * c_bytes("fc2", 4096)),
        }
        self.tA = {k: b.torch() for k, b in self.A.items()}
        self.tC = {k: b.torch().view(torch.bfloat16) for k, b in self.C.items()}
        self.qkv = torch.zeros(max_rows, 3456, dtype=torch.bfloat16, device="cuda")
        self.a = torch.zeros(max_rows, D, dtype=torch.bfloat16, device="cuda")
        self._sub = {}
        # weights, packed once on the host in vision_gemm's W layout
        self.w, self.bias = [], []
        f32 = lambda x: x.float().cpu().numpy()  # noqa: E731
        zeros = lambda m: np.zeros(m.N, np.float32)  # noqa: E731
        for blk in vision.blocks:
            lw = {}
            m = G["qkv"]
            W = np.zeros((m.K, m.N), np.float32)
            W[:, :3456] = f32(blk["qkv_w"]).T
            lw["qkv"] = self.dev.bo(0, 1, m.pack_wb(W, zeros(m)).reshape(-1))
            m = G["o"]
            W = np.zeros((m.K, m.N), np.float32)
            W[:, :D] = f32(blk["o_w"]).T
            lw["o"] = self.dev.bo(0, 1, m.pack_wb(W, zeros(m)).reshape(-1))
            m = G["fc1"]
            W = np.zeros((m.K, m.N), np.float32)
            W[:, :F] = f32(blk["fc1_w"]).T
            b = np.zeros(m.N, np.float32)
            b[:F] = f32(blk["fc1_b"])
            lw["fc1"] = self.dev.bo(0, 1, m.pack_wb(W, b).reshape(-1))
            m = G["fc2"]
            W2 = np.zeros((4 * K1, m.N), np.float32)
            W2[:F, :D] = f32(blk["fc2_w"]).T
            lw["fc2"] = [
                self.dev.bo(
                    0, 1, m.pack_wb(W2[q * K1 : (q + 1) * K1], zeros(m)).reshape(-1)
                )
                for q in range(4)
            ]
            self.w.append(lw)
            self.bias.append(
                {
                    k: blk[f"{k}_b"].float().cuda().contiguous()
                    for k in ("qkv", "o", "fc2")
                }
            )
        self.weights_s = time.time() - t - self.build_s
        self.stream = torch.cuda.Stream()
        self.pool = concurrent.futures.ThreadPoolExecutor(
            1, thread_name_prefix="npu-vision"
        )
        self.npu_seconds, self.npu_runs = 0.0, 0
        self._pending = []

    def _subbo(self, parent, off, size):
        import pyxrt

        k = (id(parent), off, size)
        if k not in self._sub:
            self._sub[k] = pyxrt.bo(parent.bo, size, off)
        return self._sub[k]

    def _submit(self, layer, g, gs, m, ms):
        """Start GEMM g's runs over rows [gs, gs + m) (whole slices of ms
        rows) without waiting: XRT runs a context's runs in order."""
        t = time.perf_counter()
        runs = []
        w = self.w[layer]
        dev, sa, sq = self.devs[ms], a_bytes(ms), q_bytes(ms)
        s0 = gs // ms
        for s in range(s0, s0 + m // ms):
            if g in ("qkv", "o"):
                a = self._subbo(self.A["x" if g == "qkv" else "a"], s * sa, sa)
                c = self._subbo(self.C[g], s * c_bytes(g, ms), c_bytes(g, ms))
                runs.append(dev.start(g, a, w[g], c, None))
            elif g == "fc1":
                a = self._subbo(self.A["x"], s * sa, sa)
                runs.append(
                    dev.start("fc1", a, w["fc1"], None, self._subbo(self.Q, s * sq, sq))
                )
            else:
                qs = self._subbo(self.Q, s * sq, sq)
                cb = c_bytes("fc2", ms)
                ns = self.max_rows // ms
                for q in range(4):
                    c = self._subbo(self.C["fc2"], (q * ns + s) * cb, cb)
                    runs.append(dev.start(f"fc2_{q}", qs, w["fc2"][q], c, None))
            self.npu_runs += 1
        self.npu_seconds += time.perf_counter() - t
        return runs

    def _waitall(self, runs):
        t = time.perf_counter()
        for r in runs[::-1]:  # the last first: the others are done by then
            _wait(r)
        self.npu_seconds += time.perf_counter() - t

    def _gemm(self, layer, g, mt, wait=True):
        """GEMM g over rows [0, mt); wait=True waits for every run started so
        far."""
        torch.cuda.current_stream().synchronize()
        self._pending += self._submit(layer, g, 0, mt, slice_of(mt))
        if wait:
            self._waitall(self._pending)
            self._pending = []

    def _pack_ln(self, h, w, b, gs, ng, mg, ms):
        out = self.tA["x"][gs // ms * a_bytes(ms) :]
        launch(_pack_a, (mg // 32, 3), h[gs:], h.stride(0), w, b, out, ng, K1, 1e-6,
               MODE=0, KB_PER=6, SLR=ms, num_warps=4)  # fmt: skip

    def _pack_attn(self, gs, ng, mg, ms):
        a = self.a[gs:]
        out = self.tA["a"][gs // ms * a_bytes(ms) :]
        launch(_pack_a, (mg // 32, 3), a, a.stride(0), a, a, out, ng, K1, 0.0,
               MODE=1, KB_PER=6, SLR=ms, num_warps=4)  # fmt: skip

    def _epi(self, g, out, gs, ng, mg, res, layer, ms):
        pn = PNS[g]
        ns = self.max_rows // ms
        sl = pn * (ms // 512) * 8 * 16 * 2304
        launch(_epilogue, ((mg // 32) * pn * 4,), self.tC[g][gs // ms * sl :], self.bias[layer][g],
               out[gs:], out.stride(0), ng, NREAL[g], pn, 4 if g == "fc2" else 1, ns * sl, sl,
               RES=res, SLR=ms, num_warps=4)  # fmt: skip

    @torch.no_grad()
    def __call__(self, patches, grids):
        n = patches.shape[0]
        assert n <= self.max_rows, (n, self.max_rows)
        if n > 1024:
            ms, M = plan_split(n)
            if M <= self.max_rows:
                return self._split(patches, grids, n, ms, M)
        return self._whole(patches, grids, n)

    def _whole(self, patches, grids, n):
        """All rows in one go, each GEMM waited for."""
        v = self.v
        dev = patches.device
        ms, mt = plan_rows(n)
        idx, wts, hw = v._positions(grids, dev)
        pos = nn.gather(v.pos_embed, idx, wts)
        h = nn.linear(
            patches.to(torch.float16),
            v.patch_w,
            v.patch_b,
            res=pos,
            out_dtype=torch.float32,
        )
        cu = [0]
        for t, gh, gw in grids:
            for _ in range(t):
                cu.append(cu[-1] + gh * gw)
        blocks = nn.varlen_blocks(cu, 64, dev)
        D, H, hd = v.D, v.heads, v.hd
        qkv, a = self.qkv[:n], self.a[:n]
        deep = []
        for i, b in enumerate(v.blocks):
            self._pack_ln(h, b["n1w"], b["n1b"], 0, n, mt, ms)
            self._gemm(i, "qkv", mt)
            self._epi("qkv", qkv, 0, n, mt, 0, i, ms)
            nn.rope_2d(qkv, hw, H, hd)
            nn.attention(
                qkv[:, :D],
                qkv[:, D : 2 * D],
                qkv[:, 2 * D : 3 * D],
                a,
                cu,
                H,
                hd,
                blocks,
            )
            self._pack_attn(0, n, mt, ms)
            self._gemm(i, "o", mt)
            self._epi("o", h, 0, n, mt, 1, i, ms)
            self._pack_ln(h, b["n2w"], b["n2b"], 0, n, mt, ms)
            self._gemm(
                i, "fc1", mt, wait=False
            )  # fc2 reads fc1's output: in order on the same context
            self._gemm(i, "fc2", mt)
            self._epi("fc2", h, 0, n, mt, 1, i, ms)
            if i in v.deepstack:
                deep.append(v._merge(h, v.mergers[v.deepstack.index(i)], post=True))
        return v._merge(h, v.merger, post=False), deep

    def _split(self, patches, grids, n, ms, M):
        """Two halves of whole slices of one padded buffer: one half's GEMMs
        run on the NPU while the iGPU works on the other's. Attention runs
        per batch of images once every row of the batch has its qkv, and a
        half's attention-output GEMM once all images touching it are done."""
        v = self.v
        dev = patches.device
        sizes = [gh * gw for t, gh, gw in grids for _ in range(t)]
        mA = min(max(ms, int(round(n / (2.0 * ms))) * ms), M - ms)
        G = [(0, mA, mA), (mA, n - mA, M - mA)]  # (row start, real rows, padded rows)
        cu_all = [0]
        for x in sizes:
            cu_all.append(cu_all[-1] + x)
        nimg = len(sizes)
        batches, i0 = [], 0
        for x, (gs, ng, mg) in enumerate(G):
            end = gs + ng
            i1 = i0
            while i1 < nimg and (cu_all[i1 + 1] <= end or x == len(G) - 1):
                i1 += 1
            if i1 > i0:
                s, e = cu_all[i0], cu_all[i1]
                cu = [c - s for c in cu_all[i0 : i1 + 1]]
                batches.append((s, e, cu, nn.varlen_blocks(cu, 64, dev)))
            else:
                batches.append(None)
            i0 = i1
        done_after, last = [], 0
        for b in batches:
            if b is not None:
                last = b[1]
            done_after.append(last)
        pack_after = [[] for _ in G]
        for y, (gs, ng, mg) in enumerate(G):
            for x in range(len(G)):
                if done_after[x] >= gs + ng:
                    pack_after[x].append(y)
                    break
        idx, wts, hw = v._positions(grids, dev)
        pos = nn.gather(v.pos_embed, idx, wts)
        h0 = nn.linear(
            patches.to(torch.float16),
            v.patch_w,
            v.patch_b,
            res=pos,
            out_dtype=torch.float32,
        )
        D, H, hd = v.D, v.heads, v.hd
        h = torch.zeros(M, D, dtype=torch.float32, device=dev)
        h[:n] = h0
        hwp = torch.zeros(M, 2, dtype=hw.dtype, device=dev)
        hwp[:n] = hw
        qkv, a = self.qkv, self.a
        st = torch.cuda.current_stream()
        deep = []
        nl = len(v.blocks)
        b0 = v.blocks[0]
        for gs, ng, mg in G:
            self._pack_ln(h, b0["n1w"], b0["n1b"], gs, ng, mg, ms)
        st.synchronize()
        r_qkv = [self._submit(0, "qkv", gs, mg, ms) for gs, ng, mg in G]
        for i, b in enumerate(v.blocks):
            r_o = [None] * len(G)
            for x, (gs, ng, mg) in enumerate(G):
                self._waitall(r_qkv[x])
                self._epi("qkv", qkv, gs, ng, mg, 0, i, ms)
                nn.rope_2d(qkv[gs : gs + ng], hwp[gs : gs + ng], H, hd)
                if batches[x] is not None:
                    s, e, cu, blocks = batches[x]
                    q = qkv[s:e]
                    nn.attention(
                        q[:, :D],
                        q[:, D : 2 * D],
                        q[:, 2 * D : 3 * D],
                        a[s:e],
                        cu,
                        H,
                        hd,
                        blocks,
                    )
                for y in pack_after[x]:
                    gy, ny, my = G[y]
                    self._pack_attn(gy, ny, my, ms)
                    st.synchronize()
                    r_o[y] = self._submit(i, "o", gy, my, ms)
            r_mlp = []
            for x, (gs, ng, mg) in enumerate(G):
                self._waitall(r_o[x])
                self._epi("o", h, gs, ng, mg, 1, i, ms)
                self._pack_ln(h, b["n2w"], b["n2b"], gs, ng, mg, ms)
                st.synchronize()
                r_mlp.append(
                    self._submit(i, "fc1", gs, mg, ms)
                    + self._submit(i, "fc2", gs, mg, ms)
                )
            r_qkv = []
            for x, (gs, ng, mg) in enumerate(G):
                self._waitall(r_mlp[x])
                self._epi("fc2", h, gs, ng, mg, 1, i, ms)
                if i + 1 < nl:
                    nb = v.blocks[i + 1]
                    self._pack_ln(h, nb["n1w"], nb["n1b"], gs, ng, mg, ms)
                    st.synchronize()
                    r_qkv.append(self._submit(i + 1, "qkv", gs, mg, ms))
            if i in v.deepstack:
                deep.append(v._merge(h[:n], v.mergers[v.deepstack.index(i)], post=True))
        return v._merge(h[:n], v.merger, post=False), deep

    def warmup(self):
        pass

    def _job(self, patches, grids):
        with torch.cuda.stream(self.stream):
            out = self(patches.cuda(non_blocking=False), grids)
            self.stream.synchronize()
        return out

    def submit(self, patches, grids):
        return self.pool.submit(self._job, patches, grids)
