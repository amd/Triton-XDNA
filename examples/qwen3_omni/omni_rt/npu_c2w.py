"""Code2Wav's decoder convolutions on the NPU, overlapping the iGPU.

Every convolution from conv_in through decoder block `npu_blocks - 1` is a bf16
GEMM on the NPU (Triton-XDNA, one NPUChain per shape); the iGPU keeps the
codebook mean + transformer + upsampling front, the elementwise passes between
convolutions (bias, residual, SnakeBeta, re-layout) and the decoder's tail. All
hand-off buffers are SharedBuffers (XRT pages mapped into HIP): nothing is
copied between the two devices.

A causal convolution is a GEMM over an *overlapping* view of its input, with no
im2col copy: with `taps - 1` zero rows in front, output row t reads input rows
t .. t + taps - 1, i.e. the `taps * C` contiguous elements starting at row t.
A dilated convolution (d = 3, 9) becomes d such GEMMs by storing its input
phase-major: phase p holds rows p, p + d, p + 2d, ..., each phase with its own
zero front pad, so within a phase dilation d is dilation 1. The phase is
derived from the program id, so one dispatch covers all phases.

Shapes are static on the NPU: a chunk is right-padded to `frames` codec frames,
which is exact because every stage is causal (the padded frames only add
trailing samples, which are dropped).

The NPU device must be opened before torch initialises ROCm (see
`open_npu_first`); dispatches block their thread without holding the GIL, so
`NpuCode2Wav.submit` runs chunks on a worker thread.
"""

import concurrent.futures
import math
import os
import time

import torch
import triton
import triton.language as tl

from omni_igpu.launch import launch

_NPU = None


def open_npu_first():
    """Open the NPU through XRT. Call before anything initialises ROCm: its HSA
    runtime otherwise opens /dev/accel/accel0 as an AIE agent and XRT gets EBUSY."""
    global _NPU
    if _NPU is None:
        import pyxrt

        _NPU = pyxrt.device(0)
    return _NPU


# amd_triton_npu/backend/matmul_transform.py --k-loop --epilogue (bf16 store)
CONV_SCRIPT = os.path.join(os.path.dirname(__file__), "../transform_conv_aie2p.mlir")
BK = 64  # the k-loop schedule stages one 64-deep K slice per step


@triton.jit
def _conv_mm(
    X,
    W,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    NB: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """NPU: Y[m, n] = sum_k X[(base + m) * C + k] W[k, n], base = m-block start
    plus P pad rows per phase passed (NB m-blocks per phase); K = taps * C."""
    pm = tl.program_id(0)
    base = pm * BM + (pm // NB) * P
    rm = tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = X + (base + rm)[:, None] * C + rk[None, :]
    b_ptrs = W + rk[:, None] * N + rn[None, :]
    acc = tl.zeros([BM, BN], tl.float32)
    for _ in range(0, K // BK):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
        a_ptrs += BK
        b_ptrs += BK * N
    tl.store(Y + (pm * BM + rm)[:, None] * N + rn[None, :], acc.to(tl.bfloat16))


@triton.jit
def _prep_kernel(
    ACC,
    BIAS,
    RES,
    Y,
    A,
    IB,
    S,
    T,
    N,
    s_acc,
    s_res,
    s_y,
    s_s,
    DIN,
    JIN,
    DOUT,
    JOUT,
    POUT,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    WRITE_Y: tl.constexpr,
    SNAKE: tl.constexpr,
    WRITE_S: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """iGPU, between two NPU convolutions. For time rows t < T:
    v = bf16(ACC[row_in(t)] + bias + res[t]); Y[t] = v; S[row_out(t)] = snake(v),
    row_in(t) = (t % DIN) * JIN + t // DIN (phase-major input),
    row_out(t) = (t % DOUT) * (JOUT + POUT) + POUT + t // DOUT."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    c_ok = c < N
    ok = (t < T)[:, None] & c_ok[None, :]
    src = (t % DIN) * JIN + t // DIN
    v = tl.load(ACC + src[:, None] * s_acc + c[None, :], mask=ok, other=0.0).to(
        tl.float32
    )
    if HAS_BIAS:
        v += tl.load(BIAS + c, mask=c_ok, other=0.0).to(tl.float32)[None, :]
    if HAS_RES:
        v += tl.load(RES + t[:, None] * s_res + c[None, :], mask=ok, other=0.0).to(
            tl.float32
        )
    v = v.to(tl.bfloat16)
    if WRITE_Y:
        tl.store(Y + t[:, None] * s_y + c[None, :], v, mask=ok)
    x = v.to(tl.float32)
    if SNAKE:
        s = tl.sin(x * tl.load(A + c, mask=c_ok, other=0.0)[None, :])
        x = x + tl.load(IB + c, mask=c_ok, other=0.0)[None, :] * s * s
    if WRITE_S:
        dst = (t % DOUT) * (JOUT + POUT) + POUT + t // DOUT
        tl.store(S + dst[:, None] * s_s + c[None, :], x.to(tl.bfloat16), mask=ok)


def _ceil(a, b):
    return -(-a // b) * b


def _bf16_np(t):
    from ml_dtypes import bfloat16

    return (
        t.detach()
        .to(torch.bfloat16)
        .cpu()
        .contiguous()
        .view(torch.int16)
        .numpy()
        .view(bfloat16)
    )


class _Layout:
    """Rows of an NPU operand: d phases of j rows, each after p zero rows."""

    def __init__(self, d, j, p):
        self.d, self.j, self.p = d, j, p

    @property
    def rows(self):
        return self.d * (self.j + self.p)


class _Conv:
    """One NPU convolution: input SharedBuffer (bf16, layout `lin`, `cpad`
    channels of which the first C are used), weights [taps * cpad, Npad] (static
    on the NPU), output SharedBuffer bf16 [d * J, Npad] (no bias)."""

    chains = {}

    def __init__(
        self, name, w_nk, taps, C, T, d, BM, BN, npad=None, pad=None, cpad=None
    ):
        from triton.backends.amd_triton_npu import shared

        N = w_nk.shape[0]
        Np = npad or N
        Cs = cpad or C
        K = taps * Cs
        assert K % BK == 0 and Np % BN == 0, (name, K, Np, BN)
        J = _ceil(-(-T // d), BM)
        self.name, self.T, self.d, self.J, self.N, self.Np, self.C = (
            name,
            T,
            d,
            J,
            N,
            Np,
            C,
        )
        self.lin = _Layout(d, J, taps - 1 if pad is None else pad)
        # one row more for the 2-tap (transposed) conv, whose rows are not padded
        self.x = shared.zeros(
            self.lin.rows + 1, Cs, dtype=torch.bfloat16, device="xrt:0", share="hip:0"
        )
        self.y = shared.zeros(
            d * J, Np, dtype=torch.bfloat16, device="xrt:0", share="hip:0"
        )
        w = torch.zeros(taps, Cs, Np)
        w[:, :C, :N] = w_nk.t().float().cpu().contiguous().view(taps, C, N)
        w = w.view(K, Np)
        self.w = _bf16_np(w).reshape(-1)
        key = (taps, Cs, J, d, self.lin.p, Np, BM, BN)
        if key not in _Conv.chains:
            from triton.backends.amd_triton_npu.multilaunch import NPUChain

            ch = NPUChain("c2w_" + "_".join(map(str, key)))
            tx = torch.zeros(self.x.numel(), dtype=torch.bfloat16)
            tw = torch.zeros(K * Np, dtype=torch.bfloat16)
            ty = torch.zeros(d * J * Np, dtype=torch.bfloat16)
            ch.add(
                _conv_mm,
                grid=(d * J // BM, Np // BN),
                arg_map={0: 0, 1: 1, 2: 2},
                args=(tx, tw, ty, Np, K, Cs, J // BM, self.lin.p),
                constexprs={"BM": BM, "BN": BN, "BK": BK},
                transform_script=CONV_SCRIPT,
            )
            _Conv.chains[key] = ch
        self.chain = _Conv.chains[key]
        self.xs = self.x.torch()
        self.ys = self.y.torch()
        self._ins = [self.x.numpy().reshape(-1), self.w, self.y.numpy().reshape(-1)]

    def run(self):
        self.chain.run(
            self._ins,
            bo_key=self.name,
            static_indices={1},
            intermediate_indices={2},
            output_indices={2},
            bound_buffers={0: self.x.bo, 2: self.y.bo},
        )


def _prep(
    acc,
    T,
    N,
    s_out=None,
    lout=None,
    bias=None,
    res=None,
    y=None,
    snake=None,
    din=1,
    jin=0,
):
    """Launch _prep_kernel on the current stream."""
    s_t = s_out if s_out is not None else acc
    lo = lout or _Layout(1, 0, 0)
    BT, BC = 32, 128
    launch(
        _prep_kernel,
        (triton.cdiv(T, BT), triton.cdiv(N, BC)),
        acc,
        bias if bias is not None else acc,
        res if res is not None else acc,
        y if y is not None else acc,
        snake[0] if snake else acc,
        snake[1] if snake else acc,
        s_t,
        T,
        N,
        acc.stride(0),
        res.stride(0) if res is not None else 0,
        y.stride(0) if y is not None else 0,
        s_t.stride(0),
        din,
        jin,
        lo.d,
        lo.j,
        lo.p,
        HAS_BIAS=bias is not None,
        HAS_RES=res is not None,
        WRITE_Y=y is not None,
        SNAKE=snake is not None,
        WRITE_S=s_out is not None,
        BT=BT,
        BC=BC,
        num_warps=4,
    )


class NpuCode2Wav:
    """Code2Wav with decoder blocks [0, npu_blocks) on the NPU (see module doc).

    The last block (96 channels) stays on the iGPU: on the NPU it costs far more
    time than it saves the iGPU, and its chains would not fit in the device's 16
    hardware contexts (past that, every dispatch reopens a context and re-stages
    its weights).

    `__call__(codes)` runs a chunk synchronously on the calling thread;
    `submit(codes, ready_event)` queues it on the worker thread and returns a
    Future of (waveform on the iGPU, completion time)."""

    def __init__(self, c2w, frames=50, npu_blocks=3):
        assert _NPU is not None, "call npu_c2w.open_npu_first() before torch/HIP init"
        self.c2w = c2w
        self.frames = frames
        self.nb = npu_blocks
        D = c2w.D
        T0 = frames * math.prod(c2w.cfg["upsampling_ratios"])
        dec = c2w.conv_in[0].shape[0]
        self.T0 = T0
        # conv_in: k7, D -> decoder_dim
        self.conv_in = _Conv("in", c2w.conv_in[0], 7, D, T0, 1, 256, 256)
        self.blocks = []
        T, cin, cpin = T0, dec, None
        for i, blk in enumerate(c2w.blocks[: self.nb]):
            r, cout = blk["r"], blk["cout"]
            # channels padded to a multiple of 128 where the NPU tiles need it
            # (block 4: 96); the transposed conv's columns (m, o) pad o per m
            cp = cout if (r * cout) % 128 == 0 else _ceil(cout, 128)
            wtc = blk["w"].view(r, cout, -1)
            if cp != cout:
                wtc = torch.cat([wtc, wtc.new_zeros(r, cp - cout, wtc.shape[2])], 1)
            wtc = wtc.reshape(r * cp, -1)
            tc_bn = 256 if (r * cp) % 256 == 0 else 128
            tc = _Conv(f"b{i}tc", wtc, 2, cin, T - 1, 1, 256, tc_bn, pad=0, cpad=cpin)
            T = (T - 1) * r
            npad = _ceil(cout, 128) if cout % 128 else None
            np_ = npad or cout
            bn = 256 if np_ % 256 == 0 else 128
            cpk = _ceil(cout, 128) if cout % 64 else None  # taps * C: multiple of 64
            units = []
            for j, u in enumerate(blk["units"]):
                k7 = _Conv(
                    f"b{i}u{j}k7",
                    u["c1"][0],
                    7,
                    cout,
                    T,
                    u["dil"],
                    256,
                    bn,
                    npad,
                    cpad=cpk,
                )
                k1 = _Conv(
                    f"b{i}u{j}k1", u["c2"][0], 1, cout, T, 1, 256, bn, npad, cpad=cpk
                )
                units.append((u, k7, k1))
            self.blocks.append(
                dict(blk=blk, tc=tc, units=units, T=T, cin=cin, cout=cout, cp=cp)
            )
            cin, cpin = cout, cpk
        self.y_out = torch.empty(T, cin, dtype=torch.bfloat16, device="cuda")
        self.res = [
            torch.empty(b["T"], b["cout"], dtype=torch.bfloat16, device="cuda")
            for b in self.blocks
        ]
        self.stream = torch.cuda.Stream()
        self.pool = concurrent.futures.ThreadPoolExecutor(
            1, thread_name_prefix="npu-c2w"
        )
        self.npu_seconds = 0.0
        self.npu_runs = 0

    def _npu(self, conv):
        torch.cuda.current_stream().synchronize()
        t = time.perf_counter()
        conv.run()
        self.npu_seconds += time.perf_counter() - t
        self.npu_runs += 1

    @torch.no_grad()
    def decode_npu(self, y):
        """Decoder input [T0, D] bf16 -> residual stream entering block nb."""
        ci = self.conv_in
        _prep(y, self.T0, y.shape[1], s_out=ci.xs, lout=ci.lin)
        self._npu(ci)
        prev, Tp = ci, self.T0
        bias = self.c2w.conv_in[1]
        for bi, b in enumerate(self.blocks):
            blk, tc = b["blk"], b["tc"]
            # conv_in / previous block's last unit -> snake -> transposed conv input
            if bi == 0:
                _prep(
                    prev.ys,
                    Tp,
                    prev.N,
                    s_out=tc.xs,
                    lout=tc.lin,
                    bias=bias,
                    snake=blk["snake"],
                )
            self._npu(tc)
            T, cout = b["T"], b["cout"]
            res = self.res[bi]
            acc = tc.ys.view(-1, b["cp"])  # [M r, cp]: rows q r + m
            first = b["units"][0][1]
            _prep(
                acc,
                T,
                cout,
                s_out=first.xs,
                lout=first.lin,
                bias=blk["b"][:cout],
                y=res,
                snake=b["units"][0][0]["s1"],
            )
            for j, (u, k7, k1) in enumerate(b["units"]):
                self._npu(k7)
                _prep(
                    k7.ys,
                    T,
                    cout,
                    s_out=k1.xs,
                    lout=k1.lin,
                    bias=u["c1"][1],
                    snake=u["s2"],
                    din=k7.d,
                    jin=k7.J,
                )
                self._npu(k1)
                last = j == len(b["units"]) - 1
                if not last:
                    nxt = b["units"][j + 1]
                    _prep(
                        k1.ys,
                        T,
                        cout,
                        s_out=nxt[1].xs,
                        lout=nxt[1].lin,
                        bias=u["c2"][1],
                        res=res,
                        y=res,
                        snake=nxt[0]["s1"],
                    )
                elif bi + 1 < len(self.blocks):
                    nb = self.blocks[bi + 1]
                    _prep(
                        k1.ys,
                        T,
                        cout,
                        s_out=nb["tc"].xs,
                        lout=nb["tc"].lin,
                        bias=u["c2"][1],
                        res=res,
                        snake=nb["blk"]["snake"],
                    )
                else:
                    _prep(k1.ys, T, cout, bias=u["c2"][1], res=res, y=self.y_out)
        return self.y_out

    @torch.no_grad()
    def __call__(self, codes):
        """codes [16, T <= frames] -> waveform [samples] fp32 (on this thread)."""
        n = codes.shape[1]
        assert n <= self.frames
        if n < self.frames:
            codes = torch.cat(
                [codes, codes.new_zeros(codes.shape[0], self.frames - n)], 1
            )
        y = self.c2w.front(codes)
        y = self.decode_npu(y)
        wav = self.c2w.decode(y, first_block=self.nb)
        return wav[: self.c2w.out_samples(n)]

    def _job(self, codes, ready):
        """-> (wav, start, done) wall-clock times of the job on the worker."""
        t0 = time.time()
        with torch.cuda.stream(self.stream):
            if ready is not None:
                self.stream.wait_event(ready)
            wav = self(codes)
            self.stream.synchronize()
        return wav, t0, time.time()

    def submit(self, codes, ready=None):
        return self.pool.submit(self._job, codes, ready)

    def warmup(self):
        """Compile every chain and stage the weights (first dispatch per conv)."""
        codes = torch.zeros(16, self.frames, dtype=torch.int64, device="cuda")
        self(codes)
        torch.cuda.synchronize()
