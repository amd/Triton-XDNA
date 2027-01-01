#!/usr/bin/env python3
"""Check `gpu_kernels` against torch, at the shapes Gemma4-E2B decode uses,
the GQA kernels at every dense model's attention geometry (`DENSE`), and
Codec M at Muse Glimmer's widths.

torch is the oracle here, which is the role `README.md` gives it. Every case is
a real shape from the model -- both head dims, both FFN widths, the sliding
window and a context short enough to exercise the `BLOCK_S` mask -- because the
kernels are written for N=1 and a shape they were not written for is exactly
what would slip through a generic test.

Not picked up by `scripts/run_tests.py`: `llm_q4nx` is excluded from the sweep
as a library, like `test_fused_mlp.py` and `test_decode_artifact.py`. Run it by
hand. Exits 77 -- graded as a skip -- with no iGPU.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

D = 1536
DH_SLIDING, DH_GLOBAL = 256, 512
N_Q_HEADS = 8
RMS_EPS = 1e-6


def rel(got, ref):
    got, ref = got.float(), ref.float()
    scale = ref.abs().max().item()
    return (got - ref).abs().max().item() / (scale if scale else 1.0)


def check(name, got, ref, tol=2e-2):
    r = rel(got, ref)
    ok = r < tol
    print(f"  {name:<34} rel {r:.2e}  {'ok' if ok else 'FAIL'}")
    return ok


def _phi4_partial_rope(dev):
    """`Phi4Prefill._rope` must agree with itself on both backends.

    Phi-4 advertises `hetero`, and its `_rope` override used to ignore the
    backend and stay on the host -- so the one operator that differs from
    Llama's was also the one that never reached the iGPU. This drives the real
    method, host path against GPU path, on a stub: the model's bundle is
    several GB and nothing here needs a weight.
    """
    print("\nPhi4Prefill._rope  (partial rotary, host vs iGPU)")
    # `phi4_prefill` resolves its dims from whichever `config` the example
    # directory bound, so that directory has to lead sys.path. This file
    # deliberately binds no config of its own, so there is nothing to shadow.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "phi4_mini_q4nx"))
    try:
        import phi4_prefill
        from llama_prefill import OpTimer
    except ImportError as e:  # its config reaches into mlir-air's sources
        print(f"  SKIP: {e}")
        return True

    pf = phi4_prefill.Phi4Prefill.__new__(phi4_prefill.Phi4Prefill)
    pf.timer = OpTimer()
    R, nh, dh, N = pf.ROPE_DIM, 3, 128, 21
    x = torch.randn(N, nh * dh)
    lut = torch.randn(N, R)

    pf._device = lambda op, backend=None: "cpu"
    host = pf._rope(x, lut, nh)
    pf._device = lambda op, backend=None: "gpu"
    gpu = pf._rope(x, lut, nh)

    # The tail is the half the rotation must not touch, so it is checked on its
    # own rather than being averaged into the whole row.
    tail_moved = (gpu.reshape(N, nh, dh)[..., R:] - x.reshape(N, nh, dh)[..., R:]).abs()
    if tail_moved.max() > 0:
        print(f"  FAIL: the unrotated tail moved by {tail_moved.max():.3e}")
        return False
    print(f"  PASS: tail of {dh - R} lanes per head passed through untouched")
    return check(f"N={N} heads={nh} dh={dh} rot={R}", gpu, host)


def _random_q4nx(G, N, K, dev):
    """A Codec B matrix of random nibbles with realistic scales and mins.

    Random bytes throughout would put NaN and inf in the bf16 scale fields.
    Scales positive and mins negative, as every one in the real bundle is --
    which Codec K relies on.
    """
    nb = (N // G.Q4NX_ROWS) * (K // G.Q4NX_COLS)
    data = torch.randint(0, 256, (nb, G.Q4NX_CHUNK_BYTES), dtype=torch.uint8)
    sc = torch.rand(nb, 256) * 0.05 + 0.001
    mn = -sc * (torch.rand(nb, 256) * 12 + 1)
    sm = torch.cat([sc, mn], 1).to(torch.bfloat16)
    data[:, :1024] = sm.view(torch.uint8)
    return G.Q4NXWeight(data.reshape(-1), N, K).to(dev)


def _gemv_q4nx(G, dev):
    """The W4A16 GEMV, against the torch dequantization and against mlir-air's.

    Two references because they catch different things. `dequant_q4nx` is the
    same reading of the layout written a second way, so it catches a kernel
    bug. mlir-air's `Q4nxModel.dequant` is the reading every other path in this
    stack uses, so it catches `dequant_q4nx` and the kernel sharing one wrong
    idea of where a nibble lives -- which the first check cannot see.
    """
    print("\ngemv_q4nx  [1,K] @ Codec B [N,K]^T")
    ok = True
    for K, N in (
        (D, N_Q_HEADS * DH_GLOBAL + 2 * DH_GLOBAL),  # qkv, full layer
        (D, N_Q_HEADS * DH_SLIDING),  # q alone, KV-shared sliding layer
        (N_Q_HEADS * DH_GLOBAL, D),  # o, full layer
        (D, 2 * 12288),  # gate_up, wide FFN
        (12288, D),  # down, wide
        # Not this model's: chunk counts the split-K heuristic does not divide
        # (25 -> no split, 39 -> 3). Both once dropped their trailing chunks.
        (6400, D),
        (9984, D),
        (D, 262144),  # lm_head
    ):
        w = _random_q4nx(G, N, K, dev)
        x = torch.randn(1, K, device=dev)
        # The reference is checked on at most the first 4096 rows: a full f32
        # dequantization of the head is 1.6 GB before its intermediates, more
        # than this iGPU has free. Chunks are block-major, so a row prefix is
        # a chunk prefix.
        n = min(N, 4096)
        head = G.Q4NXWeight(w.data[: n // 32 * (K // 256) * 5120], n, K)
        ref = x.to(torch.bfloat16).float() @ G.dequant_q4nx(head)
        # f32 on both sides, so the tolerance is summation order, not rounding.
        got = G.gemv_q4nx(x, w)[:, :n]
        ok &= check(f"K={K} N={N}", got, ref, tol=1e-4)

    # Codec K: the kernel against the torch decoding of the same bytes, and the
    # re-encoding against the Codec B it came from -- the latter in units of
    # the 4-bit step, since the loss is meant to be small next to it.
    #
    # Encoded on the host, as `Gemma4GpuDecode._packed` does: the encoder's
    # torch ops reset the iGPU under `HSA_OVERRIDE`. Only the result moves.
    for K, N in ((D, 2048), (12288, D), (D, 262144)):
        wk = _random_q4nx(G, N, K, "cpu").to_codec_k().to(dev)
        x = torch.randn(1, K, device=dev)
        n = min(N, 4096)
        head = G.Q4NXWeight(wk.data[: n // 32 * (K // 256) * wk.chunk_bytes], n, K, "k")
        ref = x.to(torch.bfloat16).float() @ G.dequant_q4nx(head)
        got = G.gemv_q4nx(x, wk)[:, :n]
        ok &= check(f"codec K  K={K} N={N}", got, ref, tol=1e-4)
    wb = _random_q4nx(G, 2048, D, "cpu")
    wk = wb.to_codec_k()
    sc_b, _ = wb._scales_mins()
    step = sc_b.mean().item()
    err = (G.dequant_q4nx(wk) - G.dequant_q4nx(wb)).pow(2).mean().sqrt().item()
    rel = err / (step / 12**0.5)
    print(f"  codec K re-encoding error          {rel:.3f} x the 4-bit noise")
    ok &= rel < 0.5

    # The GeGLU fused into `down`'s activation load, against the launch it
    # replaces -- at both FFN widths, the wide one being the split-K path.
    for inter in (6144, 12288):
        gu = torch.randn(1, 2 * inter, device=dev)
        down = _random_q4nx(G, D, inter, dev)
        ref = G.gemv_q4nx(G.geglu(gu[:, :inter], gu[:, inter:]), down)
        got = G.gemv_q4nx(gu, down, glu_in=True)
        ok &= check(f"geglu -> down K={inter} fused", got, ref, tol=1e-4)

    # Through `airsrc`, not the example's `config`: binding a `config` here
    # would shadow the one `_phi4_partial_rope` needs.
    try:
        import numpy as np

        import airsrc

        airsrc.add_air_paths("gemma4_e2b_q4nx")
        import gemma4_e2b_q4nx_weights as gw
    except (ImportError, RuntimeError) as e:
        print(f"  SKIP mlir-air layout cross-check: {e}")
        return ok
    N, K = 64, 512
    w = _random_q4nx(G, N, K, "cpu")
    qm = gw.Q4nxModel.__new__(gw.Q4nxModel)
    qm._hdr = {"t": {"shape": [(N // 32) * (K // 256)]}}
    qm._raw = lambda name, dtype: w.data.numpy().view(dtype)
    theirs = torch.from_numpy(qm.dequant("t", N, K).astype(np.float32))
    ok &= check("dequant_q4nx vs mlir-air dequant", G.dequant_q4nx(w).T, theirs, 1e-6)
    return ok


def _e2b_kv_layout():
    """`kv_layout` at Gemma4-E2B's one KV head, which the iGPU kernels write.

    `kv_layout` reads the head count from the example's `config`; this file
    binds none (see `_phi4_partial_rope`), so a stand-in holds it for the
    import only and is gone before anything else imports `config`.
    """
    import types

    if "kv_layout" not in sys.modules:
        sys.modules["config"] = types.SimpleNamespace(N_KV_HEADS=1)
        try:
            import kv_layout  # noqa: F401
        finally:
            del sys.modules["config"]
    return sys.modules["kv_layout"]


def _qkv_post(G, dev):
    """`qkv_post` against the separate norm / rope / scatter it fuses."""
    kv_layout = _e2b_kv_layout()

    print("\nqkv_post  head norms + rope + KV append")
    ok = True
    # A slab other than 0, so a kernel that ignores `slot` fails.
    maxl, pos, slot = 16, 5, 2
    for dh, owns in ((256, True), (512, True), (256, False)):
        n = N_Q_HEADS * dh + (2 * dh if owns else 0)
        qkv = torch.randn(1, n, device=dev)
        qn, kn = torch.randn(dh, device=dev), torch.randn(dh, device=dev)
        row = torch.randn(dh, device=dev)
        slab = torch.zeros(
            kv_layout.slab_shape(4, maxl), dtype=torch.bfloat16, device=dev
        )
        kv = (slab, slot, pos, kv_layout.region_stride(maxl)) if owns else None
        q = G.qkv_post(qkv, qn, kn if owns else None, row, N_Q_HEADS, dh, RMS_EPS, kv)

        def normed_roped(x, w, heads):
            y = G.rmsnorm(x.reshape(heads, dh), w, RMS_EPS).reshape(1, -1)
            return G.rope(y, row, heads, dh)

        qd = N_Q_HEADS * dh
        ok &= check(f"q  dh={dh} owns={owns}", q, normed_roped(qkv[:, :qd], qn, 8))
        if not owns:
            continue
        k = normed_roped(qkv[:, qd : qd + dh], kn, 1)
        v = G.rmsnorm(qkv[:, qd + dh :], None, RMS_EPS)
        want = torch.zeros_like(slab)
        for region, t in ((kv_layout.K_REGION, k), (kv_layout.V_REGION, v)):
            view = kv_layout.region_view(want, slot, region, maxl)
            kv_layout.scatter_rows(
                view[pos : pos + 1], t.to(torch.bfloat16), dh, region
            )
        ok &= check(f"kv slab dh={dh}", slab.float(), want.float(), tol=1e-6)

    # The prefill's form: T tokens in one launch, rows pos .. pos + T - 1, and
    # the dense K/V its attention reads. Must equal T single-token calls.
    T, pos0 = 5, 3
    for dh in (256, 512):
        n = N_Q_HEADS * dh + 2 * dh
        qkv = torch.randn(T, n, device=dev)
        qn, kn = torch.randn(dh, device=dev), torch.randn(dh, device=dev)
        rows = torch.randn(T, dh, device=dev)
        slab = torch.zeros(
            kv_layout.slab_shape(4, maxl), dtype=torch.bfloat16, device=dev
        )
        kv = (slab, slot, pos0, kv_layout.region_stride(maxl))
        q, kd, vd = G.qkv_post(
            qkv, qn, kn, rows, N_Q_HEADS, dh, RMS_EPS, kv, dense_kv=True
        )
        one = torch.zeros_like(slab)
        q1 = []
        for t in range(T):
            kv1 = (one, slot, pos0 + t, kv_layout.region_stride(maxl))
            q1.append(
                G.qkv_post(qkv[t : t + 1], qn, kn, rows[t], N_Q_HEADS, dh, RMS_EPS, kv1)
            )
        ok &= check(f"T={T} q  dh={dh}", q, torch.cat(q1), tol=1e-6)
        ok &= check(f"T={T} kv slab dh={dh}", slab.float(), one.float(), tol=1e-6)
        qd = N_Q_HEADS * dh
        kn_rows = G.rmsnorm(qkv[:, qd : qd + dh], kn, RMS_EPS)
        k_ref = torch.cat(
            [G.rope(kn_rows[t : t + 1], rows[t], 1, dh) for t in range(T)]
        )
        ok &= check(f"T={T} dense K dh={dh}", kd, k_ref, tol=1e-5)
        v_ref = G.rmsnorm(qkv[:, qd + dh :], None, RMS_EPS)
        ok &= check(f"T={T} dense V dh={dh}", vd, v_ref, tol=1e-5)
    try:
        G.qkv_post(
            qkv,
            qn,
            kn,
            rows,
            N_Q_HEADS,
            dh,
            RMS_EPS,
            (slab, slot, maxl - 2, kv_layout.region_stride(maxl)),
        )
        print("  rows past the slab: no error  FAIL")
        ok = False
    except ValueError:
        print("  rows past the slab: ValueError  ok")
    return ok


def _gqa_slab(G, dev):
    """Gemma4-E4B's two KV heads: `qkv_post` writes each into its own slot of
    the shared slab row, and `attn_decode` reads each query group's head back
    out of it. Against torch, head by head."""
    # The lane map and the slot width do not depend on the head count.
    KVL = _e2b_kv_layout()
    DH_A, K_REGION, V_REGION, lane_shift = (
        KVL.DH_A,
        KVL.K_REGION,
        KVL.V_REGION,
        KVL.lane_shift,
    )

    print("\nqkv_post + attn_decode  (two KV heads, shared slab)")
    ok = True
    n_kv, maxl, slot, T, pos0 = 2, 16, 1, 5, 3
    row_w = n_kv * DH_A
    group = N_Q_HEADS // n_kv
    for dh in (256, 512):
        qd = N_Q_HEADS * dh
        qkv = torch.randn(T, qd + 2 * n_kv * dh, device=dev)
        qn, kn = torch.randn(dh, device=dev), torch.randn(dh, device=dev)
        rows = torch.randn(T, dh, device=dev)
        stride = maxl * row_w
        slab = torch.zeros(3, 2 * stride, dtype=torch.bfloat16, device=dev)
        q, kd, vd = G.qkv_post(
            qkv, qn, kn, rows, N_Q_HEADS, dh, RMS_EPS,
            (slab, slot, pos0, stride), dense_kv=True, n_kv=n_kv,
        )  # fmt: skip
        k_ref, v_ref = [], []
        for j in range(n_kv):
            kj = qkv[:, qd + j * dh : qd + (j + 1) * dh]
            kj = G.rmsnorm(kj, kn, RMS_EPS)
            k_ref.append(
                torch.cat([G.rope(kj[t : t + 1], rows[t], 1, dh) for t in range(T)])
            )
            vb = qd + n_kv * dh + j * dh
            v_ref.append(G.rmsnorm(qkv[:, vb : vb + dh], None, RMS_EPS))
        ok &= check(f"dense K dh={dh}", kd, torch.cat(k_ref, 1), tol=1e-5)
        ok &= check(f"dense V dh={dh}", vd, torch.cat(v_ref, 1), tol=1e-5)

        # Where each head's lanes land in a row, by region.
        def lanes(j, region):
            d = torch.arange(dh, device=dev)
            shift = lane_shift(dh, region)
            return j * DH_A + torch.where(d < dh // 2, d, d + shift)

        kreg = slab[slot, :stride].view(maxl, row_w)
        vreg = slab[slot, stride:].view(maxl, row_w)
        for j in range(n_kv):
            r = slice(pos0, pos0 + T)
            ok &= check(
                f"slab K head {j} dh={dh}",
                kreg[r][:, lanes(j, K_REGION)].float(),
                k_ref[j].to(torch.bfloat16).float(),
                tol=1e-6,
            )
            ok &= check(
                f"slab V head {j} dh={dh}",
                vreg[r][:, lanes(j, V_REGION)].float(),
                v_ref[j].to(torch.bfloat16).float(),
                tol=1e-6,
            )

        # Decode attention over rows 0 .. pos0 + T, read in place.
        S = pos0 + T
        qt = torch.randn(1, qd, device=dev)
        got = G.attn_decode(
            qt, kreg[:S], vreg[:S], N_Q_HEADS, dh, 1.0,
            k_shift=lane_shift(dh, K_REGION), v_shift=lane_shift(dh, V_REGION),
            n_kv=n_kv, kv_w=DH_A,
        )  # fmt: skip
        ref = []
        for h in range(N_Q_HEADS):
            j = h // group
            kh = kreg[:S][:, lanes(j, K_REGION)].float()
            vh = vreg[:S][:, lanes(j, V_REGION)].float()
            qh = qt[0, h * dh : (h + 1) * dh]
            ref.append(torch.softmax(kh @ qh, -1) @ vh)
        ok &= check(f"attn_decode S={S} dh={dh}", got, torch.cat(ref)[None], tol=1e-4)
    return ok


def _vision(G, dev):
    """The vision tower's kernels: clipped GEMM, q/k/v post, bidirectional MHA."""
    import gemma4_vision as V

    ok = True
    print("\nmatmul_clip  clamp(clamp(x) @ w), and the gate|up GeGLU form")
    M, K, N = 37, 768, 512
    x = (torch.randn(M, K, device=dev) * 3).to(torch.bfloat16)
    w = (torch.randn(K, 2 * N, device=dev) * 0.05).to(torch.bfloat16)
    olo = -torch.rand(2 * N, device=dev) * 2
    ohi = torch.rand(2 * N, device=dev) * 2
    xc = x.float().clamp(-2.5, 2.5).to(torch.bfloat16).float()
    y = (xc @ w.float()).clamp(olo, ohi)
    ok &= check("plain", G.matmul_clip(x, w, -2.5, 2.5, olo, ohi), y, tol=1e-4)
    g, u = y[:, :N], y[:, N:]
    ref = G.geglu(g.contiguous(), u.contiguous()).view(M, N)
    got = G.matmul_clip(x, w, -2.5, 2.5, olo, ohi, glu=True, out_dtype=torch.bfloat16)
    ok &= check("glu, bf16 out", got.float(), ref, tol=1e-2)

    print("\nvision_qkv_post  per-head norms + 2-D RoPE")
    P, NH = 50, V.N_HEADS
    qkv = torch.randn(P, 3 * NH * 64, device=dev)
    qn, kn = torch.randn(64, device=dev), torch.randn(64, device=dev)
    pos = torch.stack([torch.randint(0, 48, (P,)), torch.randint(0, 48, (P,))], 1)
    lx, ly = (t.to(dev) for t in V.rope_tables(pos.numpy()))

    def head(part, weight):
        t = qkv[:, part * NH * 64 : (part + 1) * NH * 64].reshape(P, NH, 64)
        t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + V.RMS_EPS)
        return t if weight is None else t * weight

    def rot(t, lut):
        c, sn = lut[:, None, :16], lut[:, None, 16:]
        a, b = t[..., :16], t[..., 16:]
        return torch.cat([a * c - b * sn, a * sn + b * c], -1)

    def rope2d(t):
        return torch.cat([rot(t[..., :32], lx), rot(t[..., 32:], ly)], -1)

    want = [rope2d(head(0, qn)), rope2d(head(1, kn)), head(2, None)]
    got = G.vision_qkv_post(qkv, qn, kn, lx, ly, NH, V.RMS_EPS)
    for name, g_, w_ in zip("qkv", got, want):
        ok &= check(name, g_.float(), w_.reshape(P, -1), tol=1e-3)

    print("\nattn_prefill_fa  bidirectional MHA (vision), dh=64")
    for N in (37, 700):
        q, k, v = (torch.randn(N, NH * 64, device=dev) for _ in range(3))
        qh, kh, vh = (t.view(N, NH, 64).transpose(0, 1) for t in (q, k, v))
        ref = torch.softmax(qh @ kh.transpose(1, 2), -1) @ vh
        ref = ref.transpose(0, 1).reshape(N, NH * 64)
        got = G.attn_prefill_fa(q, k, v, NH, 64, scale=1.0, n_kv=NH, causal=False)
        ok &= check(f"N={N}", got, ref)
    return ok


def _gemm_w4a8(G, dev):
    """The prefill's W4A8 GEMM, its q8 activations, and the fused gate|up.

    Two references for the GEMM: the dequantized q8 activation against the
    f32 dequantized weights, where only summation order differs, and the f32
    activation, which measures what the int8 rounding costs.
    """
    print("\nquant_q8 / gemm_w4a8  q8 [M,K] @ Codec B/K [N,K]^T")
    ok = True
    x = torch.randn(37, D, device=dev)
    xq, dx, xs = G.quant_q8(x)
    xr = (xq.float().view(37, -1, 32) * dx[:, :, None]).view(37, D)
    ok &= check("quant_q8 round trip", xr, x, tol=1e-2)
    ok &= check(
        "quant_q8 scaled sum", xs, dx * xq.float().view(37, -1, 32).sum(-1), 1e-6
    )
    for K, N in (
        (D, N_Q_HEADS * DH_SLIDING + 2 * DH_SLIDING),  # qkv, sliding layer
        (N_Q_HEADS * DH_GLOBAL, D),  # o, full layer
        (6144, D),  # down, narrow
    ):
        wb = _random_q4nx(G, N, K, "cpu")
        # Codec K is encoded on the host, as `Gemma4GpuDecode._packed` does.
        for codec, w in (("B", wb.to(dev)), ("K", wb.to_codec_k().to(dev))):
            wf = G.dequant_q4nx(w)
            for M in (1, 37, 128):
                x = torch.randn(M, K, device=dev)
                xq, dx, xs = G.quant_q8(x)
                xr = (xq.float().view(M, -1, 32) * dx[:, :, None]).view(M, K)
                got = G.gemm_w4a8(x, w)
                name = f"{codec} K={K} N={N} M={M}"
                ok &= check(f"{name} vs q8 x", got, xr @ wf, tol=1e-4)
                ok &= check(f"{name} vs f32 x", got, x @ wf)

    print("\ngemm_w4a8_glu_q8  quant_q8(gelu(gate) * up), fused into gate|up")
    for inter in (2048, 6144):
        wb = _random_q4nx(G, 2 * inter, D, "cpu")
        for codec, w in (("B", wb.to(dev)), ("K", wb.to_codec_k().to(dev))):
            for M in (1, 37, 128):
                x = torch.randn(M, D, device=dev)
                gu = G.gemm_w4a8(x, w)
                act = G.geglu(gu[:, :inter], gu[:, inter:]).view(M, inter)
                want = G.quant_q8(act)
                got = G.gemm_w4a8_glu_q8(x, w)
                name = f"{codec} inter={inter} M={M}"
                diff = (got[0].int() - want[0].int()).abs().max().item()
                print(
                    f"  {name:<34} codes max |diff| {diff}  {'ok' if diff <= 1 else 'FAIL'}"
                )
                ok &= diff <= 1
                ok &= check(f"{name} scales", got[1], want[1], tol=1e-5)
    # Widths the kernels do not handle must raise, not read past the rows.
    for name, bad in (
        ("quant_q8 K=300", lambda: G.quant_q8(torch.randn(2, 300, device=dev))),
        (
            "glu_q8 wrong K",
            lambda: G.gemm_w4a8_glu_q8(torch.randn(2, 512, device=dev), w),
        ),
    ):
        try:
            bad()
            print(f"  {name}: no error  FAIL")
            ok = False
        except ValueError:
            print(f"  {name}: ValueError  ok")
    return ok


def _gemv_rows(G, w, wf, K, N):
    """`gemv_rows_q4nx` against the product on the weight's values `wf` [K, n]
    (the first n of its N rows): fewer rows than a launch takes, as many, and
    more (two launches); on an RDNA3 device a Codec M weight's rows past
    GEMV_ROWS take the matrix-core GEMV, up to its ROWS_MAX a launch and more
    in two."""
    import gluon_kernels

    ok = True
    top = gluon_kernels.ROWS_MAX
    for M in (1, 3, G.GEMV_ROWS, G.GEMV_ROWS + 3, top, top + 5):
        x = torch.randn(M, K, device=wf.device)
        ref = (x.to(torch.bfloat16).double() @ wf.double()).float()
        got = G.gemv_rows_q4nx(x, w)[:, : wf.shape[1]]
        ok &= check(f"gemv rows K={K} N={N} M={M}", got, ref, tol=1e-4)
    return ok


def _codec_r(G, dev):
    """Codec R: the same values as the Codec B it came from, and its GEMV and
    GEMM against torch on those values.

    The re-layout is checked against `dequant_q4nx` of the Codec B weight, so
    a nibble or scale put in the wrong row shows up there and not just as a
    kernel disagreeing with a reference that shares its mistake. The GEMM is
    a bf16 product, so it is held to the bf16 GEMM on the dequantized weights.
    """
    print("\nCodec R  Codec B by row inside the chunk: gemv_q4nx, gemm_w4a8")
    ok = True
    for K, N in (
        (D, N_Q_HEADS * DH_GLOBAL + 2 * DH_GLOBAL),  # qkv, full layer
        (N_Q_HEADS * DH_GLOBAL, D),  # o, full layer
        (12288, D),  # down, wide
        (6400, D),  # 25 chunks a row block
        (D, 262144),  # lm_head
    ):
        wb = _random_q4nx(G, N, K, "cpu")
        wr = wb.to_codec_r()
        # Compared on a row prefix for the head; see `_gemv_q4nx`.
        n = min(N, 4096)
        nb = n // 32 * (K // 256) * 5120
        head_b = G.Q4NXWeight(wb.data[:nb], n, K)
        head_r = G.Q4NXWeight(wr.data[:nb], n, K, "r")
        same = torch.equal(G.dequant_q4nx(head_b), G.dequant_q4nx(head_r))
        print(f"  {f'K={K} N={N} values':<34} {'equal' if same else 'differ  FAIL'}")
        ok &= same
        w = wr.to(dev)
        x = torch.randn(1, K, device=dev)
        ref = x.to(torch.bfloat16).float() @ G.dequant_q4nx(head_r).to(dev)
        ok &= check(f"gemv K={K} N={N}", G.gemv_q4nx(x, w)[:, :n], ref, tol=1e-4)
        if N < 262144:  # the head's rows are the decode's, one at a time
            ok &= _gemv_rows(G, w, G.dequant_q4nx(head_r).to(dev), K, N)
    for inter in (6144, 12288):
        gu = torch.randn(1, 2 * inter, device=dev)
        down = _random_q4nx(G, D, inter, "cpu").to_codec_r().to(dev)
        ref = G.gemv_q4nx(G.geglu(gu[:, :inter], gu[:, inter:]), down)
        got = G.gemv_q4nx(gu, down, glu_in=True)
        ok &= check(f"geglu -> down K={inter} fused", got, ref, tol=1e-4)

    for K, N in (
        (D, N_Q_HEADS * DH_SLIDING + 2 * DH_SLIDING),  # qkv, sliding layer
        (N_Q_HEADS * DH_GLOBAL, D),  # o, full layer
        (6144, D),  # down, narrow
        (D, 96),  # N not a multiple of the 128-wide tile
    ):
        w = _random_q4nx(G, N, K, "cpu").to_codec_r().to(dev)
        wf = G.dequant_q4nx(w).to(torch.bfloat16).float()
        # 140, 267: one program with a tail block (`_gemm_q4r_tiles`); 450: none.
        for M in (1, 37, 128, 140, 267, 276, 450):
            x = torch.randn(M, K, device=dev)
            ref = x.to(torch.bfloat16).float() @ wf
            ok &= check(f"gemm K={K} N={N} M={M}", G.gemm_w4a8(x, w), ref, tol=1e-4)
    for inter in (2048, 6144):
        w = _random_q4nx(G, 2 * inter, D, "cpu").to_codec_r().to(dev)
        # 160, 267, 276: one program with a tail; 450: three, the last part-masked.
        for M in (1, 37, 160, 267, 276, 450):
            x = torch.randn(M, D, device=dev)
            gu = G.gemm_w4a8(x, w)
            want = G.geglu(gu[:, :inter], gu[:, inter:]).view(M, inter)
            got = G.gemm_w4a8_glu_q8(x, w)
            # `got` is bf16; `want` the f32 product's GeGLU.
            ok &= check(f"glu inter={inter} M={M}", got, want, tol=1e-2)
    return ok


def _random_q4k_blocks(gen, N, K):
    """llama.cpp Q4_K blocks of 32 rows `[N / 32, K / 256, 4608]` of random
    codes, with f16 d and dmin of either sign and magnitudes a model has."""
    nbi, nbj = N // 32, K // 256
    b = torch.randint(0, 256, (nbi, nbj, 32, 144), dtype=torch.uint8, generator=gen)
    dm = (torch.randn(nbi, nbj, 32, 2, generator=gen) * 1e-3).to(torch.float16)
    b[..., :4] = dm.view(torch.uint8).view(nbi, nbj, 32, 4)
    return b.reshape(nbi, nbj, 4608)


def _q4k_values(b, N, K):
    """The weights `[N, K]` Q4_K blocks hold, from the block layout itself in
    float64: d * sc * q - dmin * m, the 6-bit codes as llama.cpp's
    get_scale_min_k4 unpacks them."""
    nbi, nbj = N // 32, K // 256
    b = b.view(nbi, nbj, 32, 144).permute(0, 2, 1, 3)  # [i, row, j, 144]
    dd = b[..., :4].contiguous().view(torch.float16).double()  # [.., 2]
    q = b[..., 4:16].long()
    sc, mn = [], []
    for g in range(8):
        if g < 4:
            sc.append(q[..., g] & 63)
            mn.append(q[..., g + 4] & 63)
        else:
            sc.append((q[..., g + 4] & 15) | ((q[..., g - 4] >> 6) << 4))
            mn.append((q[..., g + 4] >> 4) | ((q[..., g] >> 6) << 4))
    sc, mn = torch.stack(sc, -1).double(), torch.stack(mn, -1).double()
    qs = b[..., 16:].reshape(nbi, 32, nbj, 4, 32)
    nib = torch.stack([qs & 15, qs >> 4], 4).reshape(nbi, 32, nbj, 8, 32).double()
    w = dd[..., 0, None, None] * sc[..., None] * nib
    w = w - dd[..., 1, None, None] * mn[..., None]
    return w.reshape(N, K)


def _codec_m(G, dev):
    """Codec M: Q4_K blocks re-laid out by row, against the values the blocks
    define (computed from the block layout, not through `dequant_q4nx`); its
    GEMV and SiLU GLU at Muse Glimmer's widths; and the post-norm with a next
    norm of its own epsilon."""
    print("\nCodec M  llama.cpp Q4_K by row: q4k_to_codec_m, gemv_q4nx")
    ok = True
    gen = torch.Generator().manual_seed(7)
    try:  # the reference itself against llama.cpp's dequantization
        from gguf import GGMLQuantizationType, quants

        b = _random_q4k_blocks(gen, 64, 512)
        rows = b.view(2, 2, 32, 144).permute(0, 2, 1, 3).reshape(64, 288).numpy()
        ref = quants.dequantize(rows, GGMLQuantizationType.Q4_K)
        ok &= check(
            "reference vs gguf",
            _q4k_values(b, 64, 512),
            torch.from_numpy(ref).double(),
            tol=1e-6,
        )
    except ImportError:
        print("  reference vs gguf: no gguf package, skipped")
    for K, N in ((6656, 128), (4096, 64), (19968, 64), (256, 32)):
        b = _random_q4k_blocks(gen, N, K)
        want = _q4k_values(b, N, K)
        w = G.q4k_to_codec_m(b, N, K)
        # (float32 values: d * sc * q and dmin * m are exact, their difference
        # rounds)
        ok &= check(f"K={K} N={N} values", G.dequant_q4nx(w).T, want, tol=1e-6)
        x = torch.randn(1, K, device=dev)
        ref = x.to(torch.bfloat16).double() @ want.T.to(dev)
        got = G.gemv_q4nx(x, w.to(dev))
        ok &= check(f"gemv K={K} N={N}", got, ref.float(), tol=1e-4)
        ok &= _gemv_rows(G, w.to(dev), want.T.to(dev), K, N)
    inter, D_ = 19968, 256
    down = G.q4k_to_codec_m(_random_q4k_blocks(gen, D_, inter), D_, inter).to(dev)
    gu = torch.randn(1, 2 * inter, device=dev)
    act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
    ref = G.gemv_q4nx(act, down)
    got = G.gemv_q4nx(gu, down, glu_in=True, act="silu")
    ok &= check(f"silu -> down K={inter} fused", got, ref, tol=1e-4)
    for M in (3, 9):  # the rows GEMV's GLU: on the Triton kernel, then the WMMA one
        gu = torch.randn(M, 2 * inter, device=dev)
        act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        ref = G.gemv_rows_q4nx(act, down)
        got = G.gemv_rows_q4nx(gu, down, glu_in=True, act="silu")
        ok &= check(f"silu -> down rows M={M} fused", got, ref, tol=1e-4)

    # The GEMM (a prefill's rows) against the bf16 product on the blocks'
    # values. Past 1024 rows the programs go a group of row blocks at a time
    # (1100: a part group; 2100: three); 19968 takes the long-K tiles.
    for K, N in ((6656, 256), (4096, 128), (19968, 128)):
        b = _random_q4k_blocks(gen, N, K)
        wf = _q4k_values(b, N, K).T.to(torch.bfloat16).float().to(dev)
        w = G.q4k_to_codec_m(b, N, K).to(dev)
        for M in (1, 37, 267, 1100, 2100):
            x = torch.randn(M, K, device=dev)
            ref = x.to(torch.bfloat16).float() @ wf
            ok &= check(f"gemm K={K} N={N} M={M}", G.gemm_w4a8(x, w), ref, 1e-4)
    inter = 256
    b = _random_q4k_blocks(gen, 2 * inter, 6656)
    w = G.q4k_to_codec_m(b, 2 * inter, 6656).to(dev)
    # 1100 takes a 128 + 32 tail block; 1024 and 2100 (three row groups) the
    # long-prompt GLU tile
    for M in (37, 1024, 1100, 2100):
        x = torch.randn(M, 6656, device=dev)
        gu = G.gemm_w4a8(x, w)
        want = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        got = G.gemm_w4a8_glu_q8(x, w, act="silu")
        ok &= check(f"silu glu inter={inter} M={M}", got, want, 1e-2)

    x, r = torch.randn(1, 6656, device=dev), torch.randn(1, 6656, device=dev)
    w1, w2 = torch.rand(6656, device=dev), torch.rand(6656, device=dev)
    y, nxt = G.rmsnorm_residual(x, w1, 1e-8, r, next_norm=w2, next_eps=1e-5)
    ry = r + x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8) * w1
    ok &= check("rmsnorm_residual", y, ry, 1e-6)
    rn = ry * torch.rsqrt(ry.pow(2).mean(-1, keepdim=True) + 1e-5) * w2
    ok &= check("rmsnorm_residual next_eps", nxt, rn, 1e-5)
    return ok


#: (name, n_q, n_kv, dh, KV groups, RoPE lanes, head norm, bias): each dense
#: model's attention, with the KV groups `dense_kv_layout.for_model` gives it.
DENSE = [
    ("llama-3.2-1b", 32, 8, 64, 2, 64, False, False),
    ("llama-3.2-3b", 24, 8, 128, 2, 128, False, False),
    ("qwen2.5-3b", 16, 2, 128, 1, 128, False, True),
    ("qwen2.5-7b", 28, 4, 128, 2, 128, False, True),
    ("qwen3-4b", 32, 8, 128, 2, 128, True, False),
    ("phi4-mini", 24, 8, 128, 2, 96, False, False),
    ("gemma3-4b", 8, 4, 256, 2, 256, True, False),
]


def _ref_rope(x, lut, n_heads, dh):
    """Half-split RoPE over the first `lut.shape[1]` lanes of each head."""
    R = lut.shape[1]
    h = R // 2
    v = x.reshape(x.shape[0], n_heads, dh)
    cos, sin = lut[:, None, :h], lut[:, None, h:]
    x1, x2, tail = v[..., :h], v[..., h:R], v[..., R:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, tail], -1).reshape(
        x.shape[0], -1
    )


def _ref_head_norm(x, w, n_heads, dh):
    v = x.reshape(x.shape[0], n_heads, dh)
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + RMS_EPS) * w
    return v.reshape(x.shape[0], -1)


def _dense_qkv_post(G, dev):
    """`qkv_post_gqa` against torch, and its cache rows against the host
    writer `dense_kv_layout.scatter`, which `test_dense_kv_layout.py` holds to
    mlir-air's own `seed_kv`."""
    from dense_kv_layout import K_REGION, V_REGION, DenseKVGeometry, scatter

    print("\nqkv_post_gqa  bias + head norms + rope + KV append (dense models)")
    ok = True
    g = torch.Generator().manual_seed(0)
    for name, nq, nkv, dh, ngrp, R, qkn, bias in DENSE:
        T, pos, L = 37, 5, 1
        geom = DenseKVGeometry(3, 64, ngrp, nkv * dh // ngrp)
        W = (nq + 2 * nkv) * dh
        qkv = torch.randn(T, W, generator=g)
        ang = torch.rand(T, R // 2, generator=g) * 6
        lut = torch.cat([ang.cos(), ang.sin()], 1)
        b = torch.randn(W, generator=g) if bias else None
        qn = torch.rand(dh, generator=g) + 0.5 if qkn else None
        kn = torch.rand(dh, generator=g) + 0.5 if qkn else None

        x = qkv + b if bias else qkv
        q, k, v = x.split([nq * dh, nkv * dh, nkv * dh], 1)
        if qkn:
            q, k = _ref_head_norm(q, qn, nq, dh), _ref_head_norm(k, kn, nkv, dh)
        q, k = _ref_rope(q, lut, nq, dh), _ref_rope(k, lut, nkv, dh)

        slab = torch.zeros(geom.slab_shape(), dtype=torch.bfloat16, device=dev)
        gq, gk, gv = G.qkv_post_gqa(
            qkv.to(dev),
            lut.to(dev),
            nq,
            nkv,
            dh,
            RMS_EPS,
            q_norm=qn.to(dev) if qkn else None,
            k_norm=kn.to(dev) if qkn else None,
            bias=b.to(dev) if bias else None,
            kv=(slab[L], pos, geom),
            dense_kv=True,
        )
        ok &= check(f"{name} q", gq.cpu(), q, 1e-5)
        ok &= check(f"{name} k", gk.cpu(), k, 1e-5)
        ok &= check(f"{name} v", gv.cpu(), v, 1e-5)
        # The cache bytes: the host writer, fed this kernel's own K and V so
        # that bf16 rounding cannot differ.
        want = torch.zeros(geom.slab_shape(), dtype=torch.bfloat16)
        scatter(want, L, K_REGION, gk.cpu().to(torch.bfloat16), geom, pos)
        scatter(want, L, V_REGION, gv.cpu().to(torch.bfloat16), geom, pos)
        same = torch.equal(slab.cpu().view(torch.int16), want.view(torch.int16))
        print(f"  {name + ' cache rows':<34} {'identical' if same else 'FAIL'}")
        ok &= same
    return ok


def _dense_attn_decode(G, dev):
    """`attn_decode_gqa`, reading the cache in place, against torch."""
    from dense_kv_layout import K_REGION, V_REGION, DenseKVGeometry, gather

    print("\nattn_decode_gqa  (dense models, split-K over the context)")
    ok = True
    g = torch.Generator().manual_seed(1)
    for name, nq, nkv, dh, ngrp, *_ in DENSE:
        geom = DenseKVGeometry(2, 2048, ngrp, nkv * dh // ngrp)
        slab = (torch.randn(geom.slab_shape(), generator=g) * 0.5).to(torch.bfloat16)
        slab_d = slab.to(dev)
        # One row; one split; several, ragged; and a window's lower bound.
        for S, lo in ((1, 0), (37, 0), (300, 0), (1500, 0), (1500, 700)):
            q = torch.randn(1, nq * dh, generator=g)
            K = gather(slab, 1, K_REGION, geom, S)[lo:].float()
            V = gather(slab, 1, V_REGION, geom, S)[lo:].float()
            G_ = nq // nkv
            kh = K.view(-1, nkv, dh).repeat_interleave(G_, 1).transpose(0, 1)
            vh = V.view(-1, nkv, dh).repeat_interleave(G_, 1).transpose(0, 1)
            qh = q.view(nq, dh, 1)
            p = torch.softmax((kh @ qh)[..., 0] * dh**-0.5, -1)
            want = (p[:, None, :] @ vh)[:, 0].reshape(1, -1)
            got = G.attn_decode_gqa(q.to(dev), slab_d[1], geom, nq, nkv, dh, S, lo=lo)
            ok &= check(f"{name} S={S} lo={lo}", got.cpu(), want, 1e-2)
        # T tokens at once (a speculative decode's verification), each seeing
        # the rows up to its own; with a window, its own last `win`.
        for S, T, win in (
            (5, 4, None),
            (300, 3, None),
            (1500, 4, None),
            (1500, 4, 700),
        ):
            q = torch.randn(T, nq * dh, generator=g)
            want = []
            for t in range(T):
                end = S - T + t + 1
                lo = max(0, end - win) if win else 0
                K = gather(slab, 1, K_REGION, geom, end)[lo:].float()
                V = gather(slab, 1, V_REGION, geom, end)[lo:].float()
                G_ = nq // nkv
                kh = K.view(-1, nkv, dh).repeat_interleave(G_, 1).transpose(0, 1)
                vh = V.view(-1, nkv, dh).repeat_interleave(G_, 1).transpose(0, 1)
                p = torch.softmax((kh @ q[t].view(nq, dh, 1))[..., 0] * dh**-0.5, -1)
                want.append((p[:, None, :] @ vh)[:, 0].reshape(-1))
            want = torch.stack(want)
            got = G.attn_decode_gqa(
                q.to(dev), slab_d[1], geom, nq, nkv, dh, S, window=win
            )
            ok &= check(f"{name} S={S} T={T} window={win}", got.cpu(), want, 1e-2)
            # the output gate, taken where the result is stored: a strided
            # slice of a wider row, as a projection gives it
            y = torch.randn(T, 3 * nq * dh, device=dev)
            gate = y[:, nq * dh : 2 * nq * dh]
            gated = G.attn_decode_gqa(
                q.to(dev), slab_d[1], geom, nq, nkv, dh, S, window=win, gate=gate
            )
            want_g = got * torch.sigmoid(gate)
            ok &= check(f"{name} S={S} T={T} gated", gated, want_g, 1e-5)
    return ok


def _dense_attn_prefill(G, dev):
    """`attn_prefill_fa` with GQA against the f32 `attn_prefill`."""
    print("\nattn_prefill_fa  (dense models, GQA)")
    ok = True
    g = torch.Generator().manual_seed(2)
    for name, nq, nkv, dh, *_ in DENSE:
        for N in (37, 300):
            q = torch.randn(N, nq * dh, generator=g).to(dev)
            k = torch.randn(N, nkv * dh, generator=g).to(dev)
            v = torch.randn(N, nkv * dh, generator=g).to(dev)
            want = G.attn_prefill(q, k, v, nq, nkv, dh)
            got = G.attn_prefill_fa(q.half(), k.half(), v.half(), nq, dh, n_kv=nkv)
            ok &= check(f"{name} N={N}", got, want, 1e-2)
    # Muse Glimmer's heads (32 q, 2 kv, width 128) over several query blocks,
    # causal and with a window shorter than the prompt.
    for N, win in ((600, None), (600, 160)):
        q = torch.randn(N, 32 * 128, generator=g).to(dev)
        k = torch.randn(N, 2 * 128, generator=g).to(dev)
        v = torch.randn(N, 2 * 128, generator=g).to(dev)
        want = G.attn_prefill(q, k, v, 32, 2, 128, window=win)
        got = G.attn_prefill_fa(
            q.half(), k.half(), v.half(), 32, 128, window=win, n_kv=2
        )
        ok &= check(f"muse-glimmer N={N} window={win}", got, want, 1e-2)
        # the last 200 rows as queries over all the keys: a prompt continued
        # from a cache
        got = G.attn_prefill_fa(
            q[-200:].half(), k.half(), v.half(), 32, 128, window=win, n_kv=2
        )
        ok &= check(
            f"muse-glimmer last 200 of {N} window={win}", got, want[-200:], 1e-2
        )
    return ok


def _dense_glu_and_norm(G, dev):
    """SwiGLU through the fused GLU paths, and the pre-norm tail."""
    print("\nSwiGLU (act='silu') and add_rmsnorm")
    ok = True
    D_, I = 512, 1024
    gu = _random_q4nx(G, 2 * I, D_, dev)
    down = _random_q4nx(G, D_, I, dev)
    Wgu, Wd = G.dequant_q4nx(gu).float(), G.dequant_q4nx(down).float()

    h = torch.randn(1, D_, device=dev)
    gate, up = (h.to(torch.bfloat16).float() @ Wgu).split(I, 1)
    act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float()
    got = G.gemv_q4nx(G.gemv_q4nx(h, gu), down, glu_in=True, act="silu")
    ok &= check("gemv_q4nx glu_in act=silu", got, act @ Wd)

    hm = torch.randn(64, D_, device=dev)
    gate, up = (hm @ Wgu).split(I, 1)
    want = (torch.nn.functional.silu(gate) * up) @ Wd
    got = G.gemm_w4a8(G.gemm_w4a8_glu_q8(hm, gu, act="silu"), down)
    ok &= check("gemm_w4a8_glu_q8 act=silu", got, want, 3e-2)

    x = torch.randn(5, D_, device=dev)
    y = torch.randn(5, D_, device=dev)
    w = torch.rand(D_, device=dev)
    s, hn = G.add_rmsnorm(x, y, w, RMS_EPS)
    ok &= check("add_rmsnorm sum", s, x + y, 1e-6)
    ref = (x + y) * torch.rsqrt((x + y).pow(2).mean(-1, keepdim=True) + RMS_EPS) * w
    ok &= check("add_rmsnorm norm", hn, ref, 1e-5)
    return ok


def _padded_key_attention(dev):
    """`LlamaPrefill._attention` placed on the iGPU, given fewer keys than
    queries (the context's keys under a padded bucket of queries), against
    the same call on the host. Only the first `Nk` rows are real."""
    print("\nLlamaPrefill._attention  (iGPU, fewer keys than queries)")
    from contextlib import nullcontext

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(os.path.dirname(here), "gemma4_e2b_q4nx"))
    import llama_prefill

    class _Stub:
        ATTN_CHUNK = llama_prefill.LlamaPrefill.ATTN_CHUNK

        def __init__(self, dev):
            self.dev = dev
            self.timer = type("T", (), {"track": lambda self, op: nullcontext()})()

        def _device(self, op, backend=None):
            return self.dev

    import gpu_kernels

    calls = []
    kernel = gpu_kernels.attn_prefill
    gpu_kernels.attn_prefill = lambda *a, **kw: calls.append(1) or kernel(*a, **kw)
    attn = llama_prefill.LlamaPrefill._attention
    ok = True
    try:
        for nq, nk, dh, win in (
            (384, 276, DH_SLIDING, 512),
            (128, 15, DH_GLOBAL, None),
        ):
            q = torch.randn(nq, N_Q_HEADS * dh)
            k = torch.randn(nk, dh)
            v = torch.randn(nk, dh)
            args = (q, k, v, N_Q_HEADS, 1, dh, win, 1.0)
            n = len(calls)
            got = attn(_Stub("gpu"), *args)[:nk]
            if len(calls) == n:
                print(f"  Nq={nq} Nk={nk}: ran on the host, not the iGPU  FAIL")
                ok = False
                continue
            want = attn(_Stub("cpu"), *args)[:nk]
            ok &= check(f"Nq={nq} Nk={nk} dh={dh} win={win}", got, want)
    finally:
        gpu_kernels.attn_prefill = kernel
    return ok


def main():
    if not torch.cuda.is_available():
        print("SKIP: no ROCm device visible to torch")
        return 77

    import gpu_kernels as G

    dev = "cuda"
    torch.manual_seed(0)
    ok = True
    print(f"device: {torch.cuda.get_device_name(0)}")

    # --- gemv, at every projection width the model actually uses ---
    print("\ngemv  [1,K] @ [K,N]")
    for K, N in (
        (D, N_Q_HEADS * DH_GLOBAL + 2 * DH_GLOBAL),  # qkv, full layer
        (D, N_Q_HEADS * DH_SLIDING + 2 * DH_SLIDING),  # qkv, sliding layer
        (D, 2 * 6144),  # gate_up, narrow FFN
        (D, 2 * 12288),  # gate_up, wide FFN
        (6144, D),  # down, narrow
        (D, 256),  # inp_gate / model_proj (PLE)
        (256, D),  # per_layer_projection
        (D, 262144),  # lm_head -- by far the widest
    ):
        x = torch.randn(1, K, device=dev)
        w = (torch.randn(K, N, device=dev) * 0.05).to(torch.bfloat16)
        ref = (x.to(torch.bfloat16) @ w).to(torch.float32)
        ok &= check(f"K={K} N={N}", G.gemv(x, w), ref)

    # The LM head is reached as `lm_head.T`, so B's contiguous axis is K, not
    # N. Assuming otherwise reads the wrong elements and still returns
    # plausible logits -- the decode ran and produced fluent wrong tokens, so
    # only a shape test catches it.
    K, N = D, 262144
    x = torch.randn(1, K, device=dev)
    head = (torch.randn(N, K, device=dev) * 0.05).to(torch.bfloat16)
    wt = head.T  # [K, N], stride (1, K)
    assert not wt.is_contiguous()
    ref = (x.to(torch.bfloat16) @ wt).to(torch.float32)
    ok &= check(f"K={K} N={N} transposed", G.gemv(x, wt), ref)

    # The PLE pair: `inp_gate` split over K, its partials summed and the GeGLU
    # applied as `per_layer_projection` loads them.
    x = torch.randn(1, D, device=dev)
    wg = (torch.randn(D, 256, device=dev) * 0.05).to(torch.bfloat16)
    wp = (torch.randn(256, D, device=dev) * 0.05).to(torch.bfloat16)
    u = torch.randn(1, 256, device=dev)
    ref = G.gemv(G.geglu(G.gemv(x, wg), u), wp)
    got = G.gemv(G.gemv(x, wg, split_k=4), wp, glu_up=u)
    ok &= check("split-K -> GeGLU-on-load (PLE pair)", got, ref, tol=1e-4)

    ok &= _gemv_q4nx(G, dev)
    ok &= _qkv_post(G, dev)
    ok &= _gqa_slab(G, dev)
    ok &= _gemm_w4a8(G, dev)
    ok &= _codec_r(G, dev)
    ok &= _codec_m(G, dev)
    ok &= _vision(G, dev)

    # --- rmsnorm, weighted and weightless ---
    print("\nrmsnorm")
    for rows, N, has_w in ((1, D, True), (1, 256, True), (1, DH_GLOBAL, False)):
        x = torch.randn(rows, N, device=dev)
        w = torch.randn(N, device=dev) if has_w else None
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        ref = x * inv if w is None else x * inv * w
        ok &= check(f"rows={rows} N={N} w={has_w}", G.rmsnorm(x, w, RMS_EPS), ref)

    # --- the fused sublayer tail, including the per-layer out_scale ---
    # One row is a decode step; the prefill passes the whole prompt.
    print("\nrmsnorm_residual  (residual + norm(x)*w) * scale")
    for rows, N, scale in ((1, D, 1.0), (1, D, 1.37), (37, D, 1.37)):
        x = torch.randn(rows, N, device=dev)
        w = torch.randn(N, device=dev)
        r = torch.randn(rows, N, device=dev)
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        ref = (r + x * inv * w) * scale
        name = f"rows={rows} N={N} scale={scale}"
        ok &= check(name, G.rmsnorm_residual(x, w, RMS_EPS, r, scale), ref)
        w2 = torch.randn(N, device=dev)
        y, h = G.rmsnorm_residual(x, w, RMS_EPS, r, scale, next_norm=w2)
        ok &= check(f"{name} +next_norm (y)", y, ref)
        ok &= check(f"{name} +next_norm (h)", h, G.rmsnorm(ref, w2, RMS_EPS))

    # --- the per-layer inputs, all 35 layers in one launch ---
    print("\nple_combine  (rmsnorm(p*s_in)*w + t) * s_out, per layer")
    L, n, s_in, s_out = 35, 256, D**-0.5, 2**-0.5
    p = torch.randn(1, L * n, device=dev)
    w = torch.randn(n, device=dev)
    t = torch.randn(L, n, device=dev)
    ps = p.reshape(L, n) * s_in
    inv = torch.rsqrt(ps.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    ref = (ps * inv * w + t) * s_out
    ok &= check(f"L={L} n={n}", G.ple_combine(p, w, t, s_in, s_out, RMS_EPS), ref)

    # --- rope ---
    print("\nrope")
    for dh, nh in ((DH_SLIDING, N_Q_HEADS), (DH_GLOBAL, 1)):
        x = torch.randn(1, nh * dh, device=dev)
        lut = torch.randn(dh, device=dev)
        half = dh // 2
        cos, sin = lut[:half], lut[half:]
        v = x.reshape(nh, dh)
        x1, x2 = v[:, :half], v[:, half:]
        ref = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).reshape(1, -1)
        ok &= check(f"dh={dh} heads={nh}", G.rope(x, lut, nh, dh), ref)

    # --- geglu: exactness against gelu_tanh matters, see the C2 note ---
    print("\ngeglu")
    for n in (6144, 12288, 256):
        g = torch.randn(1, n, device=dev)
        u = torch.randn(1, n, device=dev)
        ref = torch.nn.functional.gelu(g, approximate="tanh") * u
        ok &= check(f"n={n}", G.geglu(g, u), ref)

    # --- logit softcap, spelled through sigmoid (see the kernel) ---
    print("\nlogit_softcap")
    for n, cap in ((262144, 30.0), (1024, 30.0)):
        x = torch.randn(n, device=dev) * 20
        ref = cap * torch.tanh(x / cap)
        ok &= check(f"n={n} cap={cap}", G.logit_softcap(x, cap), ref)

    # --- attention, including a context that does not fill BLOCK_S ---
    print("\nattn_decode  (MQA, one query row)")
    for S, dh in ((7, DH_SLIDING), (1, DH_GLOBAL), (163, DH_GLOBAL), (512, DH_SLIDING)):
        q = torch.randn(1, N_Q_HEADS * dh, device=dev)
        kc = torch.randn(S, dh, device=dev)
        vc = torch.randn(S, dh, device=dev)
        qh = q.reshape(N_Q_HEADS, dh)
        ref = (torch.softmax((qh @ kc.T) * 1.0, -1) @ vc).reshape(1, N_Q_HEADS * dh)
        ok &= check(f"S={S} dh={dh}", G.attn_decode(q, kc, vc, N_Q_HEADS, dh, 1.0), ref)

    # The same attention against the SHARED cache layout: rows REGION_W wide,
    # the head scattered as [real_lo | zeros | real_hi | zeros]. Same answer as
    # the dense case above or the layout unification is silently wrong -- and
    # silently is the word, because a mis-read cache still produces fluent
    # text. Compared against the dense call rather than against torch so that
    # only the layout is under test.
    print("\nattn_decode  (shared cache layout: strided rows, padded head)")
    KVL = _e2b_kv_layout()

    for S, dh in (
        (7, DH_SLIDING),
        (163, DH_GLOBAL),
        (512, DH_SLIDING),
        (2048, DH_SLIDING),
    ):
        q = torch.randn(1, N_Q_HEADS * dh, device=dev)
        kd = torch.randn(S, dh, device=dev).to(torch.bfloat16)
        vd = torch.randn(S, dh, device=dev).to(torch.bfloat16)
        slab = torch.zeros(S, KVL.REGION_W, dtype=torch.bfloat16, device=dev)
        slabv = torch.zeros_like(slab)
        KVL.scatter_rows(slab, kd, dh, KVL.K_REGION)
        KVL.scatter_rows(slabv, vd, dh, KVL.V_REGION)
        ks = KVL.lane_shift(dh, KVL.K_REGION)
        vs = KVL.lane_shift(dh, KVL.V_REGION)
        ref = G.attn_decode(q, kd, vd, N_Q_HEADS, dh, 1.0)
        got = G.attn_decode(q, slab, slabv, N_Q_HEADS, dh, 1.0, k_shift=ks, v_shift=vs)
        # Bit-identical, not merely close: the same values reach the same
        # accumulator in the same order, and only the address arithmetic
        # differs. A tolerance here would hide a lane map that is off by one.
        ok &= check(f"S={S} dh={dh} shifts={ks},{vs}", got, ref, tol=1e-9)

    # --- prefill shapes: N > 1, which the decode cases above never reach ---
    print("\nmatmul  [M,K]@[K,N]  (prefill)")
    for M, K, N in ((6, D, 5120), (163, D, 2 * 12288), (163, 6144, D), (37, D, 256)):
        x = torch.randn(M, K, device=dev)
        w = (torch.randn(K, N, device=dev) * 0.05).to(torch.bfloat16)
        ref = (x.to(torch.bfloat16) @ w).to(torch.float32)
        ok &= check(f"M={M} K={K} N={N}", G.matmul(x, w), ref)

    # `rot < dh` is Phi-4-mini's partial rotary (128-wide heads, 96 rotated).
    # The tail must come through untouched and the pairing must stay inside the
    # rotated slice: pairing across the whole head would reach lane 0 against a
    # tail lane and give fluent wrong text rather than an error. 128/96 is the
    # real shape; 64/34 is a rot whose half is not a power of two.
    print("\nrope_batch  (prefill; whole head and partial rotary)")
    for N, nh, dh, rot in (
        (6, N_Q_HEADS, DH_SLIDING, None),
        (163, 1, DH_GLOBAL, None),
        (37, 24, 128, 96),
        (8, 3, 64, 34),
    ):
        R = dh if rot is None else rot
        x = torch.randn(N, nh * dh, device=dev)
        lut = torch.randn(N, R, device=dev)
        half = R // 2
        cos, sin = lut[:, :half].unsqueeze(1), lut[:, half:].unsqueeze(1)
        v = x.reshape(N, nh, dh)
        x1, x2, tail = v[..., :half], v[..., half:R], v[..., R:]
        ref = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, tail], -1).reshape(
            N, nh * dh
        )
        ok &= check(
            f"N={N} heads={nh} dh={dh} rot={R}",
            G.rope_batch(x, lut, nh, dh, rot=rot),
            ref,
        )

    # A LUT that does not match the rotation is the silent failure this guards:
    # it would reinterpret the head boundary rather than raise.
    try:
        G.rope_batch(
            torch.randn(4, 2 * 128, device=dev),
            torch.randn(4, 128, device=dev),
            2,
            128,
            rot=96,
        )
        print("FAIL: rope_batch accepted a LUT wider than its rotation")
        ok = False
    except ValueError:
        print("PASS: rope_batch refuses a LUT that does not match `rot`")

    ok &= _phi4_partial_rope(dev)

    # Causal GQA, both window modes, and lengths past the window -- a key block
    # entirely outside it leaves every score masked, which is where the softmax
    # produced NaN until the running maximum was guarded. Non-powers of two on
    # purpose: the tiles are fixed, so the masked tail is the interesting part.
    print("\nattn_prefill, attn_prefill_fa  (prefill; causal GQA, windowed and not)")
    for N, dh, win in (
        (6, DH_SLIDING, 512),
        (37, DH_SLIDING, None),
        (163, DH_GLOBAL, None),
        (163, DH_SLIDING, 512),
        (700, DH_SLIDING, 512),  # past the window: the NaN case
        (1024, DH_SLIDING, 512),
        # The kernel skips key blocks the mask could only zero. These are the
        # edges of that: a prompt several windows long, where most blocks are
        # skipped; a window narrower than the default query tile, which forces
        # the tile down; and a window of one, where only the diagonal survives.
        (2040, DH_SLIDING, 512),
        (2040, DH_GLOBAL, None),
        (300, DH_SLIDING, 8),
        (300, DH_SLIDING, 1),
        (300, DH_SLIDING, 299),
    ):
        q = torch.randn(N, N_Q_HEADS * dh, device=dev)
        k = torch.randn(N, dh, device=dev)
        v = torch.randn(N, dh, device=dev)
        qh = q.reshape(N, N_Q_HEADS, dh).transpose(0, 1)
        kh = k.reshape(N, 1, dh).transpose(0, 1).repeat_interleave(N_Q_HEADS, 0)
        vh = v.reshape(N, 1, dh).transpose(0, 1).repeat_interleave(N_Q_HEADS, 0)
        mask = torch.full((N, N), float("-inf"), device=dev).triu(1)
        if win is not None:
            mask = mask + torch.full((N, N), float("-inf"), device=dev).tril(-win)
        ref = torch.softmax((qh @ kh.transpose(1, 2)) * 1.0 + mask, -1) @ vh
        ref = ref.transpose(0, 1).reshape(N, N_Q_HEADS * dh)
        # The fp16 kernel is checked on the same cases; its operands are
        # rounded to fp16, so it gets the default tolerance, not a tighter one.
        for name, got in (
            ("f32", G.attn_prefill(q, k, v, N_Q_HEADS, 1, dh, win, 1.0)),
            ("fa ", G.attn_prefill_fa(q, k, v, N_Q_HEADS, dh, win, 1.0)),
        ):
            if torch.isnan(got).any():
                print(f"  {name} N={N} dh={dh} win={win}  NaN  FAIL")
                ok = False
                continue
            ok &= check(f"{name} N={N} dh={dh} win={win}", got, ref)

    ok &= _dense_glu_and_norm(G, dev)
    ok &= _dense_qkv_post(G, dev)
    ok &= _dense_attn_decode(G, dev)
    ok &= _dense_attn_prefill(G, dev)
    ok &= _padded_key_attention(dev)

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
