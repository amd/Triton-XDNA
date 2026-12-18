# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""LFM2: the host reference prefill, and the iGPU prefill and decode.

LFM2 is a hybrid. Six of its sixteen layers are attention (per-head QK-norm,
half-split RoPE, causal GQA); the other ten are `Lfm2ShortConv`:

    [b | c | x] = in_proj(rmsnorm(h))
    y = out_proj(c * conv(b * x))        conv: depthwise, causal, 3 positions

Both kinds then take the same SwiGLU. So a prefill hands a decode two things:
the attention layers' K and V, and each ShortConv layer's carried state, the
last two rows of `b * x`, which is the left context the next token's
convolution reads.

`Lfm2Prefill` is this stack's reference: float32 torch on the host, over the
Q4_0 weights every engine here multiplies. `Lfm2GpuDecode` is the model in
Triton on the iGPU, prefill and decode, reading the projections packed
(`gpu_kernels`). The NPU engines are `fp_superkernel.lfm2` (prefill) and
`fd_superkernel.lfm2_1_2b` (decode).

State crosses engines as `(k, v, s)`: float32 `[6, P, DK]` roped K and raw V
by attention layer, and `[10, 2, CONV_DIM]` by ShortConv layer.
"""

import numpy as np
import torch
from triton.backends.amd_triton_npu.driver_scope import driver_scope

import config as cfg
from dense_kv_layout import K_REGION, V_REGION, DenseKVGeometry, gather, scatter
from op_timer import OpTimer

D, DH, DK = cfg.D, cfg.DH, cfg.DK
NQ, NKV = cfg.N_Q_HEADS, cfg.N_KV_HEADS
EPS = cfg.RMS_EPS
N_ATTN, N_CONV = len(cfg.ATTN_LAYERS), len(cfg.CONV_LAYERS)
#: A layer's index among its own kind.
ATTN_SLOT = {L: i for i, L in enumerate(cfg.ATTN_LAYERS)}
CONV_SLOT = {L: i for i, L in enumerate(cfg.CONV_LAYERS)}


def _rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def _rope(x, lut):
    """Half-split rotation of `[N, heads * DH]` by `lut` `[N, DH]`."""
    n, half = x.shape[0], DH // 2
    c, s = lut[:, None, :half], lut[:, None, half:]
    x = x.view(n, -1, DH)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * c - b * s, b * c + a * s], -1).reshape(n, -1)


class Lfm2Prefill:
    """The float32 host forward, as the prefill class the harness takes.

    `forward` runs any rows after the ones already held, so it is also the
    reference decode (`step`). `--backend cpu` is its only placement.
    """

    PLACEMENT = {"cpu": dict(attention="cpu", gemm="cpu", shortconv="cpu")}
    NPU_OPS = ()
    SAVES_KV_NPZ = False

    def __init__(self, backend="cpu", ops=None, n_layers=cfg.N_LAYERS, max_seq=None,
                 model=None, expect_model=None):  # fmt: skip
        if backend not in self.PLACEMENT:
            raise ValueError(f"backend {backend!r}: the LFM2 reference runs on the cpu")
        if expect_model not in (None, cfg.MODEL_NAME):
            raise ValueError(f"config is {cfg.MODEL_NAME}, not {expect_model}")
        self.backend, self.model = backend, model
        self.n_layers, self.max_seq = n_layers, max_seq
        self.enabled = set()
        self.timer = OpTimer(enabled=False)
        self.dec = None
        self.clear_context()

    def load_weights(self, model=None):
        w = cfg.load_q4nx(model or self.model, n_layers=self.n_layers)
        self.embed = torch.from_numpy(w["embed"])
        self.final_norm = torch.from_numpy(w["final_norm"])
        self._w = [{k: torch.from_numpy(v) for k, v in L.items()} for L in w["layers"]]
        self._lut = None

    def _device(self, op, backend=None):
        return "cpu"

    def make_npu_resident(self):
        """Nothing to convert: every operator is on the host."""

    def attach_decoder(self, dec):
        """A decoder for `prefill` to seed with the prompt's state."""
        self.dec = dec

    def clear_context(self):
        self.current_context_length = 0
        self._k = [None] * N_ATTN
        self._v = [None] * N_ATTN
        self._s = torch.zeros(N_CONV, cfg.CONV_HALO, cfg.CONV_DIM)

    def _lut_rows(self, p0, n):
        if self._lut is None or self._lut.shape[0] < p0 + n:
            size = max(p0 + n, self.max_seq or 0, 256)
            self._lut = torch.from_numpy(cfg.rope_lut(size, np.float32))
        return self._lut[p0 : p0 + n]

    def _attention(self, h, w, slot, p0):
        n = h.shape[0]
        q = _rms((h @ w["q"]).view(n, -1, DH), w["q_norm"]).reshape(n, -1)
        k = _rms((h @ w["k"]).view(n, -1, DH), w["k_norm"]).reshape(n, -1)
        v = h @ w["v"]
        lut = self._lut_rows(p0, n)
        q, k = _rope(q, lut), _rope(k, lut)
        if self._k[slot] is not None:
            k = torch.cat([self._k[slot], k])
            v = torch.cat([self._v[slot], v])
        self._k[slot], self._v[slot] = k, v
        t, g = k.shape[0], NQ // NKV
        qh = q.view(n, NQ, DH).transpose(0, 1)
        kh = k.view(t, NKV, DH).transpose(0, 1).repeat_interleave(g, 0)
        vh = v.view(t, NKV, DH).transpose(0, 1).repeat_interleave(g, 0)
        sc = qh @ kh.transpose(1, 2) * DH**-0.5
        future = torch.arange(t)[None, :] > (p0 + torch.arange(n))[:, None]
        sc = sc.masked_fill(future[None], float("-inf"))
        return (sc.softmax(-1) @ vh).transpose(0, 1).reshape(n, -1) @ w["o"]

    def _shortconv(self, h, w, slot):
        n = h.shape[0]
        b, c, x = (h @ w["cin"]).chunk(3, -1)
        ext = torch.cat([self._s[slot], b * x])
        self._s[slot] = ext[-cfg.CONV_HALO :].clone()
        conv = sum(ext[j : j + n] * w["taps"][:, j] for j in range(cfg.CONV_TAPS))
        return (c * conv) @ w["o"]

    def forward(self, ids):
        """Rows for `ids` at the positions after those held: `[len(ids), D]`
        before the final norm."""
        p0 = self.current_context_length
        x = self.embed[torch.as_tensor(ids)]
        tap = getattr(self, "tap", None)  # a stage test's: x before each layer
        for L, w in enumerate(self._w):
            if tap:
                tap(x)
            h = _rms(x, w["attn_norm"])
            if "q" in w:
                x = x + self._attention(h, w, ATTN_SLOT[L], p0)
            else:
                x = x + self._shortconv(h, w, CONV_SLOT[L])
            h = _rms(x, w["ffn_norm"])
            g = torch.nn.functional.silu(h @ w["gate"]) * (h @ w["up"])
            x = x + g @ w["down"]
        self.current_context_length = p0 + len(ids)
        if tap:
            tap(x)
        return x

    def logits(self, x):
        return _rms(x, self.final_norm) @ self.embed.T

    @torch.no_grad()
    def prefill(self, ids):
        """The prompt's last position's logits `[VOCAB]` (float32)."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        self.clear_context()
        out = self.logits(self.forward(ids)[-1])
        if self.dec is not None:
            self.dec.seed(*self.state(), len(ids))
        return out

    @torch.no_grad()
    def step(self, token, pos):
        """One token at position `pos`: its logits, float32 numpy."""
        if pos != self.current_context_length:
            raise ValueError(f"position {pos} after {self.current_context_length} rows")
        self.step_logits = self.logits(self.forward([int(token)])[-1]).numpy()
        return self.step_logits

    def state(self):
        """`(k, v, s)` after the rows held; see the module docstring."""
        return (
            torch.stack(self._k).numpy(),
            torch.stack(self._v).numpy(),
            self._s.numpy().copy(),
        )

    def kv_stack(self):
        return self.state()[:2]

    def kv_view(self, layer_idx):
        slot = ATTN_SLOT[layer_idx]
        return self._k[slot].numpy(), self._v[slot].numpy()

    def suspend(self):
        """Nothing held on a device."""

    @property
    def _gpu_decoder(self):
        """`--decode gpu` after this prefill: the iGPU decoder, seeded with
        the prompt's state (`harness.generate_on_gpu`)."""
        dec = self.__dict__.get("_gpu_dec")
        if dec is None:
            dec = self.__dict__["_gpu_dec"] = Lfm2GpuDecode(self, max_L=self.max_seq)
        dec.seed(*self.state(), self.current_context_length)
        return dec

    def gpu_decoder(self):
        return self._gpu_decoder


class Lfm2GpuDecode:
    """Prefill and greedy decode of LFM2, in Triton, on the iGPU.

    Built from a prefiller (`pf`), as `llama_prefill.LlamaGpuDecode` is: it
    takes the model and layer count from it and leaves
    `current_context_length` and `last_first_token` on it after its own
    prefill. The projections stay packed (Codec B chunks of the Q4_0 codes);
    the prefill's GEMMs quantize activations to int8 (`gpu_kernels.gemm_w4a8`)
    and the decode's GEMVs take them as bf16, so the two are close, not equal.

    The cache is a `[6, lreg]` slab in `dense_kv_layout`'s layout, one row per
    attention layer, and a `[10, 2, CONV_DIM]` ShortConv state, both on the
    iGPU.
    """

    def __init__(self, pf, max_L, device="cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("no ROCm device visible to torch")
        self.pf, self.dev, self.max_L = pf, device, int(max_L)
        self.timer = pf.timer
        self.n_layers = pf.n_layers
        self.geom = DenseKVGeometry(N_ATTN, self.max_L, 2, DK // 2)
        self.slab = torch.zeros(
            self.geom.slab_shape(), dtype=torch.bfloat16, device=device
        )
        self.state = torch.zeros(N_CONV, cfg.CONV_HALO, cfg.CONV_DIM, device=device)
        self._load(pf.model)

    def _load(self, model):
        import gpu_kernels as gk

        packed = cfg.load_q4nx_packed(model, n_layers=self.n_layers)
        dev = self.dev

        def put(v):
            if isinstance(v, tuple):
                data, N, K = v
                return gk.Q4NXWeight(torch.from_numpy(data), N, K).to(dev)
            return torch.from_numpy(np.ascontiguousarray(v)).to(dev)

        self.w = [{k: put(v) for k, v in L.items()} for L in packed["layers"]]
        self.embed = packed["embed"]
        self.final_norm = torch.from_numpy(packed["final_norm"]).to(dev)
        # `[D, VOCAB]` as a transposed view; see `gpu_kernels.gemv`.
        self.lm_head = self.embed.to(dev).T
        self.lut = torch.from_numpy(cfg.rope_lut(self.max_L, np.float32)).to(dev)

    # ---- the state ----
    def seed(self, k, v, s, P):
        """Take a prompt's state from another engine: positions `[0, P)`."""
        if P > self.max_L:
            raise ValueError(f"{P} rows exceed the cache's {self.max_L}")
        for slot in range(N_ATTN):
            for region, rows in ((K_REGION, k[slot]), (V_REGION, v[slot])):
                rows = torch.as_tensor(rows[:P]).to(self.dev, torch.bfloat16)
                scatter(self.slab, slot, region, rows, self.geom)
        self.state.copy_(torch.as_tensor(s).to(self.dev))
        self.pf.current_context_length = P

    def export(self, P):
        """`(k, v, s)` for positions `[0, P)`, float32 numpy. A copy."""
        k, v = (
            torch.stack([gather(self.slab, i, r, self.geom, P) for i in range(N_ATTN)])
            .float()
            .cpu()
            .numpy()
            for r in (K_REGION, V_REGION)
        )
        return k, v, self.state.cpu().numpy()

    # ---- forward ----
    def _next_norm(self, L):
        return self.w[L + 1]["attn_norm"] if L + 1 < self.n_layers else self.final_norm

    def _mixer(self, h, L, pos, mm, prefill):
        """A layer's attention or ShortConv, before its out-projection, for
        rows at positions `[pos, pos + T)`."""
        import gpu_kernels as gk

        w, T = self.w[L], h.shape[0]
        if "qkv" not in w:
            slot = CONV_SLOT[L]
            y, self.state[slot] = gk.shortconv(
                mm(h, w["cin"]), w["taps"], self.state[slot]
            )
            return y
        slot = ATTN_SLOT[L]
        post = dict(q_norm=w["q_norm"], k_norm=w["k_norm"],
                    kv=(self.slab[slot], pos, self.geom))  # fmt: skip
        lut = self.lut[pos : pos + T]
        if not prefill:
            q = gk.qkv_post_gqa(mm(h, w["qkv"]), lut, NQ, NKV, DH, EPS, **post)
            return gk.attn_decode_gqa(
                q, self.slab[slot], self.geom, NQ, NKV, DH, pos + 1
            )
        q, kd, vd = gk.qkv_post_gqa(
            mm(h, w["qkv"]), lut, NQ, NKV, DH, EPS, dense_kv=True,
            out_dtype=torch.float16, **post,
        )  # fmt: skip
        return gk.attn_prefill_fa(q, kd, vd, NQ, DH, n_kv=NKV)

    def _prefill(self, ids):
        import gpu_kernels as gk

        N = len(ids)
        self.state.zero_()
        x = self.embed[torch.tensor(ids)].float().to(self.dev)
        h = gk.rmsnorm(x, self.w[0]["attn_norm"], EPS)
        for L in range(self.n_layers):
            w = self.w[L]
            y = self._mixer(h, L, 0, gk.gemm_w4a8, True)
            x, h = gk.add_rmsnorm(x, gk.gemm_w4a8(y, w["o"]), w["ffn_norm"], EPS)
            g = gk.gemm_w4a8_glu_q8(h, w["gate_up"], act="silu")
            x, h = gk.add_rmsnorm(
                x, gk.gemm_w4a8(g, w["down"]), self._next_norm(L), EPS
            )
        return gk.gemv(h[N - 1 : N], self.lm_head)[0]

    def _step(self, token, pos):
        import gpu_kernels as gk

        x = self.embed[token : token + 1].float().to(self.dev)
        h = gk.rmsnorm(x, self.w[0]["attn_norm"], EPS)
        for L in range(self.n_layers):
            w = self.w[L]
            y = self._mixer(h, L, pos, gk.gemv_q4nx, False)
            x, h = gk.add_rmsnorm(x, gk.gemv_q4nx(y, w["o"]), w["ffn_norm"], EPS)
            gu = gk.gemv_q4nx(h, w["gate_up"])
            d = gk.gemv_q4nx(gu, w["down"], glu_in=True, act="silu")
            x, h = gk.add_rmsnorm(x, d, self._next_norm(L), EPS)
        return gk.gemv(h, self.lm_head)[0]

    def prefill(self, ids):
        """The prompt into the cache. Returns its last logits, on the host."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        if len(ids) > self.max_L:
            raise ValueError(f"a {len(ids)}-token prompt exceeds {self.max_L} rows")
        with driver_scope("gpu"):
            logits = self._prefill(ids).cpu()
        self.pf.current_context_length = len(ids)
        self.pf.last_first_token = int(torch.argmax(logits))
        return logits

    def step(self, token, pos):
        """One token at position `pos`: its logits, on the iGPU."""
        if not 0 <= pos < self.max_L:
            raise ValueError(f"position {pos} is outside the cache")
        with driver_scope("gpu"):
            return self._step(token, pos)

    def generate(self, first=None, n_tokens=1, eos=()):
        """Greedy continuation, `first` included, from the rows the prefiller
        holds. Returns the ids."""
        if first is None:
            first = self.pf.last_first_token
        out = [int(first)]
        pos = self.pf.current_context_length
        with driver_scope("gpu"):
            for _ in range(max(0, n_tokens - 1)):
                if pos >= self.max_L:
                    print(f"[gpu-decode] hit the cache's {self.max_L} rows", flush=True)
                    break
                with self.timer.track("gpu_decode_step"):
                    nxt = int(torch.argmax(self._step(out[-1], pos)))
                pos += 1
                out.append(nxt)
                if nxt in eos:
                    break
        return out


class Lfm2IgpuPrefill(Lfm2Prefill):
    """`--prefill-engine igpu`: the whole prefill on the iGPU
    (`Lfm2GpuDecode.prefill`). No host weights are loaded."""

    ENGINE = "igpu"

    def __init__(self, *a, **kw):
        kw["backend"] = "cpu"
        super().__init__(*a, **kw)

    def load_weights(self, model=None):
        if model is not None:
            self.model = model
        self.gpu_decoder()

    def gpu_decoder(self):
        dec = self.__dict__.get("_gpu_dec")
        if dec is None:
            dec = self.__dict__["_gpu_dec"] = Lfm2GpuDecode(self, max_L=self.max_seq)
        return dec

    _gpu_decoder = property(gpu_decoder)

    def clear_context(self):
        self.current_context_length = 0

    def prefill(self, ids):
        dec = self.gpu_decoder()
        logits = dec.prefill(ids)
        if self.dec is not None:
            self.dec.seed(*self.state(), self.current_context_length)
        return logits

    def state(self):
        return self.gpu_decoder().export(self.current_context_length)

    def kv_view(self, layer_idx):
        k, v, _ = self.state()
        slot = ATTN_SLOT[layer_idx]
        return k[slot], v[slot]


class Lfm2NpuPrefill(Lfm2Prefill):
    """`--prefill-engine triton-fused`: the prefill on one NPU device of
    Triton superkernels (`fp_superkernel.lfm2`). No host weights are loaded."""

    ENGINE = "triton-fused"

    def __init__(self, *a, **kw):
        kw["backend"] = "cpu"
        super().__init__(*a, **kw)

    def load_weights(self, model=None):
        import airsrc

        airsrc.register_air_examples()
        from fp_superkernel import lfm2 as F
        from fp_superkernel.build import fused_prefill

        built = fused_prefill("lfm2_1_2b_q4nx", F.DESC)
        print(
            f"[triton-fused-prefill] {built['build_dir']} "
            f"({'cached' if built['cached'] else 'built'})",
            flush=True,
        )
        self._fused = F.Lfm2Prefill(built["build_dir"])
        self._fused.load_weights(model or self.model)
        # every op's first launch, here rather than in the first prompt
        self._fused.prefill([cfg.PROMPT[0]])

    def clear_context(self):
        self.current_context_length = 0

    def prefill(self, ids):
        from dense_fused_prefill import run_fused

        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        logits = np.asarray(run_fused(self._fused, ids), np.float32)
        self.current_context_length = len(ids)
        if self.dec is not None:
            self.dec.seed(*self.state(), len(ids))
        return torch.from_numpy(logits)

    def state(self):
        f = self._fused
        k, v = (np.stack([f.kv_view(L)[i] for L in cfg.ATTN_LAYERS]) for i in (0, 1))
        return k, v, np.stack([f.conv_state(L) for L in cfg.CONV_LAYERS])

    def kv_view(self, layer_idx):
        return self._fused.kv_view(layer_idx)

    def suspend(self):
        self._fused.suspend()


Lfm2Prefill.IGPU_CLASS = Lfm2IgpuPrefill
Lfm2Prefill.TRITON_FUSED_CLASS = Lfm2NpuPrefill
