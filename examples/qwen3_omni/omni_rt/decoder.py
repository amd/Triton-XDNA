"""Qwen3-style decoder on Triton kernels with a paged KV cache.

One class serves the Thinker (W4A16 linears and experts), the Talker (bf16,
experts plus a sigmoid-gated shared expert) and the code predictor (dense MLP,
its bf16 linears quantized to W4A16 at load). Attention: q/k RMSNorm,
interleaved MRoPE (text positions repeat the same value on all three axes, which
reduces to ordinary RoPE), GQA, causal.

Inputs are token ids (embedded here) or embedding rows. Media rows can be
replaced (embeds), deepstack features added after the first layers (deep), and
one layer's input hidden state captured for given rows (capture), which is how
the Talker reads the Thinker's layer 24.
"""

import copy

import torch

from omni_igpu.attn_block import attn_block_decode
from omni_igpu.paged_attention import DecodeWorkspace, kv_decode, kv_prefill

from . import kernels as K
from . import nn
from .moe import MoE

BLOCK_SIZE = 16


class KVCache:
    """K and V for every layer: [L, blocks, BLOCK_SIZE, kv_heads, head_dim].

    bf16. dual=True adds an int8 copy with fp32 scales [L, blocks, BLOCK_SIZE,
    kv_heads]: prefill reads the bf16 cache, decode the int8 copy (half the
    bytes per decode step, at 1.5x the KV memory)."""

    def __init__(self, layers, num_blocks, kv_heads, head_dim, device, dual=False):
        shape = (layers, num_blocks, BLOCK_SIZE, kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.v = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.dual = dual
        self.ks = self.vs = self.k8 = self.v8 = None
        if dual:
            self.ks = torch.zeros(shape[:-1], dtype=torch.float32, device=device)
            self.vs = torch.zeros(shape[:-1], dtype=torch.float32, device=device)
            self.k8 = torch.zeros(shape, dtype=torch.int8, device=device)
            self.v8 = torch.zeros(shape, dtype=torch.int8, device=device)
        self.num_blocks = num_blocks
        self.free = list(range(num_blocks - 1, -1, -1))

    def alloc(self, n):
        if n > len(self.free):
            raise MemoryError(f"KV cache full: need {n} blocks, {len(self.free)} free")
        return [self.free.pop() for _ in range(n)]

    def release(self, blocks):
        self.free.extend(reversed(blocks))


class Batch:
    """One forward step's metadata, all device tensors.

    Prefill (decode=False): tokens of several sequences back to back (varlen).
    Decode (decode=True): exactly one token per sequence.
    """

    def __init__(
        self,
        positions,
        slots,
        block_table,
        seq_lens,
        cu_seqlens_q,
        last_rows,
        decode,
    ):
        self.positions = positions  # [3, T] int32 (t, h, w)
        self.slots = slots  # [T] int32
        self.block_table = block_table  # [S, max_blocks] int32
        self.seq_lens = seq_lens  # [S] int32, including this step's tokens
        self.cu_seqlens_q = cu_seqlens_q  # [S + 1] int32
        self.last_rows = last_rows  # [S] int32: row of each sequence's last token
        self.decode = decode


class Decoder:
    def __init__(
        self,
        ckpt,
        cfg,
        prefix,
        kind,
        max_tokens=2048,
        max_seqs=8,
        max_seq_len=65536,
        device="cuda",
    ):
        """kind: 'thinker' | 'talker' | 'code_predictor' (weight names and formats).

        The Thinker's linears and experts are W4A16 in the checkpoint; the code
        predictor's bf16 linears are quantized to W4A16 group 32 at load
        (kernels.quant_w4, round to nearest)."""
        self.kind = kind
        self.cfg = cfg
        self.L = cfg["num_hidden_layers"]
        self.H = cfg["hidden_size"]
        self.QH = cfg["num_attention_heads"]
        self.KH = cfg["num_key_value_heads"]
        self.HD = cfg["head_dim"]
        self.eps = cfg["rms_norm_eps"]
        self.vocab = cfg["vocab_size"]
        rs = cfg.get("rope_scaling") or {}
        self.mrope = rs.get("mrope_section", [24, 20, 20])
        self.scale = self.HD**-0.5
        bf, f32 = torch.bfloat16, torch.float32
        quant = kind == "thinker"
        rtn = kind == "code_predictor"
        p = prefix + "model."

        def dense(name):  # a linear: W4 (Thinker), RTN W4 (code predictor) or bf16
            if quant:
                return ckpt.w4(name, device)
            w = ckpt.get(name + ".weight", bf, device)
            return K.quant_w4(w) if rtn else w

        def dense_cat(names):
            if quant:
                return ckpt.w4_cat(names, device)
            w = torch.cat([ckpt.get(n + ".weight", bf, "cpu") for n in names]).to(
                device
            )
            return K.quant_w4(w) if rtn else w

        self.embed_w = None
        if kind == "thinker":
            self.embed_w = ckpt.get(p + "embed_tokens.weight", bf, device)
            self.head = ckpt.get(prefix + "lm_head.weight", bf, device)
        elif kind == "talker":
            self.embed_w = ckpt.get(p + "codec_embedding.weight", bf, device)
            self.head = ckpt.get(prefix + "codec_head.weight", bf, device)
        else:
            self.head = None  # per-step heads, owned by the code predictor wrapper
        self.norm_w = ckpt.get(p + "norm.weight", f32, device)
        self.layers = []
        for i in range(self.L):
            q = f"{p}layers.{i}."
            a = q + "self_attn."
            lw = dict(
                ln1=ckpt.get(q + "input_layernorm.weight", f32, device),
                ln2=ckpt.get(q + "post_attention_layernorm.weight", f32, device),
                qkv=dense_cat([a + "q_proj", a + "k_proj", a + "v_proj"]),
                o=dense(a + "o_proj"),
                qn=ckpt.get(a + "q_norm.weight", f32, device),
                kn=ckpt.get(a + "k_norm.weight", f32, device),
            )
            if kind == "code_predictor":
                lw["gate_up"] = dense_cat([q + "mlp.gate_proj", q + "mlp.up_proj"])
                lw["down"] = dense(q + "mlp.down_proj")
            else:
                ne = cfg["num_experts"]
                lw["gate"] = ckpt.get(
                    q + "mlp.gate.weight", torch.float16 if quant else bf, device
                )
                if quant:
                    lw["w13"] = ckpt.w4_experts(
                        q + "mlp.experts", ne, ["gate_proj", "up_proj"], device
                    )
                    lw["w2"] = ckpt.w4_experts(
                        q + "mlp.experts", ne, ["down_proj"], device
                    )
                else:
                    e = q + "mlp.experts."
                    lw["w13"] = torch.stack(
                        [
                            torch.cat(
                                [
                                    ckpt.get(f"{e}{j}.gate_proj.weight", bf, "cpu"),
                                    ckpt.get(f"{e}{j}.up_proj.weight", bf, "cpu"),
                                ]
                            )
                            for j in range(ne)
                        ]
                    ).to(device)
                    lw["w2"] = torch.stack(
                        [
                            ckpt.get(f"{e}{j}.down_proj.weight", bf, "cpu")
                            for j in range(ne)
                        ]
                    ).to(device)
                if cfg.get("shared_expert_intermediate_size", 0):
                    s = q + "mlp.shared_expert."
                    lw["sh_gate_up"] = dense_cat([s + "gate_proj", s + "up_proj"])
                    lw["sh_down"] = dense(s + "down_proj")
                    lw["sh_g"] = ckpt.get(
                        q + "mlp.shared_expert_gate.weight", bf, device
                    ).reshape(-1)
            self.layers.append(lw)
        self.cos_sin = K.rope_table(self.HD, cfg["rope_theta"], max_seq_len, device)
        self._alloc(max_tokens, max_seqs, max_seq_len, device)

    def _alloc(self, max_tokens, max_seqs, max_seq_len, device):
        """Per-call workspaces (everything a forward writes besides the KV cache)."""
        cfg, kind = self.cfg, self.kind
        bf, f32 = torch.bfloat16, torch.float32
        self.moe = None
        if kind != "code_predictor":
            self.moe = MoE(
                cfg["num_experts"],
                cfg["num_experts_per_tok"],
                self.H,
                cfg["moe_intermediate_size"],
                cfg["norm_topk_prob"],
                max_tokens,
                device,
            )
        self.dws = DecodeWorkspace(max_seqs, self.QH, self.HD, max_seq_len, 512, device)
        # the longest sequence the workspaces and the rotary table cover
        self.max_seq_len = min(max_seq_len, self.cos_sin.shape[0])
        f = dict(device=device)
        T = max_tokens
        self.max_tokens = T
        self.h = torch.empty(T, self.H, dtype=f32, **f)
        self.x = torch.empty(T, self.H, dtype=bf, **f)
        self.qkv = torch.empty(T, (self.QH + 2 * self.KH) * self.HD, dtype=bf, **f)
        self.q = torch.empty(T, self.QH * self.HD, dtype=bf, **f)
        self.attn = torch.empty(T, self.QH * self.HD, dtype=bf, **f)
        self.o = torch.empty(T, self.H, dtype=bf, **f)
        self.m = torch.empty(T, self.H, dtype=bf, **f)
        inter = max(
            cfg.get("intermediate_size", 0) if kind == "code_predictor" else 0,
            cfg.get("shared_expert_intermediate_size", 0),
        )
        if inter:
            self.gu = torch.empty(T, 2 * inter, dtype=bf, **f)
            self.act = torch.empty(T, inter, dtype=bf, **f)
            self.sh = torch.empty(T, self.H, dtype=bf, **f)
        self.xl = torch.empty(max_seqs, self.H, dtype=bf, **f)
        self.logits = torch.empty(max_seqs, self.vocab, dtype=f32, **f)
        self.next_ids = torch.empty(max_seqs, dtype=torch.int32, **f)
        self.iota = torch.arange(T, dtype=torch.int32, **f)

    def fork(self, max_tokens=None, max_seqs=None, max_seq_len=None, device="cuda"):
        """A second Decoder sharing the weights (and any KV cache it is given)
        but with its own workspaces, so two forwards can run on two streams."""
        other = copy.copy(self)
        other._alloc(
            max_tokens or self.max_tokens,
            max_seqs or self.xl.shape[0],
            max_seq_len or self.dws.max_segs * self.dws.seg_tokens,
            device,
        )
        return other

    def new_cache(self, num_blocks, device="cuda", dual=False):
        return KVCache(self.L, num_blocks, self.KH, self.HD, device, dual)

    def _mlp(self, lw, x, out):
        T = x.shape[0]
        if "gate_up" in lw:  # dense (code predictor)
            K.lin(x, lw["gate_up"], self.gu[:T])
            K.silu_mul(self.gu[:T], self.act[:T])
            return K.lin(self.act[:T], lw["down"], out)
        self.moe(x, lw["gate"], lw["w13"], lw["w2"], out)
        if "sh_gate_up" in lw:
            K.lin(x, lw["sh_gate_up"], self.gu[:T])
            K.silu_mul(self.gu[:T], self.act[:T])
            K.lin(self.act[:T], lw["sh_down"], self.sh[:T])
            K.shared_add(out, self.sh[:T], x, lw["sh_g"])
        return out

    def _decode_int8(self, batch, q, attn, kc, vc, ks, vs):
        T = q.shape[0]
        q3, a3 = q.view(T, self.QH, self.HD), attn.view(T, self.QH, self.HD)
        return kv_decode(
            q3,
            kc,
            vc,
            batch.block_table,
            batch.seq_lens,
            self.dws.max_segs * self.dws.seg_tokens,
            self.scale,
            self.dws,
            ks,
            vs,
            out=a3,
            tile=32,
            num_warps=2,  # bench/kv_int8_decode_sweep.py
        )

    def forward(
        self,
        ids,
        batch,
        cache,
        embeds=None,
        deep=None,
        capture=None,
        head=True,
        inputs=None,
    ):
        """Run the decoder over T rows: ids [T], or inputs [T, H] (embeddings).

        embeds: (rows [R] int32, values [R, H]) replacing those rows' embeddings.
        deep: (rows, [values] * k) added after decoder layers 0..k-1.
        capture: (layer, rows, out [R, H]) gets the hidden state entering `layer`
        (or a list of them).
        head: True for self.head, a tensor for another head, False for none.
        Returns (normalized last-token hidden states xl [S, H], logits or None).
        """
        T = batch.slots.shape[0]
        S = batch.seq_lens.shape[0]
        caps = (
            []
            if capture is None
            else (capture if isinstance(capture, list) else [capture])
        )
        assert T <= self.max_tokens and S <= self.xl.shape[0]
        h, x, qkv, q, attn, o, m = (
            b[:T] for b in (self.h, self.x, self.qkv, self.q, self.attn, self.o, self.m)
        )
        if ids is not None:
            K.embed(ids, self.embed_w, h)
        elif inputs is not None:
            K.gather_add(inputs, None, self.iota[:T], h)
        if embeds is not None:
            nn.scatter_rows(embeds[1], embeds[0], h)
        delta = None
        for i, lw in enumerate(self.layers):
            for cap in caps:
                if cap[0] == i:
                    K.gather_add(h, delta, cap[1], cap[2])
            kc, vc = cache.k[i], cache.v[i]
            K.add_rmsnorm(h, delta, lw["ln1"], self.eps, x)
            K.lin(x, lw["qkv"], qkv)
            if not batch.decode:
                # prefill: q, the cache and (dual) its int8 copy in one launch
                K.qk_prep_tiles(
                    qkv,
                    lw["qn"],
                    lw["kn"],
                    self.eps,
                    self.cos_sin,
                    batch.positions,
                    batch.slots,
                    q,
                    self.QH,
                    self.KH,
                    self.mrope,
                    kv=(kc, vc),
                    kv8=(
                        (cache.k8[i], cache.v8[i], cache.ks[i], cache.vs[i])
                        if cache.dual
                        else None
                    ),
                )
                kv_prefill(
                    q.view(T, self.QH, self.HD),
                    kc,
                    vc,
                    batch.block_table,
                    batch.cu_seqlens_q,
                    batch.seq_lens,
                    self.scale,
                    attn.view(T, self.QH, self.HD),
                    waves_per_eu=6,
                )  # tuned
            elif cache.dual:
                # keep the int8 copy current; decode attends over it
                k8, v8, ks, vs = cache.k8[i], cache.v8[i], cache.ks[i], cache.vs[i]
                K.qk_prep(
                    qkv,
                    lw["qn"],
                    lw["kn"],
                    self.eps,
                    self.cos_sin,
                    batch.positions,
                    batch.slots,
                    q,
                    k8,
                    v8,
                    self.QH,
                    self.KH,
                    self.mrope,
                    ks,
                    vs,
                )
                K.qk_prep(
                    qkv,
                    lw["qn"],
                    lw["kn"],
                    self.eps,
                    self.cos_sin,
                    batch.positions,
                    batch.slots,
                    q,
                    kc,
                    vc,
                    self.QH,
                    self.KH,
                    self.mrope,
                )
                self._decode_int8(batch, q, attn, k8, v8, ks, vs)
            else:
                attn_block_decode(
                    qkv,
                    lw["qn"],
                    lw["kn"],
                    self.eps,
                    self.cos_sin,
                    batch.positions,
                    self.mrope,
                    kc,
                    vc,
                    batch.slots,
                    batch.block_table,
                    batch.seq_lens,
                    self.QH,
                    self.KH,
                    self.scale,
                    self.dws,
                    attn,
                )
            K.lin(attn, lw["o"], o)
            K.add_rmsnorm(h, o, lw["ln2"], self.eps, x)
            self._mlp(lw, x, m)
            delta = m
            if deep is not None and i < len(deep[1]):
                # the layer's output is h + delta; adding to h is the same
                nn.scatter_rows(deep[1][i], deep[0], h, add=True)
        for cap in caps:  # capture layer L: the last layer's output
            if cap[0] == self.L:
                K.gather_add(h, delta, cap[1], cap[2])
        xl = self.xl[:S]
        K.add_rmsnorm(h, delta, self.norm_w, self.eps, xl, rows=batch.last_rows)
        if head is False:
            return xl, None
        w = self.head if head is True else head
        logits = K.linear(xl, w, self.logits[:S, : w.shape[0]])
        return xl, logits

    def greedy(self, logits, ban=None):
        return K.argmax(logits, self.next_ids[: logits.shape[0]], ban)
