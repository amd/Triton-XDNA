"""Qwen3-Omni Code2Wav (codec codes -> 24 kHz waveform) on Triton kernels.

Channel-last ([time, channels]) throughout, so every convolution is an implicit
GEMM (nn.conv1d) and no transposes are needed:
  codes [16, T] -> mean of 16 codebook embeddings -> 8-layer transformer
  (sliding window 72, layer scale) -> 2 x (transposed conv x2 + ConvNeXt block)
  -> conv k7 -> 4 decoder blocks (SnakeBeta + transposed conv x r + 3 residual
  units with dilations 1, 3, 9; r = 8, 5, 4, 3) -> SnakeBeta + conv k7 -> clamp.
Transposed convs are rewritten as convs with rearranged weights (see _transconv).
Lengths follow the reference exactly (each decoder block yields (T - 1) * r).
"""

import math

import torch

from . import kernels as K
from . import nn


class Code2Wav:
    def __init__(self, ckpt, device="cuda", prefix="code2wav."):
        cfg = ckpt.config["code2wav_config"]
        self.cfg = cfg
        self.Q = cfg["num_quantizers"]
        self.cb = cfg["codebook_size"]
        self.D = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.hd = self.D // self.heads
        self.window = cfg["sliding_window"]
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg["rope_theta"]
        self.total_upsample = math.prod(
            cfg["upsample_rates"] + cfg["upsampling_ratios"]
        )
        bf, f32 = torch.bfloat16, torch.float32

        def g(name, dt=bf):
            return ckpt.get(prefix + name, dt, device)

        self.embed = g("code_embedding.weight")
        self.layers = []
        for i in range(cfg["num_hidden_layers"]):
            p = f"pre_transformer.layers.{i}."
            a = p + "self_attn."
            self.layers.append(
                dict(
                    ln1=g(p + "input_layernorm.weight", f32),
                    ln2=g(p + "post_attention_layernorm.weight", f32),
                    qkv=torch.cat(
                        [
                            g(a + "q_proj.weight"),
                            g(a + "k_proj.weight"),
                            g(a + "v_proj.weight"),
                        ]
                    ),
                    o=g(a + "o_proj.weight"),
                    ls1=g(p + "self_attn_layer_scale.scale", f32),
                    gate_up=torch.cat(
                        [g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")]
                    ),
                    down=g(p + "mlp.down_proj.weight"),
                    ls2=g(p + "mlp_layer_scale.scale", f32),
                )
            )
        self.norm_w = g("pre_transformer.norm.weight", f32)
        self.upsample = []
        for i in range(len(cfg["upsampling_ratios"])):
            p = f"upsample.{i}."
            w = g(p + "0.conv.weight")  # [C_in, C_out, k = s] (ConvTranspose1d)
            s = w.shape[2]
            # out[s t + j, o] = b[o] + sum_c x[t, c] w[c, o, j]: one tap, N = (j, o)
            self.upsample.append(
                dict(
                    s=s,
                    w=w.permute(2, 1, 0)
                    .reshape(s * w.shape[1], w.shape[0])
                    .contiguous(),
                    b=g(p + "0.conv.bias").repeat(s),
                    dw=g(p + "1.dwconv.conv.weight").reshape(self.D, 7).contiguous(),
                    dwb=g(p + "1.dwconv.conv.bias"),
                    lnw=g(p + "1.norm.weight"),
                    lnb=g(p + "1.norm.bias"),
                    pw1=g(p + "1.pwconv1.weight"),
                    pb1=g(p + "1.pwconv1.bias"),
                    pw2=g(p + "1.pwconv2.weight"),
                    pb2=g(p + "1.pwconv2.bias"),
                    gamma=g(p + "1.gamma", f32),
                )
            )
        self.conv_in = (
            self._conv_w(g("decoder.0.conv.weight")),
            g("decoder.0.conv.bias"),
        )
        self.blocks = []
        for i, r in enumerate(cfg["upsample_rates"]):
            p = f"decoder.{i + 1}.block."
            w = g(p + "1.conv.weight")  # [C_in, C_out, 2r]
            cin, cout = w.shape[0], w.shape[1]
            # trimmed output u = q r + m: x[q + 1] w[:, :, m] + x[q] w[:, :, m + r].
            # As a 2-tap causal conv over rows t = q + 1 (tap 0 -> x[t-1], tap 1 -> x[t]),
            # columns (m, o), stored at row t - 1.
            wt = torch.stack([w[:, :, r:], w[:, :, :r]])  # [tap, C_in, C_out, r]
            wt = wt.permute(3, 2, 0, 1).reshape(r * cout, 2 * cin).contiguous()
            units = []
            for j in range(3):
                u = f"{p}{j + 2}."
                units.append(
                    dict(
                        dil=3**j,
                        s1=self._snake(g, u + "act1."),
                        c1=(
                            self._conv_w(g(u + "conv1.conv.weight")),
                            g(u + "conv1.conv.bias"),
                        ),
                        s2=self._snake(g, u + "act2."),
                        c2=(
                            self._conv_w(g(u + "conv2.conv.weight")),
                            g(u + "conv2.conv.bias"),
                        ),
                    )
                )
            self.blocks.append(
                dict(
                    r=r,
                    cout=cout,
                    snake=self._snake(g, p + "0."),
                    w=wt,
                    b=g(p + "1.conv.bias").repeat(r),
                    units=units,
                )
            )
        n = len(cfg["upsample_rates"]) + 1
        self.snake_out = self._snake(g, f"decoder.{n}.")
        self.conv_out = (
            self._conv_w(g(f"decoder.{n + 1}.conv.weight")),
            g(f"decoder.{n + 1}.conv.bias"),
        )
        self.offsets = (
            torch.arange(self.Q, device=device, dtype=torch.int32) * self.cb
        )[:, None]

    @staticmethod
    def _conv_w(w):
        """Conv1d weight [O, C, k] -> [O, k * C] (tap-major, as nn.conv1d reads it)."""
        return w.permute(0, 2, 1).reshape(w.shape[0], -1).contiguous()

    @staticmethod
    def _snake(g, p):
        a = g(p + "alpha", torch.float32).exp()
        return a, 1.0 / (g(p + "beta", torch.float32).exp() + 1e-9)

    @torch.no_grad()
    def __call__(self, codes):
        """codes [16, T] int (device) -> waveform [samples] fp32 in [-1, 1]."""
        return self.decode(self.front(codes))

    def out_samples(self, frames):
        """Waveform length for `frames` codec frames (each decoder block keeps
        (T - 1) * r of its input rows)."""
        t = frames * math.prod(self.cfg["upsampling_ratios"])
        for r in self.cfg["upsample_rates"]:
            t = (t - 1) * r
        return t

    @torch.no_grad()
    def front(self, codes):
        """codes [16, T] -> the decoder's input [4 T, D] bf16 (codebook mean,
        transformer, two upsampling ConvNeXt stages)."""
        T = codes.shape[1]
        dev = codes.device
        idx = (codes.int() + self.offsets).contiguous()
        h = nn.gather(self.embed, idx, torch.full(idx.shape, 1.0 / self.Q, device=dev))
        D, H, hd = self.D, self.heads, self.hd
        cu = [0, T]
        blocks = nn.varlen_blocks(cu, 64, dev)
        x = torch.empty(T, D, dtype=torch.bfloat16, device=dev)
        attn = torch.empty(T, D, dtype=torch.bfloat16, device=dev)
        for lw in self.layers:
            K.add_rmsnorm(h, None, lw["ln1"], self.eps, x)
            qkv = nn.linear(x, lw["qkv"], out_dtype=torch.bfloat16)
            nn.rope_1d(qkv, 2 * H, hd, self.theta)
            nn.attention(
                qkv[:, :D],
                qkv[:, D : 2 * D],
                qkv[:, 2 * D :],
                attn,
                cu,
                H,
                hd,
                blocks,
                causal=True,
                window=self.window,
            )
            nn.linear(attn, lw["o"], scale=lw["ls1"], res=h, out=h)
            K.add_rmsnorm(h, None, lw["ln2"], self.eps, x)
            gu = nn.linear(x, lw["gate_up"], out_dtype=torch.bfloat16)
            act = K.silu_mul(
                gu, torch.empty(T, gu.shape[1] // 2, dtype=torch.bfloat16, device=dev)
            )
            nn.linear(act, lw["down"], scale=lw["ls2"], res=h, out=h)
        y = K.add_rmsnorm(
            h,
            None,
            self.norm_w,
            self.eps,
            torch.empty(T, D, dtype=torch.bfloat16, device=dev),
        )
        for up in self.upsample:
            y = nn.conv1d(y, up["w"], up["b"], taps=1).view(-1, D)  # [s T, D]
            r = nn.dwconv7(y, up["dw"], up["dwb"])
            r = nn.layernorm(r, up["lnw"], up["lnb"], 1e-6, out_dtype=torch.bfloat16)
            r = nn.linear(
                r, up["pw1"], up["pb1"], act=nn.GELU_ERF, out_dtype=torch.bfloat16
            )
            y = nn.linear(
                r,
                up["pw2"],
                up["pb2"],
                scale=up["gamma"],
                res=y,
                out_dtype=torch.bfloat16,
            )
        return y

    @torch.no_grad()
    def decode(self, y, first_block=0):
        """Decoder input -> waveform. With first_block > 0, y is the residual
        stream entering that decoder block (conv_in and earlier blocks done)."""
        if first_block == 0:
            y = nn.conv1d(y, *self.conv_in, taps=7)
        for blk in self.blocks[first_block:]:
            y = nn.conv1d(y, blk["w"], blk["b"], taps=2, shift=1, snake=blk["snake"])
            y = y.view(-1, blk["cout"])
            for u in blk["units"]:
                z = nn.conv1d(y, *u["c1"], taps=7, dil=u["dil"], snake=u["s1"])
                y = nn.conv1d(z, *u["c2"], taps=1, snake=u["s2"], res=y)
        wav = nn.conv1d(
            y,
            *self.conv_out,
            taps=7,
            snake=self.snake_out,
            clamp=True,
            out_dtype=torch.float32,
        )
        return wav.view(-1)

    def chunked(self, codes, chunk=300, left_context=25):
        """The reference's chunked_decode: windows of `chunk` frames, each with up to
        `left_context` earlier frames whose samples are dropped."""
        out = []
        start = 0
        while start < codes.shape[1]:
            end = min(start + chunk, codes.shape[1])
            ctx = left_context if start - left_context > 0 else start
            wav = self(codes[:, start - ctx : end].contiguous())
            out.append(wav[ctx * self.total_upsample :])
            start = end
        return torch.cat(out)
