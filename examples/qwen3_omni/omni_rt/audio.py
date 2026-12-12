"""Qwen3-Omni audio encoder (3 convs + 32 transformer layers) on Triton kernels.

Input: log-mel [128, frames] (media.log_mel). Output: audio token embeddings
[media.audio_tokens(frames), 2048] fp32.
"""

import torch

from . import nn


def _after_cnn(n):
    return (((n + 1) // 2 + 1) // 2 + 1) // 2


class AudioEncoder:
    def __init__(self, ckpt, device="cuda", prefix="thinker.audio_tower."):
        cfg = ckpt.config["thinker_config"]["audio_config"]
        self.cfg = cfg
        self.D = cfg["d_model"]
        self.heads = cfg["encoder_attention_heads"]
        self.hd = self.D // self.heads
        self.n_window = cfg["n_window"]
        self.n_window_infer = cfg["n_window_infer"]
        f16 = torch.float16

        def g(name):
            return ckpt.get(prefix + name, f16, device)

        self.convs = [
            (g(f"conv2d{i}.weight").contiguous(), g(f"conv2d{i}.bias"))
            for i in (1, 2, 3)
        ]
        self.conv_out = g("conv_out.weight")
        self.layers = []
        for i in range(cfg["encoder_layers"]):
            p = f"layers.{i}."
            a = p + "self_attn."
            self.layers.append(
                dict(
                    n1w=g(p + "self_attn_layer_norm.weight"),
                    n1b=g(p + "self_attn_layer_norm.bias"),
                    n2w=g(p + "final_layer_norm.weight"),
                    n2b=g(p + "final_layer_norm.bias"),
                    qkv_w=torch.cat(
                        [
                            g(a + "q_proj.weight"),
                            g(a + "k_proj.weight"),
                            g(a + "v_proj.weight"),
                        ]
                    ),
                    qkv_b=torch.cat(
                        [
                            g(a + "q_proj.bias"),
                            g(a + "k_proj.bias"),
                            g(a + "v_proj.bias"),
                        ]
                    ),
                    o_w=g(a + "out_proj.weight"),
                    o_b=g(a + "out_proj.bias"),
                    fc1_w=g(p + "fc1.weight"),
                    fc1_b=g(p + "fc1.bias"),
                    fc2_w=g(p + "fc2.weight"),
                    fc2_b=g(p + "fc2.bias"),
                )
            )
        self.ln_w, self.ln_b = g("ln_post.weight"), g("ln_post.bias")
        self.p1_w, self.p1_b = g("proj1.weight"), g("proj1.bias")
        self.p2_w, self.p2_b = g("proj2.weight"), g("proj2.bias")
        self.pos = nn.sinusoids(cfg["max_source_positions"], self.D).to(device)

    @torch.no_grad()
    def __call__(self, mel):
        """mel [128, T] -> [tokens, 2048] fp32."""
        dev = self.pos.device
        T = mel.shape[1]
        chunk = self.n_window * 2
        lens = [chunk] * (T // chunk) + ([T % chunk] if T % chunk else [])
        L = max(lens)
        x = torch.zeros(len(lens), 1, mel.shape[0], L, dtype=torch.float16)
        for i, n in enumerate(lens):  # host-side chunk/pad of the input features
            x[i, 0, :, :n] = mel[:, i * chunk : i * chunk + n]
        x = x.to(dev)
        for j, (w, b) in enumerate(self.convs):
            x = nn.conv2d_s2(x, w, b, act=nn.GELU_ERF, w_major=(j == 2))
        nb, lt = x.shape[0], x.shape[1]
        rows = x.view(nb * lt, -1)  # [(chunk, t), 480 * 16]
        t_idx = torch.arange(lt, device=dev, dtype=torch.int32).repeat(nb)
        pos = nn.gather(self.pos, t_idx)
        h_all = nn.linear(rows, self.conv_out, res=pos, out_dtype=torch.float32)
        valid = [i * lt + t for i, n in enumerate(lens) for t in range(_after_cnn(n))]
        h = nn.gather(h_all, torch.tensor(valid, dtype=torch.int32, device=dev))
        n = h.shape[0]
        win = _after_cnn(chunk) * (self.n_window_infer // chunk)
        cu = list(range(0, n, win)) + [n]
        blocks = nn.varlen_blocks(cu, 64, dev)
        D, H, hd = self.D, self.heads, self.hd
        attn = torch.empty(n, D, dtype=torch.float16, device=dev)
        for lw in self.layers:
            xn = nn.layernorm(h, lw["n1w"], lw["n1b"], 1e-5)
            qkv = nn.linear(xn, lw["qkv_w"], lw["qkv_b"])
            nn.attention(
                qkv[:, :D], qkv[:, D : 2 * D], qkv[:, 2 * D :], attn, cu, H, hd, blocks
            )
            nn.linear(attn, lw["o_w"], lw["o_b"], res=h, out=h)
            xn = nn.layernorm(h, lw["n2w"], lw["n2b"], 1e-5)
            xn = nn.linear(xn, lw["fc1_w"], lw["fc1_b"], act=nn.GELU_ERF)
            nn.linear(xn, lw["fc2_w"], lw["fc2_b"], res=h, out=h)
        xn = nn.layernorm(h, self.ln_w, self.ln_b, 1e-5)
        xn = nn.linear(xn, self.p1_w, self.p1_b, act=nn.GELU_ERF)
        return nn.linear(xn, self.p2_w, self.p2_b, out_dtype=torch.float32)
