"""Qwen3-Omni vision encoder (ViT, 27 blocks) on Triton kernels.

Input: pixel patches [N, 3 * 2 * 16 * 16] and per-image grids (t, h, w) from
media.image_patches. Output: image token embeddings [N / 4, 2048] and three
deepstack feature sets [N / 4, 2048] (added to the Thinker's hidden states after
decoder layers 0, 1, 2 at the image token rows).
"""

import torch

from . import nn


class VisionEncoder:
    def __init__(self, ckpt, device="cuda", prefix="thinker.visual."):
        cfg = ckpt.config["thinker_config"]["vision_config"]
        self.cfg = cfg
        self.D = cfg["hidden_size"]
        self.heads = cfg["num_heads"]
        self.hd = self.D // self.heads
        self.merge = cfg["spatial_merge_size"]
        self.deepstack = cfg["deepstack_visual_indexes"]
        f16 = torch.float16

        def g(name):
            return ckpt.get(prefix + name, f16, device)

        self.patch_w = g("patch_embed.proj.weight").reshape(self.D, -1).contiguous()
        self.patch_b = g("patch_embed.proj.bias")
        self.pos_embed = g("pos_embed.weight")
        self.side = int(self.pos_embed.shape[0] ** 0.5)
        self.blocks = []
        for i in range(cfg["depth"]):
            p = f"blocks.{i}."
            self.blocks.append(
                {
                    k: g(p + v)
                    for k, v in dict(
                        n1w="norm1.weight",
                        n1b="norm1.bias",
                        n2w="norm2.weight",
                        n2b="norm2.bias",
                        qkv_w="attn.qkv.weight",
                        qkv_b="attn.qkv.bias",
                        o_w="attn.proj.weight",
                        o_b="attn.proj.bias",
                        fc1_w="mlp.linear_fc1.weight",
                        fc1_b="mlp.linear_fc1.bias",
                        fc2_w="mlp.linear_fc2.weight",
                        fc2_b="mlp.linear_fc2.bias",
                    ).items()
                }
            )

        def merger(p):
            return {
                k: g(p + v)
                for k, v in dict(
                    lnw="ln_q.weight",
                    lnb="ln_q.bias",
                    w0="mlp.0.weight",
                    b0="mlp.0.bias",
                    w2="mlp.2.weight",
                    b2="mlp.2.bias",
                ).items()
            }

        self.merger = merger("merger.")
        self.mergers = [merger(f"merger_list.{i}.") for i in range(len(self.deepstack))]

    def _positions(self, grids, device):
        """Bilinear pos-embed indices/weights and (h, w) rotary positions, in the
        merge-block-major patch order the processor emits."""
        idx, wts, hw = [], [], []
        m, side = self.merge, self.side
        for t, h, w in grids:
            hg = torch.linspace(0, side - 1, h)
            wg = torch.linspace(0, side - 1, w)
            hf, wf = hg.int(), wg.int()
            hc, wc = (hf + 1).clamp(max=side - 1), (wf + 1).clamp(max=side - 1)
            dh, dw = hg - hf, wg - wf
            corners = [
                (hf[:, None] * side + wf[None, :]),
                (hf[:, None] * side + wc[None, :]),
                (hc[:, None] * side + wf[None, :]),
                (hc[:, None] * side + wc[None, :]),
            ]
            cw = [
                (1 - dh)[:, None] * (1 - dw)[None, :],
                (1 - dh)[:, None] * dw[None, :],
                dh[:, None] * (1 - dw)[None, :],
                dh[:, None] * dw[None, :],
            ]
            hi = torch.arange(h).view(h // m, m)
            wi = torch.arange(w).view(w // m, m)
            order = (
                (hi[:, :, None, None] * w + wi[None, None, :, :])
                .transpose(1, 2)
                .flatten()
            )
            order = order.repeat(t)
            idx.append(torch.stack([c.flatten()[order] for c in corners]))
            wts.append(torch.stack([c.flatten()[order] for c in cw]))
            hh, ww = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            shape = (h // m, m, w // m, m)
            hh = hh.reshape(shape).transpose(1, 2).flatten()
            ww = ww.reshape(shape).transpose(1, 2).flatten()
            hw.append(torch.stack([hh, ww], 1).repeat(t, 1))
        return (
            torch.cat(idx, 1).int().to(device),
            torch.cat(wts, 1).float().to(device),
            torch.cat(hw).int().contiguous().to(device),
        )

    def _merge(self, x, mw, post):
        """x [N, D] fp32 -> [N / 4, 2048] fp32 (LayerNorm before or after the 2x2 shuffle)."""
        n4 = x.shape[0] // 4
        if post:
            h = nn.layernorm(x.view(n4, 4 * self.D), mw["lnw"], mw["lnb"], 1e-6)
        else:
            h = nn.layernorm(x, mw["lnw"], mw["lnb"], 1e-6).view(n4, 4 * self.D)
        h = nn.linear(h, mw["w0"], mw["b0"], act=nn.GELU_ERF)
        return nn.linear(h, mw["w2"], mw["b2"], out_dtype=torch.float32)

    @torch.no_grad()
    def __call__(self, patches, grids):
        dev = patches.device
        n = patches.shape[0]
        idx, wts, hw = self._positions(grids, dev)
        pos = nn.gather(self.pos_embed, idx, wts)
        h = nn.linear(
            patches.to(torch.float16),
            self.patch_w,
            self.patch_b,
            res=pos,
            out_dtype=torch.float32,
        )
        cu = [0]
        for t, gh, gw in grids:
            for _ in range(t):
                cu.append(cu[-1] + gh * gw)
        blocks = nn.varlen_blocks(cu, 64, dev)
        D, H, hd = self.D, self.heads, self.hd
        attn = torch.empty(n, D, dtype=torch.float16, device=dev)
        deep = []
        for i, b in enumerate(self.blocks):
            x = nn.layernorm(h, b["n1w"], b["n1b"], 1e-6)
            qkv = nn.linear(x, b["qkv_w"], b["qkv_b"])
            nn.rope_2d(qkv, hw, H, hd)
            nn.attention(
                qkv[:, :D], qkv[:, D : 2 * D], qkv[:, 2 * D :], attn, cu, H, hd, blocks
            )
            nn.linear(attn, b["o_w"], b["o_b"], res=h, out=h)
            x = nn.layernorm(h, b["n2w"], b["n2b"], 1e-6)
            x = nn.linear(x, b["fc1_w"], b["fc1_b"], act=nn.GELU_TANH)
            nn.linear(x, b["fc2_w"], b["fc2_b"], res=h, out=h)
            if i in self.deepstack:
                deep.append(
                    self._merge(h, self.mergers[self.deepstack.index(i)], post=True)
                )
        return self._merge(h, self.merger, post=False), deep
