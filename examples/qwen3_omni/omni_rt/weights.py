"""Load checkpoint tensors from safetensors straight to the GPU.

W4 weights get their rows padded (PAD_WORDS int32 / PAD_SCALES fp16) so row
strides are not powers of two (see kernels.py); kernels use shape[-1] for K and
stride for addressing, so the padding is invisible to them.
"""

import json
import os

import torch
from safetensors import safe_open

PAD_WORDS = 8
PAD_SCALES = 8


def _pad(t, n):
    out = t.new_zeros(*t.shape[:-1], t.shape[-1] + n)
    out[..., : t.shape[-1]] = t
    return out[..., : t.shape[-1]]


class Checkpoint:
    def __init__(self, path):
        self.path = path
        self.config = json.load(open(os.path.join(path, "config.json")))
        index = json.load(open(os.path.join(path, "model.safetensors.index.json")))
        self.map = index["weight_map"]
        self._files = {}

    def _file(self, name):
        f = self.map[name]
        if f not in self._files:
            self._files[f] = safe_open(os.path.join(self.path, f), "pt", device="cpu")
        return self._files[f]

    def has(self, name):
        return name in self.map

    def get(self, name, dtype=None, device="cuda"):
        t = self._file(name).get_tensor(name)
        if dtype is not None:
            t = t.to(dtype)
        return t.to(device)

    def w4_raw(self, prefix, device="cuda"):
        """(packed [N, K/8] int32, scales [N, K/32] fp16) of a quantized linear."""
        return (
            self.get(prefix + ".weight_packed", device=device),
            self.get(prefix + ".weight_scale", device=device),
        )

    def w4(self, prefix, device="cuda"):
        return self.w4_cat([prefix], device)

    def w4_cat(self, prefixes, device="cuda", pad=True):
        parts = [self.w4_raw(p, device="cpu") for p in prefixes]
        p = torch.cat([p for p, _ in parts])
        s = torch.cat([s for _, s in parts])
        if pad:
            p, s = _pad(p.to(device), PAD_WORDS), _pad(s.to(device), PAD_SCALES)
        return p.to(device), s.to(device)

    def w4_experts(self, prefix, n, names, device="cuda"):
        """Stack experts prefix.{e}.{names} -> ([E, N, K/8], [E, N, K/32])."""
        packed, scales = [], []
        for e in range(n):
            p, s = self.w4_cat([f"{prefix}.{e}.{nm}" for nm in names], "cpu", pad=False)
            packed.append(p)
            scales.append(s)
        return (
            _pad(torch.stack(packed).to(device), PAD_WORDS),
            _pad(torch.stack(scales).to(device), PAD_SCALES),
        )
