# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Shared NPU helpers for KernelBench solutions.

A kernel is compiled once for a fixed chunk and the flattened tensor is
streamed through it; later launches reuse the compiled module.
"""

import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.backends.amd_triton_npu.config import set_config
from triton.backends.amd_triton_npu.driver import NPUDriver

_SOLDIR = Path(__file__).resolve().parent / "solutions"
UNARY_BF16 = str(_SOLDIR / "_unary_bf16.mlir")  # arithmetic / exp / maxnumf
BINARY_BF16 = str(_SOLDIR / "_binary_bf16.mlir")  # 2-input, single-op elementwise
REDUCE_ROWS = str(_SOLDIR / "_reduce_rows.mlir")  # block of R rows summed to one

EW_BLOCK = 16384
EW_CHUNK = 1024 * EW_BLOCK  # elements per dispatch

# Block for streaming a whole EW_CHUNK through one unary/binary kernel.
EW_STREAM_BLOCK = 65536


_SCRATCH_STORES = set()


def scratch(owner, name, n, dtype):
    """A temporary of `n` elements that `owner` keeps between forwards."""
    held = owner.__dict__.setdefault("_scratch", {})
    t = held.get(name)
    if t is None or t.numel() != n or t.dtype != dtype:
        t = held[name] = torch.empty(n, dtype=dtype)
        t.zero_()
        _SCRATCH_STORES.add(t.untyped_storage().data_ptr())
    return t


def _realize_output(args):
    """Fault in the output tensor's pages before the launch.

    The output is the last tensor argument. Skipped when it shares storage
    with an input.
    """
    out = next((a for a in reversed(args) if torch.is_tensor(a)), None)
    if out is None:
        return
    store = out.untyped_storage().data_ptr()
    if store in _SCRATCH_STORES:
        return
    for a in args:
        if (
            a is not out
            and torch.is_tensor(a)
            and a.untyped_storage().data_ptr() == store
        ):
            return
    out.zero_()


@triton.jit
def block_offsets(BLOCK_SIZE: tl.constexpr):
    """tl.arange(0, BLOCK_SIZE) as an [8, BLOCK_SIZE // 8] block: the same offsets in
    the same order, in the shape the elementwise transforms split over the 8 x 4
    array (solutions/_unary_bf16.mlir, _binary_bf16.mlir, _binary_f32.mlir)."""
    return (
        tl.arange(0, 8)[:, None] * (BLOCK_SIZE // 8)
        + tl.arange(0, BLOCK_SIZE // 8)[None, :]
    )


class CachedKernel:
    """Dispatch a Triton kernel, reusing the compiled module after the first call.

    Cache key is (kernel, grid, constexpr kwargs).
    """

    def __init__(self):
        self._cache = {}

    def module(self, kernel, grid, **constexpr_kwargs):
        """The launcher module for this (kernel, grid, constexprs), or None if not built."""
        return self._cache.get((kernel, grid, tuple(sorted(constexpr_kwargs.items()))))

    def __call__(self, kernel, grid, *args, **constexpr_kwargs):
        key = (kernel, grid, tuple(sorted(constexpr_kwargs.items())))
        mod = self._cache.get(key)
        if mod is None:
            triton.runtime.driver.set_active(NPUDriver())
            kernel[grid](*args, **constexpr_kwargs)
            import triton.backends.amd_triton_npu.driver as drv

            self._cache[key] = drv._last_dispatched_module
            return
        gX = grid[0] if len(grid) > 0 else 1
        gY = grid[1] if len(grid) > 1 else 1
        gZ = grid[2] if len(grid) > 2 else 1
        _realize_output(args)
        mod.launch(
            gX, gY, gZ, None, None, None, None, *args, *constexpr_kwargs.values()
        )


def reserve_slot(mod):
    """Reserve a launch slot on a built module, or None when it has no live session."""
    if mod is None:
        return None
    try:
        return mod.reserve()
    except RuntimeError:
        return None


@contextlib.contextmanager
def release_on_error(mod, slot):
    """Give a reserved slot back if the block that fills it raises.

    A slot that never reaches a launch would otherwise stay busy, and after
    four of them every reserve() waits for good.
    """
    try:
        yield
    except BaseException:
        if slot is not None:
            mod.release_slot(slot)
        raise


def on_slot(mod, slot, launch):
    """`launch` run on a reserved slot, which is given back if the launch fails
    before the launcher takes it."""
    if slot is None:
        return launch

    def run():
        mod.use_slot(slot)
        try:
            launch()
        except BaseException:
            mod.release_slot(slot)
            raise

    return run


# Workers for `run_overlapped`.
_POOL = ThreadPoolExecutor(3, thread_name_prefix="npu-dispatch")


def run_overlapped(jobs, compiled=False):
    """Run independent dispatches so that their host staging overlaps.

    `jobs` are zero-argument callables, each ending in one launch. The first
    job runs inline unless `compiled=True`, since compiling is not thread-safe.
    """
    jobs = iter(jobs)
    if not compiled:
        first = next(jobs, None)
        if first is None:
            return
        first()
    if threading.current_thread().name.startswith("npu-dispatch"):
        for job in jobs:
            job()
        return
    for f in [_POOL.submit(job) for job in jobs]:
        f.result()


def _itemsize(dtype):
    return torch.empty(0, dtype=dtype).element_size()


_NARROW_ONLY = set()  # kernels that failed to build at a widened block


def _stream_block(dtypes):
    """Largest stream block whose per-core tiles fit L1 for these buffers."""
    per_elem = sum(_itemsize(d) for d in dtypes)
    for block in (EW_STREAM_BLOCK, EW_STREAM_BLOCK // 2):
        if per_elem * block // 8 <= 48 * 1024:
            return block
    return EW_BLOCK


class RowBroadcast:
    """`chunked_apply` input: a (rows,) vector repeated across (rows, width)."""

    def __init__(self, v, width):
        self.v, self.width = v, width

    def fill(self, buf, sl):
        w = self.width
        head = min(-sl.start % w, sl.stop - sl.start)
        r0 = (sl.start + head) // w
        full = (sl.stop - sl.start - head) // w
        if head:
            buf[:head] = self.v[sl.start // w]
        buf[head : head + full * w].view(full, w).copy_(self.v[r0 : r0 + full, None])
        if head + full * w < buf.numel():
            buf[head + full * w :] = self.v[r0 + full]


class PadRows:
    """`chunked_apply` input: a (rows, D) tensor zero-padded to (rows, width)."""

    def __init__(self, x, width):
        self.x, self.width = x, width

    def fill(self, buf, sl):
        b = buf.view(-1, self.width)
        d = self.x.shape[1]
        b[:, :d] = self.x[sl.start // self.width : sl.stop // self.width]
        b[:, d:] = 0


class Fill:
    """`chunked_apply` input: `fill(buf, sl)` writes flat elements sl into buf."""

    def __init__(self, fill):
        self.fill = fill


class Repeat:
    """`chunked_apply` input: one chunk of values repeated end to end."""

    def __init__(self, chunk):
        self.chunk = chunk

    def fill(self, buf, sl):
        buf.copy_(self.chunk)


def _numel(t, chunk):
    """Elements of input `t` one launch of `chunk` elements reads."""
    return t.numel_per(chunk) if hasattr(t, "numel_per") else chunk


def _fill(t, buf, sl):
    if hasattr(t, "fill"):
        t.fill(buf, sl)
    else:
        buf.copy_(t[sl])
    return buf


def chunked_apply(
    cached,
    kernel,
    out_flat,
    in_flats,
    block,
    chunk,
    in_dtype=None,
    out_div=1,
    **constexpr,
):
    """Apply `kernel` over flattened tensors in `chunk`-sized slices.

    The kernel signature is (*inputs, out, <constexpr...>) and the grid is
    chunk // block. Requires len % chunk == 0. With `in_dtype`, each input
    slice is cast as it is submitted. `out_div` is the reduction factor of a
    kernel that writes one element per `out_div` read. An input with a
    `numel_per(chunk)` method reads that many elements a launch, not `chunk`.
    """
    n = out_flat.numel() * out_div
    assert n % chunk == 0, f"n={n} not divisible by chunk={chunk}"

    def run(block):
        grid = (chunk // block,)

        def job(base):
            sl = slice(base, base + chunk)
            out = out_flat[base // out_div : (base + chunk) // out_div]
            mod = cached.module(kernel, grid, BLOCK_SIZE=block, **constexpr)
            slot = None if in_dtype is None else reserve_slot(mod)
            with release_on_error(mod, slot):
                if slot is None:
                    ins = [
                        (
                            _fill(t, torch.empty(_numel(t, chunk), dtype=in_dtype), sl)
                            if hasattr(t, "fill")
                            else t[sl] if in_dtype is None else t[sl].to(in_dtype)
                        )
                        for t in in_flats
                    ]
                    return lambda: cached(
                        kernel, grid, *ins, out, BLOCK_SIZE=block, **constexpr
                    )
                # Cast straight into the device buffers of a reserved slot.
                ins = []
                for i, t in enumerate(in_flats):
                    buf = torch.frombuffer(
                        mod.slot_buffer(
                            slot, i, _numel(t, chunk) * _itemsize(in_dtype)
                        ),
                        dtype=in_dtype,
                    )
                    ins.append(_fill(t, buf, sl))

            def launch():
                cached(kernel, grid, *ins, out, BLOCK_SIZE=block, **constexpr)

            return on_slot(mod, slot, launch)

        run_overlapped(job(base) for base in range(0, n, chunk))

    # Widen to the largest block that fits L1; fall back to EW_BLOCK.
    wide = block
    if (block, chunk) == (EW_BLOCK, EW_CHUNK) and kernel not in _NARROW_ONLY:
        wide = _stream_block([in_dtype or t.dtype for t in in_flats] + [out_flat.dtype])
    try:
        run(wide)
    except Exception:
        if wide == block:
            raise
        _NARROW_ONLY.add(kernel)
        run(block)
    return out_flat


def tree_reduce_dim1(
    cached, kernel, x, keepdim=False, dtype=torch.bfloat16, first=None
):
    """Reduce (B, K, N) over the middle axis with a pairwise tree of a binary op.

    `kernel` is (A, B, Out, BLOCK_SIZE) computing Out = op(A, B). `first`, if
    given, replaces it at the first level. Returns (B, N), or (B, 1, N) if keepdim.
    """
    B, K, N = x.shape
    Np = 1 << (N - 1).bit_length()
    cur = x
    while K > 1:
        half = K // 2
        per = half * Np
        if K % 2 == 0 and EW_CHUNK % per == 0:
            # A chunk is a whole number of batches; each launch reads its
            # two halves straight from `cur`.
            n = B * per
            # A level smaller than a chunk is one launch of its own size.
            chunk = n if n < EW_CHUNK and n % (2 * EW_BLOCK) == 0 else EW_CHUNK
            npad = -(-n // chunk) * chunk
            out = (
                scratch(cached, ("tree", half), npad, dtype)
                if half > 1
                else torch.empty(npad, dtype=dtype)
            )
            chunked_apply(
                cached,
                first if first is not None and cur is x else kernel,
                out,
                [Batches(cur[:, :half], Np), Batches(cur[:, half:], Np)],
                EW_BLOCK,
                chunk,
                in_dtype=dtype,
            )
            cur = out[:n].view(B, half, Np)
            K = half
            continue
        assert (
            first is None or cur is not x
        ), "first= needs the aligned path at level one"
        cur = cur.to(dtype)
        a = cur[:, :half, :].contiguous().view(-1)
        b = cur[:, half : 2 * half, :].contiguous().view(-1)
        n = a.numel()
        npad = -(-n // EW_CHUNK) * EW_CHUNK
        if npad != n:
            a = F.pad(a, (0, npad - n))
            b = F.pad(b, (0, npad - n))
        out = torch.empty(npad, dtype=dtype)
        chunked_apply(cached, kernel, out, [a, b], EW_BLOCK, EW_CHUNK)
        nxt = out[:n].view(B, half, cur.shape[2])
        if K % 2 == 1:  # odd leftover row folds in next level
            tail = cur[:, 2 * half :, :]
            nxt = torch.cat([nxt, tail], dim=1)
        cur = nxt.contiguous()
        K = cur.shape[1]
    cur = cur[:, :, :N].to(dtype)
    return cur if keepdim else cur.reshape(B, N)


def rows_reduce_dim1(
    cached, kernel, x, R=16, dtype=torch.bfloat16, first=None, level_args=None
):
    """Reduce (B, K, N) over the middle axis R rows at a time; None if the shape does not fit.

    `kernel(X, Y, BLOCK_SIZE, R)` loads a block as R rows and stores their
    reduction (`_reduce_rows.mlir`); every level reads and writes `dtype`.
    `first`, if given, is `(kernel, inputs)` for the first level: that kernel
    runs instead, with `inputs` (`chunked_apply` inputs) after x's block.
    `level_args(k)`, if given, returns more constexprs for the level that
    reduces k rows to k // R.
    """
    B, K, N = x.shape
    Np = 1 << (N - 1).bit_length()
    k = K
    while k % R == 0:
        k //= R
    n = B * K * Np
    if k != 1 or R * Np != EW_STREAM_BLOCK or (n % EW_CHUNK and n > EW_CHUNK):
        return None
    cur, k = [Batches(x, Np)], K
    if first is not None:
        kernel0, extra = first
        cur += extra
    while k > 1:
        n = B * k * Np
        chunk = EW_CHUNK if n % EW_CHUNK == 0 else n
        out = (
            scratch(cached, ("rows", k), n // R, dtype)
            if k > R
            else torch.empty(n // R, dtype=dtype)
        )
        chunked_apply(
            cached,
            kernel0 if first is not None and k == K else kernel,
            out,
            cur,
            EW_STREAM_BLOCK,
            chunk,
            in_dtype=dtype,
            out_div=R,
            R=R,
            **(level_args(k) if level_args is not None else {}),
        )
        cur, k = [out], k // R
    return cur[0].view(B, Np)[:, :N]


class Batches:
    """`chunked_apply` input: a (B, rows, n) view with each lane padded to `width`."""

    def __init__(self, view, width):
        self.view, self.width = view, width

    def fill(self, buf, sl):
        per = self.view.shape[1] * self.width
        v = self.view[sl.start // per : sl.stop // per]
        buf.view(-1, self.view.shape[1], self.width)[
            : v.shape[0], :, : v.shape[2]
        ].copy_(v)


class UnaryNPU(torch.nn.Module):
    """Base for unary elementwise solutions. Subclass sets KERNEL and TRANSFORM.

    The kernel signature is (X, Y, BLOCK_SIZE: constexpr).
    """

    KERNEL = None
    TRANSFORM = UNARY_BF16
    BLOCK = EW_STREAM_BLOCK
    CHUNK = EW_CHUNK

    def __init__(self):
        super().__init__()
        set_config(transform_tiling_script=self.TRANSFORM)
        self._ck = CachedKernel()

    def forward(self, x):
        xf = x.contiguous().view(-1)
        y = torch.empty(xf.numel(), dtype=torch.bfloat16)
        chunked_apply(
            self._ck,
            type(self).KERNEL,
            y,
            [xf],
            self.BLOCK,
            self.CHUNK,
            in_dtype=torch.bfloat16,
        )
        return y.view_as(x)
