"""Low-overhead launches of @triton.jit kernels.

`fn[grid](...)` spends its host time on argument binding, specialization and
cache-key hashing in Python; a Talker frame issues many small launches, so the
host, not the GPU, sets its pace. `launch(fn, grid, ...)` takes the normal path
once per specialization and afterwards calls the compiled kernel's `run`
directly, after computing the key below (bench/launch_overhead.py).

The cache key mirrors what Triton specializes on: tensor dtype and 16-byte
alignment, ints equal to 1 / divisible by 16 / needing 64 bits, the constexpr
and launch options. Anything else it does not know about goes to the normal
path every time (not cached).
"""

import torch

_cache = {}
_constexprs = {}  # fn -> indices of its constexpr parameters
_LAUNCH_OPTS = ("num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim")


_Tensor = torch.Tensor
_raw_stream = torch._C._cuda_getCurrentRawStream


def _key(args, cidx):
    """Specialization of each positional argument (constexpr positions by value)."""
    out = []
    for i, a in enumerate(args):
        t = type(a)
        if i in cidx:
            out.append(("c", a))
        elif t is int:
            out.append((a == 1, not a & 15, -(2**31) <= a < 2**31))
        elif t is float:
            out.append("f")
        elif a is None:
            out.append(None)
        elif t is bool:
            out.append(("b", a))
        elif isinstance(a, _Tensor):
            out.append((a.dtype, not a.data_ptr() & 15))
        else:
            return None
    return tuple(out)


def launch(fn, grid, *args, **kwargs):
    """Same as fn[grid](*args, **kwargs); positional args, constexprs by keyword."""
    cidx = _constexprs.get(fn)
    if cidx is None:
        cidx = _constexprs[fn] = tuple(fn.constexprs)
    spec = _key(args, cidx)
    if spec is None:
        return fn[grid](*args, **kwargs)
    key = (fn, spec, tuple(sorted(kwargs.items())))
    entry = _cache.get(key)
    if entry is None:
        kernel = fn[grid](*args, **kwargs)
        names = fn.arg_names[len(args) :]
        tail = [kwargs[n] for n in names if n in kwargs]
        if len(tail) != len(names):  # a parameter left to its default: not cached
            return kernel
        _cache[key] = (kernel, tail)
        return kernel
    kernel, tail = entry
    g0 = grid[0]
    g1 = grid[1] if len(grid) > 1 else 1
    g2 = grid[2] if len(grid) > 2 else 1
    kernel.run(
        g0,
        g1,
        g2,
        _raw_stream(torch.cuda.current_device()),
        kernel.function,
        kernel.packed_metadata,
        None,
        None,
        None,
        *args,
        *tail,
    )
    return kernel
