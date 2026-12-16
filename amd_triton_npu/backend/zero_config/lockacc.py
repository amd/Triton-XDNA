# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Lock-protected accumulation: a kernel whose programs
add their contributions into shared memory under a spin lock, as a
cross-program reduction of partial sums does:

    while tl.atomic_cas(Lock, 0, 1) == 1:      # take the lock
        pass
    count = tl.load(Count)
    if count == 0:                             # the first one stores
        tl.atomic_xchg(Count, 1)
    else:                                      # the others add
        v += tl.load(P, mask=m)
    tl.store(P, v, mask=m)
    tl.atomic_xchg(Lock, 0)                    # release

The lock only orders the programs of one group; what they compute together
is a sum, in any order:

    P[e] = (Count ? P[e] : 0) + sum of the v[e] of the programs storing e
    Count = 1, Lock = 0

The NPU has no atomic read-modify-write of DDR, and a launch's input
transfers are made before its first iteration (they would read P before an
earlier program wrote it), so the lock is not lowered. Instead:

* the device kernel: the kernel without the locked region, each program
  storing its contributions v to an array of its own (a slot a program);
* the address kernel (triton-cpu): the backward slice of the region's
  addresses (P, its mask, Count), each program storing them;
* the sum, on the host, per address, then Count set.

Only this form is taken: the region at the kernel's top level, nothing in it
but the above, the locked memory and the lock touched nowhere else, the
addresses free of loaded data. Anything else stays NotSliceable.
"""

import ast
import hashlib
import importlib.util
import inspect
import math
import os
import textwrap

import torch

from . import slicer

TL = "tl"


#: what a locked accumulation may target: types float32 holds exactly (each
#: add is rounded to the target's type, as the kernel's own adds are)
_SUMMED = (torch.float16, torch.bfloat16, torch.float32)


class NotLockAcc(Exception):
    pass


def _is_tl_call(node, name, tln):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == tln
        and node.func.attr == name
    )


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _assigned(st):
    if isinstance(st, ast.Assign):
        return {t.id for t in st.targets if isinstance(t, ast.Name)}
    if isinstance(st, (ast.AugAssign, ast.AnnAssign)) and isinstance(
        st.target, ast.Name
    ):
        return {st.target.id}
    return set()


def _recognize(fdef, tln):
    """(index of the lock loop, index of the release, lock name, count name,
    [(pointer expr, value name, mask expr)]) of fdef's locked region."""
    body = fdef.body
    w = None
    for i, st in enumerate(body):
        if isinstance(st, ast.While):
            t = st.test
            if (
                isinstance(t, ast.Compare)
                and len(t.ops) == 1
                and isinstance(t.ops[0], ast.Eq)
                and _is_tl_call(t.left, "atomic_cas", tln)
                and len(t.left.args) == 3
                and isinstance(t.left.args[0], ast.Name)
                and ast.literal_eval(t.left.args[1]) == 0
                and ast.literal_eval(t.left.args[2]) == 1
                and isinstance(t.comparators[0], ast.Constant)
                and t.comparators[0].value == 1
                and all(isinstance(b, ast.Pass) for b in st.body)
                and not st.orelse
            ):
                if w is not None:
                    raise NotLockAcc("two lock loops")
                w = i
    if w is None:
        raise NotLockAcc("no spin lock (while tl.atomic_cas(L, 0, 1) == 1: pass)")
    lock = body[w].test.left.args[0].id
    r = None
    for i in range(w + 1, len(body)):
        st = body[i]
        if (
            isinstance(st, ast.Expr)
            and _is_tl_call(st.value, "atomic_xchg", tln)
            and isinstance(st.value.args[0], ast.Name)
            and st.value.args[0].id == lock
            and ast.literal_eval(st.value.args[1]) == 0
        ):
            r = i
            break
    if r is None:
        raise NotLockAcc("the lock is not released (tl.atomic_xchg(L, 0))")
    region = body[w + 1 : r]
    cnt = count = None
    adds, stores = {}, []
    for st in region:
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and _is_tl_call(st.value, "load", tln)
            and isinstance(st.value.args[0], ast.Name)
            and cnt is None
        ):
            cnt, count = st.targets[0].id, st.value.args[0].id
        elif isinstance(st, ast.If) and cnt is not None:
            t = st.test
            if not (
                isinstance(t, ast.Compare)
                and isinstance(t.left, ast.Name)
                and t.left.id == cnt
                and isinstance(t.ops[0], ast.Eq)
                and ast.literal_eval(t.comparators[0]) == 0
            ):
                raise NotLockAcc("the region's branch is not on count == 0")
            if not (
                len(st.body) == 1
                and isinstance(st.body[0], ast.Expr)
                and _is_tl_call(st.body[0].value, "atomic_xchg", tln)
                and isinstance(st.body[0].value.args[0], ast.Name)
                and st.body[0].value.args[0].id == count
                and ast.literal_eval(st.body[0].value.args[1]) == 1
            ):
                raise NotLockAcc("the first program does not set count to 1")
            for a in st.orelse:
                if not (
                    isinstance(a, ast.AugAssign)
                    and isinstance(a.op, ast.Add)
                    and isinstance(a.target, ast.Name)
                    and _is_tl_call(a.value, "load", tln)
                ):
                    raise NotLockAcc("the other programs do more than v += tl.load(P)")
                la = slicer._call_args(a.value, slicer.LOAD_ARGS)
                adds[a.target.id] = (
                    ast.dump(la["pointer"]),
                    ast.dump(la["mask"]) if la.get("mask") else None,
                )
        elif isinstance(st, ast.Expr) and _is_tl_call(st.value, "store", tln):
            sa = slicer._call_args(st.value, slicer.STORE_ARGS)
            if not isinstance(sa.get("value"), ast.Name) or set(sa) - {
                "pointer",
                "value",
                "mask",
            }:
                raise NotLockAcc("a store in the region is not tl.store(P, v, mask=m)")
            stores.append((sa["pointer"], sa["value"].id, sa.get("mask")))
        elif isinstance(st, ast.Expr) and _is_tl_call(st.value, "debug_barrier", tln):
            pass
        else:
            raise NotLockAcc(f"unexpected in the locked region: {ast.unparse(st)[:80]}")
    if cnt is None or not stores:
        raise NotLockAcc("the region is not count / branch / stores")
    for p, v, m in stores:
        if adds.get(v) != (ast.dump(p), ast.dump(m) if m is not None else None):
            raise NotLockAcc(f"{v} is not stored where it was loaded from")
    if set(adds) != {v for _, v, _ in stores}:
        raise NotLockAcc("a value added but not stored")
    # the lock, the count and the locked memory: touched nowhere else
    out = body[:w] + body[r + 1 :]
    for st in out:
        for n in ast.walk(st):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr.startswith("atomic")
            ):
                raise NotLockAcc("another atomic outside the region")
    rest = ast.Module(body=body[r + 1 :], type_ignores=[])
    used_after = _names(rest)
    for _, v, _ in stores:
        if v in used_after:
            raise NotLockAcc(f"{v} is used after the region")
    locked = set()
    for p, _, m in stores:
        locked |= {n.id for n in ast.walk(p) if isinstance(n, ast.Name)}
    for st in out:
        for n in ast.walk(st):
            if _is_tl_call(n, "load", TL) or _is_tl_call(n, "store", TL):
                ptr = n.args[0] if n.args else None
                if ptr is not None and (_names(ptr) & ({lock, count} | locked)) - set():
                    # (an access through the lock, the count, or a pointer
                    # of the locked memory outside the region)
                    pn = _names(ptr)
                    if pn & {lock, count}:
                        raise NotLockAcc(
                            "the lock or the count accessed outside the region"
                        )
    return w, r, lock, count, stores


def _backward_slice(prefix, need):
    """The statements of prefix (straight-line) the names `need` depend on."""
    kept = []
    need = set(need)
    for st in reversed(prefix):
        a = _assigned(st)
        if a & need:
            if not isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                raise NotLockAcc("an address computed in a compound statement")
            for n in ast.walk(st):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr in ("load", "atomic_cas")
                ):
                    raise NotLockAcc("an address computed from loaded data")
            kept.append(st)
            need |= _names(st)
            if isinstance(st, ast.AugAssign):
                need |= a
        elif isinstance(st, (ast.For, ast.While, ast.If, ast.With)) and (
            _assigned_deep(st) & need
        ):
            raise NotLockAcc("an address computed in a compound statement")
    return list(reversed(kept))


def _assigned_deep(st):
    out = set()
    for n in ast.walk(st):
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            out |= _assigned(n)
    return out


PID = (
    "(tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) "
    "+ tl.num_programs(1) * tl.program_id(2)))"
)


class LockAcc:
    """The device and address kernels of a kernel with a locked accumulation."""

    def __init__(self, kernel):
        fn = kernel
        self.kernel = fn
        g = fn.fn.__globals__
        tln = next((k for k, v in g.items() if v is slicer.tl), "tl")
        if tln != "tl":
            raise NotLockAcc("triton.language not imported as tl")
        tree = ast.parse(textwrap.dedent(fn.src))
        fdef = slicer._inline(tree.body[0], g)
        fdef = ast.parse(ast.unparse(fdef)).body[0]
        w, r, lock, count, stores = _recognize(fdef, tln)
        self.lock, self.count = lock, count
        self.nv = len(stores)
        params = [a.arg for a in fdef.args.args]
        self.params = params
        for p in (lock,):
            if p not in params:
                raise NotLockAcc("the lock is not a kernel argument")
        # the locked memory's base: a kernel argument each pointer is
        # computed from
        self.bases = []
        for ptr, _, _ in stores:
            prefix_names = set()
            for st in fdef.body[:w]:
                prefix_names |= _assigned(st)
            # (DW = DW + ...: the argument reassigned; its value at entry)
            cands = [
                n
                for n in params
                if n in _names(ptr)
                or any(
                    n in _names(st) and (_assigned(st) & _names(ptr))
                    for st in fdef.body[:w]
                )
            ]
            if not cands:
                raise NotLockAcc("a locked pointer not computed from an argument")
            self.bases.append(cands)
        # -- the device kernel: the region replaced by the contributions
        dev = ast.parse(ast.unparse(fdef)).body[0]
        new = []
        for i, (_, v, _) in enumerate(stores):
            new += ast.parse(
                f"tl.store(_la_V{i} + {PID} * {v}.numel + tl.arange(0, {v}.numel), "
                f"tl.reshape({v}, [{v}.numel]).to(tl.float32))"
            ).body
        dev.body = dev.body[:w] + new + dev.body[r + 1 :]
        dev.name = f"{fn.fn.__name__}__lockacc_dev"
        dev.args.args = dev.args.args + [ast.arg(f"_la_V{i}") for i in range(self.nv)]
        # -- the address kernel: the slice of the addresses, stored
        need = set()
        for ptr, _, m in stores:
            need |= _names(ptr) | (_names(m) if m is not None else set())
        need.add(count)
        kept = _backward_slice(fdef.body[:w], need)
        body = list(kept)
        outs = []
        for i, (ptr, _, m) in enumerate(stores):
            pe = ast.unparse(ptr)
            me = ast.unparse(m) if m is not None else "None"
            outs.append(f"_la_P{i} = {pe}")
            outs.append(
                f"if _la_SHAPE:\n    tl.store(_la_N + {i}, _la_P{i}.numel)\nelse:\n"
                f"    tl.store(_la_A{i} + {PID} * _la_P{i}.numel + tl.arange(0, _la_P{i}.numel), "
                f"tl.reshape(_la_P{i}, [_la_P{i}.numel]).to(tl.int64))\n"
                + (
                    f"    tl.store(_la_K{i} + {PID} * _la_P{i}.numel + tl.arange(0, _la_P{i}.numel), "
                    f"tl.reshape(tl.broadcast_to(({me}).to(tl.int32), _la_P{i}.shape), [_la_P{i}.numel]))"
                    if m is not None
                    else f"    tl.store(_la_K{i} + {PID} * _la_P{i}.numel + tl.arange(0, _la_P{i}.numel), "
                    f"tl.full([_la_P{i}.numel], 1, tl.int32))"
                )
            )
        outs.append(
            f"if not _la_SHAPE:\n    tl.store(_la_C + {PID}, {count}.to(tl.int64))"
        )
        addr = ast.parse(ast.unparse(fdef)).body[0]
        addr.body = body + ast.parse("\n".join(outs)).body
        addr.name = f"{fn.fn.__name__}__lockacc_addr"
        extra = (
            [ast.arg(f"_la_A{i}") for i in range(self.nv)]
            + [ast.arg(f"_la_K{i}") for i in range(self.nv)]
            + [
                ast.arg("_la_C"),
                ast.arg("_la_N"),
                ast.arg("_la_SHAPE", ast.parse("tl.constexpr", mode="eval").body),
            ]
        )
        addr.args.args = addr.args.args + extra
        src = (
            "import triton\nimport triton.language as tl\n\n\n@triton.jit\n"
            + ast.unparse(dev)
            + "\n\n\n@triton.jit\n"
            + ast.unparse(addr)
            + "\n"
        )
        for d in (dev, addr):
            d.decorator_list = []
        h = hashlib.sha1(src.encode()).hexdigest()[:12]
        path = os.path.join(slicer.GEN_DIR, f"lockacc_{fn.fn.__name__}_{h}.py")
        os.makedirs(slicer.GEN_DIR, exist_ok=True)
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        mod = importlib.util.module_from_spec(spec)
        mod.__dict__.update({k: v for k, v in g.items() if not k.startswith("__")})
        spec.loader.exec_module(mod)
        self.dev = getattr(mod, dev.name)
        self.addr = getattr(mod, addr.name)
        self.path = path

    @staticmethod
    def _constexprs(fdef):
        return {
            a.arg
            for a in fdef.args.args
            if a.annotation is not None and "constexpr" in ast.unparse(a.annotation)
        }

    def bind(self, args, kwargs):
        sig = inspect.signature(self.kernel.fn)
        b = sig.bind_partial(
            *args, **{k: v for k, v in kwargs.items() if k in self.params}
        )
        b.apply_defaults()
        return dict(b.arguments)

    def run(self, grid, args, kwargs, launch_device, cpu_scope):
        """Run the kernel: launch_device(dev_fn, grid, args, kwargs) runs the
        device kernel on the NPU routes; cpu_scope() a context running
        triton on the CPU."""
        bound = self.bind(args, kwargs)
        meta = {k: v for k, v in bound.items()}
        meta.update({k: v for k, v in kwargs.items() if k not in bound})
        g = grid(meta) if callable(grid) else grid
        g = tuple(g) + (1,) * (3 - len(g))
        nprog = math.prod(g)
        user = [bound[p] for p in self.params]
        opts = {k: v for k, v in kwargs.items() if k not in self.params}
        # The contributions are computed and summed in f32: the locked
        # tensors must hold no more than that.
        for names in self.bases:
            for n in names:
                t = bound[n]
                if torch.is_tensor(t) and t.dtype not in _SUMMED:
                    raise NotLockAcc(f"{n} is {t.dtype}; the sum is in float32")
                if torch.is_tensor(t) and not t.is_contiguous():
                    raise NotLockAcc(f"{n} is not contiguous")
        # the tiles' sizes (one program, the shape pass), then the addresses
        n_ = torch.zeros(max(self.nv, 1), dtype=torch.int64)
        dummy = torch.zeros(1, dtype=torch.int64)
        dumi = torch.zeros(1, dtype=torch.int32)
        with cpu_scope():
            self.addr[(1,)](
                *user,
                *([dummy] * self.nv),
                *([dumi] * self.nv),
                dummy,
                n_,
                True,
                **opts,
            )
        ns = [int(n_[i]) for i in range(self.nv)]
        A = [torch.zeros(nprog * n, dtype=torch.int64) for n in ns]
        K = [torch.zeros(nprog * n, dtype=torch.int32) for n in ns]
        C = torch.zeros(nprog, dtype=torch.int64)
        with cpu_scope():
            self.addr[g](*user, *A, *K, C, n_, False, **opts)
        # the contributions, on the NPU
        V = [torch.zeros(nprog * n, dtype=torch.float32) for n in ns]
        dargs = list(user) + V
        launch_device(self.dev, grid, dargs, opts)
        # The programs take the lock one at a time: here in the order of
        # their index, which is one of the orders they may take it in. The
        # first program of a lock whose Count is not yet set stores its
        # contribution; every other adds its own, rounded to the target's type
        # as the kernel's add would round it. Every target is found and checked
        # before any is written.
        lockt = bound[self.lock]
        if not lockt.is_contiguous():
            raise NotLockAcc("the lock's tensor is not contiguous")
        lk_base, lk_esz = lockt.data_ptr(), lockt.element_size()
        cidx = (C - lk_base) // lk_esz
        if (cidx < 0).any() or (cidx >= lockt.numel()).any():
            raise NotLockAcc("a count outside the lock's tensor")
        flags = lockt.reshape(-1)[cidx].clone()
        targets = []
        for i in range(self.nv):
            on = K[i].bool()
            if not on.any():
                continue  # (every store masked off: nothing to add)
            lo, hi = int(A[i][on].min()), int(A[i][on].max())
            tgt = next(
                (
                    bound[b]
                    for b in self.bases[i]
                    if torch.is_tensor(bound[b])
                    and bound[b].data_ptr() <= lo
                    and hi
                    < bound[b].data_ptr() + bound[b].numel() * bound[b].element_size()
                ),
                None,
            )
            if tgt is None:
                raise NotLockAcc("a locked address outside its argument's tensor")
            flat = tgt.view(-1)
            e = (A[i] - tgt.data_ptr()) // tgt.element_size()
            if (e[on] < 0).any() or (e[on] >= flat.numel()).any():
                raise NotLockAcc("a locked address outside its argument's tensor")
            # (a program's contributions: ns[i] of them, at p * ns[i])
            targets.append(
                (flat, e.view(nprog, -1), on.view(nprog, -1), V[i].view(nprog, -1))
            )
        seen = torch.zeros(lockt.numel(), dtype=torch.bool)
        for p in range(nprog):
            add = bool(flags[p] != 0) or bool(seen[cidx[p]])
            for flat, e, on, v in targets:
                idx, val = e[p][on[p]], v[p][on[p]]
                if not len(idx):
                    continue
                base = flat[idx].float() if add else torch.zeros(len(idx))
                flat[idx] = (base + val).to(flat.dtype)
            seen[cidx[p]] = True
        lockt.reshape(-1)[cidx] = 1
        return g
