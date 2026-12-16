# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The attention template's recognizer: a kernel whose
programs are flash attention's -- the q tile loaded once, a loop of key
blocks with tl.dot(q, k^T), exp2 and tl.dot(p, v, acc), the output tile and
the row statistics stored -- runs on attn_prog (a program a launch
iteration). Only a kernel whose code is one the template computes (`KNOWN`,
up to the names of its locals) is taken. Roles come from the inlined kernel
(which kernel argument each load / store site reads or writes) and the census
(shapes, counts per program); the first call of a specialization is checked
against the kernel itself on triton-cpu for one program before the template
is trusted."""

import ast
import copy
import hashlib
import math

import torch


def fingerprint(fdef):
    """The inlined kernel's code up to the names of its locals: the names of
    its parameters and of what it assigns renamed in order of appearance,
    docstrings and decorators dropped; the globals it reads (tl, ...), the
    attributes and the constants kept."""
    t = copy.deepcopy(fdef)
    local = {a.arg for a in t.args.args}
    for n in ast.walk(t):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            local.add(n.id)
    names = {}

    class Rename(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id in local:
                n.id = names.setdefault(n.id, f"v{len(names)}")
            return n

        def visit_arg(self, a):
            a.arg = names.setdefault(a.arg, f"v{len(names)}")
            self.generic_visit(a)
            return a

    t.name, t.decorator_list = "k", []
    for n in ast.walk(t):
        body = getattr(n, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            del body[0]
    t = Rename().visit(t)
    return hashlib.sha256(_canon(t).encode()).hexdigest()[:16]


#: fields of AST nodes that some Python versions have and others do not
_OPTIONAL_FIELDS = {"type_comment", "type_params", "kind"}


def _canon(n):
    """`n` as text that does not depend on the Python version: each node's
    type and its fields by name, leaving out empty and None ones (which
    `ast.dump` prints in some versions and not in others) and the fields
    only some versions have."""
    if isinstance(n, ast.AST):
        parts = [type(n).__name__]
        for f in n._fields:
            v = getattr(n, f, None)
            if f in _OPTIONAL_FIELDS or v is None or v == []:
                continue
            parts.append(f"{f}={_canon(v)}")
        return "(" + " ".join(parts) + ")"
    if isinstance(n, list):
        return "[" + ",".join(_canon(x) for x in n) + "]"
    return repr(n)


#: the kernels the template computes: the fingerprints of the forward kernel
#: of Triton's fused-attention tutorial (`_attn_fwd`, its inner loop inlined)
KNOWN = frozenset({"77a1ea88b9654673"})


def _base(name, assigns, params, seen=()):
    """The kernel parameter behind variable `name` (through `x = y`,
    `x = f(y, ...)` and `x = y + ...` assignments), or None."""
    if name in seen:
        return None
    rhs = assigns.get(name)
    if rhs is None:
        return name if name in params else None
    seen = seen + (name,)
    node = rhs
    while True:
        if isinstance(node, ast.Name):
            if node.id == name:
                return name if name in params else None
            return _base(node.id, assigns, params, seen)
        if isinstance(node, ast.Call) and node.args:
            node = node.args[0]
        elif isinstance(node, ast.BinOp):
            node = node.left
        elif isinstance(node, ast.Attribute):
            node = node.value
        else:
            return name if name in params else None


def _site_base(call, assigns, params):
    f = call.func
    if (
        isinstance(f, ast.Attribute)
        and f.attr in ("load", "store")
        and not (isinstance(f.value, ast.Name) and f.value.id in ("tl", "triton"))
    ):
        node = f.value  # a descriptor's load / store
    else:
        node = call.args[0] if call.args else call.keywords[0].value
    while isinstance(node, (ast.BinOp, ast.Subscript, ast.Attribute)):
        node = node.left if isinstance(node, ast.BinOp) else node.value
    return _base(node.id, assigns, params) if isinstance(node, ast.Name) else None


def likely(s):
    """Worth a census: two tl.dot and an exp2 in the inlined kernel."""
    src = ast.unparse(s.fdef)
    return src.count("tl.dot(") >= 2 and "exp2(" in src


def recognize(s, info, counts, bound, g):
    """The template's arguments for this call of Sliced s, or None."""
    src = ast.unparse(s.fdef)
    if src.count("tl.dot(") < 2 or "exp2(" not in src:
        return None
    params = [p.name for p in s.kernel.params]
    assigns = {}
    for n in ast.walk(s.fdef):
        if (
            isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
        ):
            assigns.setdefault(n.targets[0].id, n.value)
    L, S = s.L, s.S
    used = [k for k in range(L + S) if int(counts[:, k].max()) > 0]
    loads = [(k, _site_base(s.sites.loads[k], assigns, params)) for k in used if k < L]
    stores = [
        (k, _site_base(s.sites.stores[k - L], assigns, params)) for k in used if k >= L
    ]
    if len(stores) != 2 or any(b is None for _, b in loads + stores):
        return None
    by = {}
    for k, b in loads:
        by.setdefault(b, []).append(k)
    if len(by) != 3:
        return None
    once = [b for b, ks in by.items() if all(int(counts[:, k].max()) <= 1 for k in ks)]
    if len(once) != 1:
        return None
    qn = once[0]
    kv = [b for b in by if b != qn]
    # k: the first of the two read in the loop (min site index)
    kn, vn = sorted(kv, key=lambda b: min(by[b]))
    on = [b for k, b in stores if len(info[k][1]) == 2]
    mn = [b for k, b in stores if len(info[k][1]) == 1]
    if len(on) != 1 or len(mn) != 1:
        return None
    q, kt, v, o, M = (bound[n] for n in (qn, kn, vn, on[0], mn[0]))
    if (
        not all(torch.is_tensor(t) for t in (q, kt, v, o, M))
        or q.dim() != 4
        or not (q.shape == kt.shape == v.shape)
    ):
        return None
    Z, H, N, D = q.shape
    bm, d = info[by[qn][0]][1]
    if d != D or o.shape != q.shape or tuple(M.shape) != (Z, H, N):
        return None
    floats = [
        p.name
        for p in s.kernel.params
        if not p.is_constexpr and isinstance(bound[p.name], float)
    ]
    if len(floats) != 1:
        return None
    if tuple(g) != (N // bm, Z * H, 1):
        return None
    # causal: the masked (diagonal) blocks' data-free tl.where runs, and a
    # program sees the key blocks up to its own; full: no mask, all blocks.
    # (The counts alone do not tell them apart when one block of rows covers
    # all keys.)
    ck = torch.stack([counts[:, k] for k in by[kn]]).sum(0).view(g[1], g[0])
    bn = info[by[kn][0]][1][0]
    m = torch.arange(g[0])
    masked = s.M > 0 and int(counts[:, L + S :].max()) > 0
    want = ((m + 1) * bm) // bn if masked else torch.full_like(m, N // bn)
    if not bool((ck == want).all()):
        return None
    causal = masked
    return dict(
        q=q, k=kt, v=v, o=o, M=M, sm_scale=bound[floats[0]], causal=causal, block_m=bm
    )


def run(s, grid, args, kwargs):
    """Flash attention on the template: True when it ran (the
    user's o and M written), False when the kernel is not one."""
    from . import attention_prog as A
    from triton.backends.amd_triton_npu.driver_scope import driver_scope

    # The template replaces the whole kernel, so it takes only a kernel it is
    # known to compute; the recognizer below then finds the arguments' roles.
    if "_afp" not in s.__dict__:
        s._afp = fingerprint(s.fdef)
    if s._afp not in KNOWN:
        return False
    bound, opts = s.bind(args, dict(kwargs))
    g = grid(bound) if callable(grid) else grid
    g = tuple(g) + (1,) * (3 - len(g))
    ckey = (
        g,
        tuple(
            (tuple(v.shape), tuple(v.stride()), v.dtype) if torch.is_tensor(v) else v
            for v in bound.values()
        ),
    )
    cache = s.__dict__.setdefault("_acensus", {})
    if ckey not in cache:
        cache[ckey] = (s.census(g, math.prod(g), bound, opts), s.counts.clone())
    info, counts = cache[ckey]
    r = recognize(s, info, counts, bound, g)
    if r is None:
        return False
    Z, H, N, D = r["q"].shape
    if N % 64 or D not in (64, 128) or r["block_m"] % 32:
        return False
    o, M = A.attn_npu(r["q"], r["k"], r["v"], r["sm_scale"], r["causal"], r["block_m"])
    # (kept with this kernel's slicing, and only once the template matched it)
    checked = s.__dict__.setdefault("_achecked", {})
    if ckey not in checked:
        # the kernel itself on triton-cpu for program (0, 0), against the
        # template's rows of it: the recognizer's roles confirmed
        b2 = dict(bound)
        oc, Mc = r["o"].clone(), r["M"].clone()
        for n in bound:
            if bound[n] is r["o"]:
                b2[n] = oc
            elif bound[n] is r["M"]:
                b2[n] = Mc
        with driver_scope("cpu"):
            s.kernel[(1, 1, 1)](*b2.values(), **opts)
        bm = r["block_m"]
        eo = (oc[0, 0, :bm].float() - o[0, 0, :bm].float()).abs().max().item()
        em = (Mc[0, 0, :bm] - M[0, 0, :bm]).abs().max().item()
        if not (eo < 0.05 and em < 0.1):
            raise RuntimeError(
                f"attention template: program (0, 0) off the kernel's own (o {eo:.3g}, M {em:.3g})"
            )
        checked[ckey] = (eo, em)
    r["o"].copy_(o.to(r["o"].dtype))
    r["M"].copy_(M.to(r["M"].dtype))
    s.last = dict(
        grid=g,
        route="attention",
        causal=r["causal"],
        block_m=r["block_m"],
        check=checked[ckey],
        **{k + "_s": v for k, v in A.STATS.items()},
    )
    return True
