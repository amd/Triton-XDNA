# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""MLIR-AIR's dataflow in Triton: ``tl.extra.air``.

Installed like ``tl.extra.npu``, from this backend's ``language/`` directory.
These ops lower to AIR (herds, channels, L2 buffers), which is not specific
to one device; see ``superkernel.py``. ``bfp16`` marks a kernel argument, or an
L1 buffer a herd's kernel allocates, as stored in bfp16 blocks; see ``bfp16.py``.
``extern`` and ``call`` call a function of a generated object file from a
herd's kernel, as mlir-air's ``air.api.extern``; see ``extern.py``.
"""

from .bfp16 import bfp16
from .extern import buffer, call, extern, objects
from .superkernel import (
    L1,
    L2,
    Channel,
    ChannelGet,
    ChannelPut,
    CountingToken,
    TokenAcquire,
    TokenRelease,
    alloc,
    backend,
    herd,
    herd_id,
    segment,
    segment_id,
    table,
)

__all__ = [
    "Channel",
    "ChannelGet",
    "ChannelPut",
    "CountingToken",
    "L1",
    "L2",
    "alloc",
    "backend",
    "bfp16",
    "buffer",
    "call",
    "extern",
    "herd",
    "herd_id",
    "objects",
    "segment",
    "segment_id",
    "table",
    "TokenAcquire",
    "TokenRelease",
]
