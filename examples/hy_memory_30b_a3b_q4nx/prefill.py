# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Run the Hy-Memory-30B-A3B prefill on its own.

    python prefill.py

The gate is the first generated token: 13847 (" Paris") for the canonical
prompt, from the prompt's last position through the final norm and the LM head
on the CPU. The device is `hy_superkernel.prefill`'s, built on first use and
cached.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402

sys.path.insert(0, config._SHARED)

import prefill_cli  # noqa: E402
from hy_prefill import HyMemoryPrefill  # noqa: E402


def main(argv=None):
    return prefill_cli.main(HyMemoryPrefill, config, doc=__doc__, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
