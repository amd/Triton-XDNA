# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run the Qwen4-35B-A3B prefill on its own.

    python prefill.py

The gate is the first generated token: 11751 (" Paris") for the canonical
prompt.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402

sys.path.insert(0, config._SHARED)

import prefill_cli  # noqa: E402
from qwen4_prefill import Qwen4Prefill  # noqa: E402


def main(argv=None):
    return prefill_cli.main(Qwen4Prefill, config, doc=__doc__, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
