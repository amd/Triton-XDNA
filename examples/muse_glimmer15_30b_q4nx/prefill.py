# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run the Muse Glimmer 1.5 30B prefill on its own.

    python prefill.py

The gate is the canonical prompt's first generated token (config.EXPECT_FIRST).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402

sys.path.insert(0, config._SHARED)

import prefill_cli  # noqa: E402
from muse_prefill import MusePrefill  # noqa: E402


def main(argv=None):
    return prefill_cli.main(MusePrefill, config, doc=__doc__, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
