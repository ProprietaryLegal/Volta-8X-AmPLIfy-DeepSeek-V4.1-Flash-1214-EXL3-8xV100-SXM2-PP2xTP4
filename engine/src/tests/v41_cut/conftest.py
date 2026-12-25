# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the DSpark confidence cut under Model Runner V2.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=<engine tree> \
        python -m pytest tests/v41_cut --confcutdir=tests/v41_cut

The cut's reference is the old runner's own arithmetic
(``DSparkProposer._select_verification_lengths``), an implementation that
exists apart from the new code.
"""

import os
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("tests/v41_cut run on CPU only: set CUDA_VISIBLE_DEVICES=")

import vllm  # noqa: E402

ENGINE = Path(__file__).resolve().parents[2]
if not vllm.__file__.startswith(str(ENGINE / "vllm") + "/"):
    raise RuntimeError(f"vllm imported from {vllm.__file__}, not {ENGINE}")
