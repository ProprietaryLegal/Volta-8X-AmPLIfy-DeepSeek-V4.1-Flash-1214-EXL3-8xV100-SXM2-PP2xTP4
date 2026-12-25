# SPDX-License-Identifier: Apache-2.0
"""With VLLM_DSPARK_CUT_MODE off (unset) nothing of the cut is imported by the runner's,
speculators' (the V4.1 one included), scheduler's or metrics logger's modules."""

import os
import subprocess
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2]

PROBE = """
import sys
import vllm.v1.worker.gpu.spec_decode.dspark.speculator
import vllm.v1.worker.gpu.spec_decode.dspark.v41
import vllm.v1.worker.gpu.model_runner
import vllm.v1.core.sched.scheduler
import vllm.v1.metrics.loggers
names = [m for m in sys.modules if m.endswith(("dspark.cut", "dspark.cut_state", "dspark_cut_stats"))]
print("CUT_MODULES", names)
"""


def test_off_imports_nothing():
    env = {k: v for k, v in os.environ.items() if k != "VLLM_DSPARK_CUT_MODE"}
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, cwd=ENGINE,
                       capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "CUT_MODULES []" in r.stdout, r.stdout[-500:]
