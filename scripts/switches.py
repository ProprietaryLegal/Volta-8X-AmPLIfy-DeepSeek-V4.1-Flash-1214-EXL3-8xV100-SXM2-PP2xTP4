"""switches.py RULES: do the switches of config/engine.env go together? Run by scripts/check.sh with scripts/engine_env.sh once the engine is built. No card is used.
RULES (config/switch-rules.txt): a switch, then what must be on with it, or off where a ! stands before it. All names begin with VLLM_V41_.
The engine asks the same when it starts, some of it only when the weights are on their way to the cards."""
import os
import sys
from pathlib import Path

from vllm import envs


def on(name: str) -> bool:
    key = f"VLLM_V41_{name}"
    return (getattr(envs, key) if key in envs.environment_variables else os.environ.get(key)) not in (None, False, "", "0", 0)


rules = [line.split() for line in Path(sys.argv[1]).read_text().splitlines() if line and line[0] != "#"]
wrong = [f"VLLM_V41_{name} needs VLLM_V41_{need.lstrip('!')} {'off' if need[0] == '!' else 'on'}" for name, *needs in rules if on(name)
         for need in needs if on(need.lstrip("!")) == (need[0] == "!")]
if wrong:
    sys.exit("; ".join(wrong))
print(f"{sum(on(name) for name, *_ in rules)} switches have what they need")
