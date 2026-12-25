"""links.py: do the cards hand each other data undamaged? 64 MiB between every two cards of a board, and between the boards where that goes
directly below a common PCIe switch. Run by scripts/check.sh with CUDA_VISIBLE_DEVICES in stage order; argument 1 is the list of pairs."""
import sys

import torch

pairs = [tuple(map(int, p.split(":"))) for p in sys.argv[1].split(",")]
whole = 64 << 20
for a, b in pairs:
    print(f"{a}:{b}", flush=True)  # the last line printed names the pair that hangs
    sent = torch.randint(0, 256, (whole,), dtype=torch.uint8, device=f"cuda:{a}", generator=torch.Generator(f"cuda:{a}").manual_seed(a * 8 + b))
    got = sent.to(f"cuda:{b}")
    if not torch.equal(got.cpu(), sent.cpu()):
        sys.exit("damaged")
print("ok")
