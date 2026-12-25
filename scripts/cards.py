#!/usr/bin/env python3
"""cards.py [auto | N,N,...]: the eight cards in stage order, as nvidia-smi numbers them, on one line; or a refusal that says what is missing.

The build needs eight Tesla V100 with 32 GB on two NVLink boards: the four cards of a stage add up their results over NVLink many times in every
layer. auto takes two groups of four that all reach each other by NVLink; if there are more, two whose cards meet below one PCIe switch, so that
the hand-off between the stages is direct. Inside a group the order is the bus order: another order rounds some sums differently.
"""
import itertools
import re
import subprocess
import sys


def refuse(text: str) -> None:
    sys.exit(f"cards.py: {text}")


def smi(*arguments: str) -> str:
    try:
        return subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True, check=True).stdout
    except FileNotFoundError:
        refuse("nvidia-smi is not there: the NVIDIA driver is not installed (550 to 580, see RUNNING.md, What you need)")
    except subprocess.CalledProcessError as error:
        refuse(f"nvidia-smi failed: {(error.stdout + error.stderr).strip()[:300]}")


def links(text: str) -> dict[tuple[int, int], str]:
    """`nvidia-smi topo -m` as {(card, card): NV2, PXB, PHB ...}."""
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", line).split() for line in text.splitlines()]
    top = next(line for line in lines if "GPU0" in line and line[0] != "X")
    columns = [int(name[3:]) for name in top if re.fullmatch(r"GPU\d+", name)]
    out = {}
    for line in lines:
        if line and line is not top and re.fullmatch(r"GPU\d+", line[0]):
            for other, kind in zip(columns, line[1:]):
                out[int(line[0][3:]), other] = kind
    return out


def near(a: tuple[int, ...], b: tuple[int, ...], how: dict[tuple[int, int], str]) -> bool:
    return all(how[x, y] in ("PIX", "PXB") or how[x, y].startswith("NV") for x, y in zip(a, b))


def stages(cards: list[int], how: dict[tuple[int, int], str]) -> list[tuple[int, ...]] | None:
    """Two groups of four, each joined by NVLink throughout, near each other if any are; cards that fit nowhere are left out. None: there are no two."""
    whole = [g for g in itertools.combinations(sorted(cards), 4) if all(how[a, b].startswith("NV") for a, b in itertools.combinations(g, 2))]
    pairs = [(a, b) for a, b in itertools.combinations(whole, 2) if not set(a) & set(b)]
    return list(max(pairs, key=lambda p: near(*p, how))) if pairs else None


def main() -> None:
    wish = sys.argv[1] if len(sys.argv) > 1 else "auto"
    names = {}
    for line in smi("--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits").splitlines():
        if line.count(", ") != 2:
            refuse(f"nvidia-smi names no card: {line}")
        index, name, memory = line.split(", ")
        names[int(index)] = (name, int(memory) if memory.isdigit() else 0)  # some display cards say [N/A]
    fit = [i for i, (name, memory) in names.items() if "V100" in name and memory > 30000]
    if len(fit) < 8:
        seen = ", ".join(f"{n} x {name} {memory} MiB" for (name, memory), n in {v: list(names.values()).count(v) for v in names.values()}.items()) or "no card"
        refuse(f"this build needs eight Tesla V100 with 32 GB, here are {len(fit)} ({seen})")
    how = links(smi("topo", "-m"))
    if wish == "auto":
        found = stages(fit, how)
        if found is None:
            refuse("there are no two groups of four V100 that all reach each other by NVLink. `nvidia-smi topo -m` shows the connections; a card without "
                   "its links is often one that is not seated well. PCIe cards cannot run this build")
        order = [c for g in found for c in g]
    else:
        if not re.fullmatch(r"\d+(,\d+){7}", wish) or len(set(wish.split(","))) != 8:
            refuse(f"CARDS must be auto or eight different card numbers with commas, it is {wish}")
        order = [int(c) for c in wish.split(",")]
        for c in order:
            if c not in fit:
                refuse(f"card {c} of CARDS is not a V100 with 32 GB of this machine")
        for s in range(2):
            for a, b in itertools.combinations(order[4 * s:4 * s + 4], 2):
                if not how[a, b].startswith("NV"):
                    refuse(f"cards {a} and {b} of stage {s + 1} have no NVLink between them (nvidia-smi says {how[a, b]})")
    print(",".join(map(str, order)))


if __name__ == "__main__":
    main()
