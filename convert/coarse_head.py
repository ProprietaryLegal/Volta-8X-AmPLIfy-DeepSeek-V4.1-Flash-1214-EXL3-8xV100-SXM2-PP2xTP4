# SPDX-License-Identifier: Apache-2.0
"""coarse_head.py GGUF STATES OUT: the drafter's coarse head, the file that VLLM_V41_GUESS6 names, on processors, in about a minute and a half.

    OMP_NUM_THREADS=10 build/venv/bin/python convert/coarse_head.py models/converted/dense.gguf states.pt guess6.pt

GGUF    the file of the model that holds ``output.weight`` in Q5_K, the output head the drafter shares.
STATES  what the drafter hands that head on texts of your choice: a torch file with a list, an entry a batch of places, each with ``x``
        [places, 5, 5120] FP16, the drafter's five rows behind its last norm (the anchor word and four empty rows, the main model's states
        before the place). The file on the model page was made from 7,070 rows of public texts. Other keys are not read. This program does not
        record them.
OUT     guess6.pt; its digest goes beside it as guess6.sha256, which the engine asks for.

The coarse head is the best of its size for these states: with W the head less its column means and S the spread of the states, the 768
directions that carry the most of W S Wt, a tenth of S put evenly on all inputs so that a new text finds its directions too. They are turned
at random, which makes the numbers of a row alike in size, and kept in eight bits; the words' rows on them in four bits, one unit a word.
``mark`` is each word's row against one fixed line of numbers: the engine compares it with the head it has loaded and refuses another head.

The same STATES gave that file again to the last bit (torch 2.10, ten threads, the same machine); another torch, processor or number
of threads may round the eigenvectors otherwise. A file from other states is made the same way and works, but its guesses may be kept less
often: judge it before use. The probabilities of the text do not depend on it: the check behind the guesses reads the odds they were drawn from.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Final

import numpy as np
import torch
from torch import Tensor

VOCAB: Final = 129280
WIDTH: Final = 5120
DIRECTIONS: Final = 768
EVEN: Final = 0.1  # share of the states' spread that is put evenly on all inputs
SIZE: Final = 8.0  # of a state's number on a direction: FP16 on the card, far from both ends
BLOCK: Final = 8080


class Head:
    """output.weight in Q5_K: 256 weights in 176 bytes, a scale and a least value for every 32."""

    def __init__(self, raw: np.ndarray) -> None:
        raw = raw.reshape(VOCAB, WIDTH // 256, 176)
        self.scale, self.least = torch.empty((VOCAB, WIDTH // 32), dtype=torch.float16), torch.empty((VOCAB, WIDTH // 32), dtype=torch.float16)
        self.code = torch.empty((VOCAB, WIDTH), dtype=torch.uint8)
        for a in range(0, VOCAB, 4096):
            part = np.asarray(raw[a : a + 4096])
            n, b = len(part), part[..., 4:16].astype(np.int32)
            of = part[..., :4].copy().view(np.float16).astype(np.float32)
            scale = np.concatenate((b[..., :4] & 63, (b[..., 8:12] & 15) | (b[..., :4] >> 6) << 4), -1)
            least = np.concatenate((b[..., 4:8] & 63, (b[..., 8:12] >> 4) | (b[..., 4:8] >> 6) << 4), -1)
            self.scale[a : a + n] = torch.from_numpy((of[..., :1] * scale).reshape(n, -1))
            self.least[a : a + n] = torch.from_numpy((-of[..., 1:] * least).reshape(n, -1))
            high, low = part[..., 16:48], part[..., 48:176].reshape(n, -1, 4, 32)
            code = np.empty((n, WIDTH // 256, 8, 32), np.uint8)
            for k in range(4):
                code[:, :, 2 * k] = (low[:, :, k] & 15) | ((high >> (2 * k)) & 1) << 4
                code[:, :, 2 * k + 1] = (low[:, :, k] >> 4) | ((high >> (2 * k + 1)) & 1) << 4
            self.code[a : a + n] = torch.from_numpy(code.reshape(n, WIDTH))

    def rows(self, a: int, b: int) -> Tensor:
        """Words a to b as the card has them: the weight rounded to FP16."""
        scale, least = (t[a:b].float().repeat_interleave(32, 1) for t in (self.scale, self.least))
        return (self.code[a:b].float() * scale + least).half().float()

    def blocks(self):
        return (self.rows(a, min(a + BLOCK, VOCAB)) for a in range(0, VOCAB, BLOCK))


def pack(table: Tensor) -> Tensor:
    """[words, 768] of -8..7 -> [words, 24, 4] int32: input k of 32 in word k // 8, bits 4 (k % 8 // 2) + 16 (k % 2), as the head's own planes."""
    k = torch.arange(8)
    line = ((table.long() + 8).view(len(table), -1, 4, 8) << (4 * (k // 2) + 16 * (k % 2))).sum(3)
    return torch.where(line >= 1 << 31, line - (1 << 32), line).int()


@torch.inference_mode()
def make(head: Head, states: Tensor) -> dict[str, Tensor]:
    """states [rows, 5120] -> what Guess6 (vllm/models/deepseek_v41/guess6.py) reads."""
    column = sum(w.sum(0) for w in head.blocks()) / VOCAB
    square = torch.zeros(WIDTH, WIDTH, dtype=torch.float64)
    for w in head.blocks():
        w = w - column
        square += (w.T @ w).double()
    value, vector = torch.linalg.eigh(square / VOCAB)
    value = value.clamp(min=value[-1] * 1e-9)
    root, inverse = vector * value.sqrt(), vector / value.sqrt()
    states = states.float()
    spread = (states.T.double() @ states.double()) / len(states)
    spread = (1 - EVEN) * spread + EVEN * spread.diagonal().mean() * torch.eye(WIDTH, dtype=torch.float64)
    leading = torch.linalg.eigh(root.T @ spread @ root)[1].flip(1)[:, :DIRECTIONS]
    torch.manual_seed(1)
    turn = torch.linalg.qr(torch.randn(DIRECTIONS, DIRECTIONS, dtype=torch.float64))[0]
    down, up = (root @ leading @ turn).float(), (inverse @ leading @ turn).float()
    size = (states @ down).square().mean().sqrt()
    down, up = down * SIZE / size, up * size / SIZE
    unit = down.abs().amax(0) / 127
    table = torch.cat([(w - column) @ up for w in head.blocks()])
    scale = table.abs().amax(1, True) / 7.5
    fixed = torch.sin(torch.arange(WIDTH, dtype=torch.float64) * 1.7 + 0.3).float()  # guess6.py has the same line
    return {
        "down": (down / unit).round().to(torch.int8), "unit": unit, "column": column, "size": scale[:, 0].clone(),
        "codes": pack((table / scale - 0.5).round().clamp(-8, 7)), "mark": torch.cat([w @ fixed for w in head.blocks()]),
    }  # fmt: skip


@torch.inference_mode()
def rough(held: dict[str, Tensor], x: Tensor) -> Tensor:
    """[rows, words] the coarse scores, from the packed form."""
    k = torch.arange(8)
    y = (x.float() @ (held["down"].float() * held["unit"])).half().float()
    codes = ((held["codes"].long()[..., None] >> (4 * (k // 2) + 16 * (k % 2))) & 15).view(VOCAB, DIRECTIONS).float() - 8
    return (held["size"][:, None] * (codes @ y.T + 0.5 * y.sum(1)) + (x.float() @ held["column"])).T


def main(gguf: str, states: str, out: str) -> None:
    from gguf import GGMLQuantizationType, GGUFReader

    (tensor,) = [t for t in GGUFReader(gguf).tensors if t.name == "output.weight"]
    if tensor.tensor_type != GGMLQuantizationType.Q5_K or tensor.data.nbytes != VOCAB * WIDTH // 256 * 176:
        raise SystemExit(f"{gguf}: output.weight is {tensor.tensor_type.name}, {tensor.data.nbytes} bytes; wanted Q5_K of {VOCAB} x {WIDTH}")
    head = Head(np.asarray(tensor.data))
    x = torch.cat([s["x"].flatten(0, 1) for s in torch.load(states, weights_only=True)])
    held = make(head, x)
    some = x[:64].float()
    exact = torch.cat([some @ w.T for w in head.blocks()], 1)
    print(f"{len(x)} rows; coarse against exact scores: spread of the difference {float((rough(held, some) - exact).std()):.3f} of {float(exact.std()):.3f}")
    torch.save(held, out)
    digest = hashlib.sha256(Path(out).read_bytes()).hexdigest()
    Path(out).with_suffix(".sha256").write_text(f"{digest}  {Path(out).name}\n")
    print(f"{out}: sha256 {digest}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
