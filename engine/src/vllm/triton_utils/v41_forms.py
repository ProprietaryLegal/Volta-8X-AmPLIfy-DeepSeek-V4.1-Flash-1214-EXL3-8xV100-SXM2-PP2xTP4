# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_FORMS: no Triton program is compiled in the middle of a turn.

Triton makes a program again for every new form of its arguments: an address on a multiple of 16 bytes or not, a number that is
1, divisible by 16 or neither, a constant such as the next power of two of the row count. Which forms a turn asks for depends on
its rows and on the chat's length, so the warm-up does not meet them all; the first turn that needs a new one waits for the
compiler, 0.1 to 0.4 s a program on both boards (measured: turns of 128, 494 and about 900 rows stood still for 1,100, 171
and 369 ms).

Each worker writes every form it is asked for into a book beside Triton's own cache (``<cache>/v41_forms/pp0.jsonl``, one line a
form). When the warm-up is over it prepares every form of its stage's book, and every combination of what the book has seen in
each argument, and puts them on the card. The programs are the ones Triton would make later. A program that comes to the card at
its first launch, as Triton does it, makes the host stand until the card has done everything launched before it (measured: 250 ms behind 250 ms of work, 0.1 ms when the program is there): the second board then launches its half of a turn only when
the first board is through with its own. That happened once a form after every start of the server.

A first book can be brought along: ``v41_forms_seed.jsonl`` beside this file, both stages in one. ``python -m
vllm.triton_utils.v41_forms <cache>...`` puts the books of these Triton caches into it, beside what it holds already.
A program still made inside a step is named in the log
with its time.
"""

import ast
import itertools
import json
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

SWITCH = "VLLM_V41_FORMS"
SEED = Path(__file__).with_name("v41_forms_seed.jsonl")
# More combinations of one program than this: only the ones a single argument away from a form that was seen.
MOST = 512
DTYPES = {
    "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64, "i1": torch.bool,
    "u1": torch.bool, "i8": torch.int8, "u8": torch.uint8, "i16": torch.int16, "i32": torch.int32, "i64": torch.int64,
    "u16": torch.uint16, "u32": torch.uint32, "u64": torch.uint64,
}  # fmt: skip
# Triton's own word for an argument: ("*fp16", "D"), ("i32", ""), ("constexpr", 4096)
Word = tuple[str, object]


@dataclass(frozen=True, slots=True)
class Form:
    module: str
    name: str
    words: tuple[Word, ...]
    options: str  # the launch's own keywords as Python writes them; their order is part of Triton's key

    @property
    def program(self) -> tuple[str, str]:
        return self.module, self.name

    @property
    def key(self) -> str:
        return str([tuple(w) for w in self.words]) + self.options

    def line(self, stage: int) -> str:
        return json.dumps({"stage": stage, "module": self.module, "name": self.name, "key": self.key}) + "\n"


def form_of(module: str, name: str, key: str) -> Form | None:
    """None: a constant of the program is not a plain value (a type, another program); such a form is not kept."""
    cut = key.rindex("{")
    try:
        # Python writes an infinite constant as inf, which is no literal of its own; 1e999 is the same number and is one.
        words = ast.literal_eval(re.sub(r"\binf\b", "1e999", key[:cut]))
    except (ValueError, SyntaxError):
        return None
    form = Form(module, name, tuple((kind, value) for kind, value in words), key[cut:])
    return form if form.key == key else None


@dataclass(frozen=True, slots=True)
class Address:
    """What Triton looks at in a tensor when it chooses a form."""

    dtype: torch.dtype
    at: int

    def data_ptr(self) -> int:
        return self.at


def stand_in(word: Word) -> object:
    """An argument that Triton gives this word."""
    kind, value = word
    if kind == "constexpr":
        return value
    if kind.startswith("*"):
        dtype = DTYPES[kind.removeprefix("*k") if kind.startswith("*k") else kind[1:]]
        return Address(dtype, dtype.itemsize if value == "" else 0)
    if kind in ("i32", "i64"):
        return (0 if kind == "i32" else 1 << 40) + (16 if value == "D" else 7)
    if kind in ("u1", "fp32"):
        return True if kind == "u1" else 1.5
    raise KeyError(kind)


def _filled(values: set[Word]) -> set[Word]:
    """Three powers of two or more were seen in a constant: it follows a size, and those between will come."""
    numbers = {v for kind, v in values if kind == "constexpr" and type(v) is int and v > 0 and v & (v - 1) == 0}
    if len(numbers) < 3:
        return values
    steps = range(min(numbers).bit_length() - 1, max(numbers).bit_length())
    return values | {("constexpr", 1 << k) for k in steps}


def closure(forms: Iterable[Form]) -> dict[str, Form]:
    """The forms, and every combination of the words seen in each argument of a program launched with the same keywords."""
    out: dict[str, Form] = {}
    groups: dict[tuple, list[Form]] = defaultdict(list)
    for form in forms:
        out[form.key + form.module + form.name] = form
        groups[form.module, form.name, form.options, len(form.words)].append(form)
    for (module, name, options, n), seen in groups.items():
        columns = [sorted(_filled({f.words[i] for f in seen}), key=repr) for i in range(n)]
        many = 1
        for column in columns:
            many *= len(column)
        if many <= MOST:
            combinations: Iterable[tuple[Word, ...]] = itertools.product(*columns)
        else:
            logger.info("%s: %s has %d combinations; only those next to a form seen are prepared", SWITCH, name, many)
            combinations = (
                (*f.words[:i], word, *f.words[i + 1 :]) for f in seen for i in range(n) for word in columns[i]
            )
        for words in combinations:
            form = Form(module, name, tuple(words), options)
            out.setdefault(form.key + module + name, form)
    return out


def read(paths: Iterable[Path]) -> Iterator[tuple[int, Form]]:
    for path in paths:
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            form = form_of(entry["module"], entry["name"], entry["key"])
            if form is None:
                raise ValueError(f"{path}: not a form: {line[:200]}")
            yield entry["stage"], form


class Book:
    """One worker's part: writes down what is asked for, prepares it all once."""

    def __init__(self, folder: Path, stage: int, rank: int, ranks: int):
        from triton import knobs

        self.folder, self.stage, self.rank, self.ranks = folder, stage, rank, ranks
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"pp{stage}.jsonl"
        self.serving = False
        self.began = 0.0
        self.known = {f.key + f.module + f.name for s, f in read(self._books()) if s == stage}
        self._before, self._after = knobs.runtime.jit_cache_hook, knobs.runtime.jit_post_compile_hook
        knobs.runtime.jit_cache_hook, knobs.runtime.jit_post_compile_hook = self._asked, self._made

    def _books(self) -> list[Path]:
        return ([SEED] if SEED.exists() else []) + sorted(self.folder.glob("*.jsonl"))

    def _asked(self, **call):
        """Triton, before it compiles or reads a program from its cache. A true answer would stop it."""
        self.began = time.perf_counter()
        fn = call["fn"]
        form = form_of(fn.module, fn.name, call["key"])
        if not call["is_manual_warmup"] and form is not None:
            mark = form.key + form.module + form.name
            if mark not in self.known:
                self.known.add(mark)
                with open(self.path, "a") as book:  # four workers write one book, each line in one piece
                    book.write(form.line(self.stage))
        return self._before(**call) if self._before is not None else None

    def _made(self, **call):
        if self.serving and not call["is_manual_warmup"]:
            logger.warning(
                "%s: %s was made inside a step, %.0f ms: %s",
                SWITCH, call["fn"].name, (time.perf_counter() - self.began) * 1e3, call["key"][:600],
            )  # fmt: skip
        return self._after(**call) if self._after is not None else None

    def prepare(self) -> dict[str, int]:
        """After the warm-up. The ranks of a stage begin at different places of the same list, so that together they compile
        it once and read the rest from the disk."""
        from triton.errors import TritonError
        from triton.runtime.jit import JITFunction

        start = time.perf_counter()
        wanted = list(closure(f for s, f in read(self._books()) if s == self.stage).values())
        first = len(wanted) * self.rank // self.ranks
        count = {"forms": len(wanted), "had": 0, "made": 0, "program not in this process": 0, "refused": 0}
        device = torch.cuda.current_device()
        for form in wanted[first:] + wanted[:first]:
            kernel = getattr(sys.modules.get(form.module), form.name, None)
            if not isinstance(kernel, JITFunction) or len(kernel.params) != len(form.words):
                count["program not in this process"] += 1
                continue
            have = kernel.device_caches[device][0]
            had = form.key in have
            try:
                made = have[form.key] if had else kernel.warmup(*(stand_in(w) for w in form.words), grid=(1,), **ast.literal_eval(form.options))
                made.run  # noqa: B018  Triton puts a program on the card when this is first read
            except (TritonError, RuntimeError) as e:
                # A combination nobody asked for may be one the program does not allow (its own asserts, the assembler).
                # Nothing is wrong yet: should a turn ask for it, Triton says so then, as it always did.
                count["refused"] += 1
                logger.info("%s: %s refuses a combination (%s): %s", SWITCH, form.name, type(e).__name__, form.key[:300])
                continue
            if form.key not in have:
                raise RuntimeError(f"{SWITCH}: {form.name}: asked for {form.key}, the stand-ins gave another form")
            made.asm = {}  # the program's texts, 0.3 MB each; it is on the card
            count["had" if had else "made"] += 1
        self.serving = True
        logger.info("%s: %s in %.1f s", SWITCH, ", ".join(f"{v} {k}" for k, v in count.items()), time.perf_counter() - start)
        return count


book: Book | None = None


def open_book(stage: int, rank: int, ranks: int) -> None:
    """When a worker starts, before its first program."""
    global book
    from triton import knobs

    if book is not None:
        raise RuntimeError(f"{SWITCH}: this worker has its book already")
    book = Book(Path(knobs.cache.dir) / "v41_forms", stage, rank, ranks)


def prepare() -> None:
    if book is None:
        raise RuntimeError(f"{SWITCH}: no book was opened")
    book.prepare()


def main(caches: list[str]) -> None:
    """A server that began with a seed writes only what the seed lacks into its book: the seed's own lines stay."""
    books = [SEED] if SEED.exists() else []
    for cache in caches:
        found = sorted((Path(cache) / "v41_forms").glob("*.jsonl"))
        if not found:
            raise FileNotFoundError(f"{cache}/v41_forms: no book there")
        books += found
    lines = sorted({form.line(stage) for stage, form in read(books)})
    if odd := [line for line in lines if "/" in line]:
        raise ValueError(f"a path in a form, not for a file that others get: {odd[0]}")
    SEED.write_text("".join(lines))
    print(f"{SEED}: {len(lines)} forms from {len(books)} books")


if __name__ == "__main__":
    main(sys.argv[1:])
