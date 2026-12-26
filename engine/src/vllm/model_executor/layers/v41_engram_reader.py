# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ENGRAM_QUICK: the node's Engram reader without the wake-up of 64 threads.

Same shared-memory protocol, same rows, same checks as ``SharedEngramReader`` (``csrc/gguf_shared_engram.h``). A decode round asks
for 144 rows a table. The first reader wakes its whole pool for them and answers when the last thread has signed off, which on a
busy host takes milliseconds in about one round of four. This one (``kernels/v41lk23/engram_reader.h``) reads them itself and leaves
to the pool only long requests and rows that are not in memory.

VLLM_V41_ENGRAM_MAPPED=1: the reader also maps the tables' file. A row is then a copy instead of a call into the kernel: 144 rows of the
110 GB took 19 us and 260 us. The pages are entered behind the server's back, in some 12 s; until then rows are read by calls.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from vllm.logger import init_logger

logger = init_logger(__name__)
_LIBRARY: Final = Path(__file__).with_name("v41lk23_engram.so")
# The same source, built to look for work every 200 us and not every 5: for prompt chunks, which ask long before they read.
PATIENT: Final = Path(__file__).with_name("v41bt23_engram.so")
HELPERS: Final = 64
MAPPED: Final = "VLLM_V41_ENGRAM_MAPPED"
NOT_YET, WHOLE, REFUSED = 1, 2, 3  # kernels/v41lk23/engram_reader.h, Mapping


@dataclass(frozen=True)
class EngramTable:
    fd: int
    offset: int
    rows: int


class QuickEngramReader:
    """Takes the place of ``native.SharedEngramReader``: ``stop`` and ``error`` are the same."""

    def __init__(
        self, data: int, size: int, control: int, maximum: int, row_bytes: int, tables: list[EngramTable], timeout_ns: int,
        library: Path = _LIBRARY,
    ) -> None:
        self._reader: int | None = None
        expected = library.with_suffix(".sha256").read_text().split()[0]
        if hashlib.sha256(library.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"VLLM_V41_ENGRAM_QUICK library digest mismatch at {library}")
        lib, p, n, s = ct.CDLL(str(library)), ct.c_void_p, ct.c_uint64, ct.c_char_p
        lib.v41lk23_engram_open.argtypes = [n, n, n, n, n, p, p, p, n, n, s, n]
        lib.v41lk23_engram_open.restype = p
        for name, args in (("stop", [p]), ("close", [p]), ("error", [p, s, n]), ("counts", [p, p])):
            call = getattr(lib, f"v41lk23_engram_{name}")
            call.argtypes, call.restype = args, None
        self._lib = lib
        first, second = tables
        text = ct.create_string_buffer(256)
        self._reader = lib.v41lk23_engram_open(
            data, size, control, maximum, row_bytes, (ct.c_int * 2)(first.fd, second.fd), (n * 2)(first.offset, second.offset),
            (n * 2)(first.rows, second.rows), timeout_ns, HELPERS, text, len(text),
        )
        if self._reader is None:
            raise RuntimeError(f"VLLM_V41_ENGRAM_QUICK: {text.value.decode()}")
        logger.info("VLLM_V41_ENGRAM_QUICK=1 active (%d helpers for long or uncached requests, %s)", HELPERS, library.stem)

    def error(self) -> str:
        text = ct.create_string_buffer(256)
        self._lib.v41lk23_engram_error(self._reader, text, len(text))
        return text.value.decode()

    def counts(self) -> tuple[int, int, int]:
        """Requests read at once, requests given to the pool, rows of the former that were not in memory."""
        out = (ct.c_uint64 * 3)()
        self._lib.v41lk23_engram_counts(self._reader, out)
        return out[0], out[1], out[2]

    def map_tables(self) -> None:
        """VLLM_V41_ENGRAM_MAPPED: begin to map the tables. Needs a library that can."""
        begin, state = self._lib.v41lk23_engram_map, self._lib.v41lk23_engram_mapping
        begin.argtypes, begin.restype = [ct.c_void_p, ct.c_char_p, ct.c_uint64], ct.c_int
        state.argtypes, state.restype = [ct.c_void_p], ct.c_int
        text = ct.create_string_buffer(256)
        if begin(self._reader, text, len(text)):
            raise RuntimeError(f"{MAPPED}: {text.value.decode()}")

    def mapping(self) -> int:
        return self._lib.v41lk23_engram_mapping(self._reader)

    def go_on(self) -> None:
        """VLLM_V41_FOUR_ALIKE: cards that ask for different rows all get card 0's, and ``differed`` says so. Needs a library that has it."""
        for name, args, back in (("go_on", [ct.c_void_p], None), ("differed", [ct.c_void_p, ct.c_void_p, ct.c_uint64], ct.c_uint64)):
            call = getattr(self._lib, f"v41lk23_engram_{name}")
            call.argtypes, call.restype = args, back
        self._lib.v41lk23_engram_go_on(self._reader)

    def differed(self, words: int) -> tuple[int, bytes]:
        """How many requests differed, and the shared words as they were at the first of them."""
        out = (ct.c_uint64 * words)()
        return self._lib.v41lk23_engram_differed(self._reader, out, words), bytes(out)

    def stop(self) -> None:
        self._lib.v41lk23_engram_stop(self._reader)
        logger.info("VLLM_V41_ENGRAM_QUICK: %d short requests, %d long, %d rows not in memory", *self.counts())

    def __del__(self) -> None:
        if self._reader is not None:
            self._lib.v41lk23_engram_close(self._reader)
            self._reader = None


# -- what is said when a reader has refused -----------------------------------------
# The shared words of a table (kernels/v41lk23/engram_reader.h): a head of 8 (0 the last request served, 1 the reader has failed), then for
# each of the four cards 8 (0 its request, 1 the last one it has used, 2 how many rows it asks for) and the rows' ids.
HEAD: Final = 8
CARDS: Final = 4
TABLES: Final = 2
IDS_A_TOKEN: Final = 24
LOOK_S: Final = 0.25


class Reader(Protocol):
    def error(self) -> str: ...


class PatientReader(Reader, Protocol):
    def differed(self, words: int) -> tuple[int, bytes]: ...


class MappingReader(Reader, Protocol):
    def map_tables(self) -> None: ...
    def mapping(self) -> int: ...


def _words(memory: memoryview, first: int, count: int) -> tuple[int, ...]:
    return struct.unpack_from(f"={count}q", memory, first * 8)


def _against(ids: tuple[int, ...], first_card: tuple[int, ...]) -> str:
    """How a card's rows differ from card 0's, in tokens. The ids themselves are private and are never said."""
    if ids == first_card:
        return "as card 0"
    def tokens(row: tuple[int, ...]) -> list[tuple[int, ...]]:
        return [row[i : i + IDS_A_TOKEN] for i in range(0, len(row), IDS_A_TOKEN)]
    mine, other = tokens(ids), tokens(first_card)
    wrong = [i for i, (a, b) in enumerate(zip(mine, other)) if a != b]
    text = f"NOT as card 0: {len(wrong)} of {min(len(mine), len(other))} tokens differ" + (f", first token {wrong[0]}" if wrong else "")
    for by in range(1, min(len(mine), len(other), 8)):
        if mine[by:] == other[: len(mine) - by]:
            return f"{text}; it starts {by} tokens before card 0"
        if other[by:] == mine[: len(other) - by]:
            return f"{text}; it starts {by} tokens behind card 0"
    return text


def what_was_asked(memory: memoryview, maximum: int) -> list[str]:
    """A line a table and card: which request, how many rows, a digest of their ids, and how they differ from card 0's."""
    lines, card_words = [], 8 + maximum
    for table in range(TABLES):
        head = table * (HEAD + CARDS * card_words)
        served, failed = _words(memory, head, 2)
        lines.append(f"table {table}: request {served} served last, failure word {failed}")
        zero: tuple[int, ...] = ()
        for card in range(CARDS):
            at = head + HEAD + card * card_words
            request, used, count = _words(memory, at, 3)
            ids = _words(memory, at + 8, min(max(count, 0), maximum))
            if card == 0:
                zero = ids
            digest = hashlib.sha256(struct.pack(f"={len(ids)}q", *ids)).hexdigest()[:16]
            lines.append(
                f"table {table} card {card}: request {request}, used {used}, {count} rows ({count / IDS_A_TOKEN:g} tokens), digest {digest}, "
                f"{_against(ids, zero)}"
            )
    return lines


class ReaderWatch:
    """Says once why a reader refused and what the four cards had asked for. The cards trap on the reader's failure word and take their
    process along, so this is a thread of the process that has the reader: it looks at that word four times a second. ``close`` before
    the reader is stopped (stopping sets the word too) and before the memory goes."""

    def __init__(self, name: str, reader: Reader, memory: memoryview, maximum: int) -> None:
        self._name, self._reader, self._memory, self._maximum = name, reader, memory, maximum
        self._end = threading.Event()
        self._said = False
        self._told: Callable[[str, list[str]], None] | None = None
        self._patient: PatientReader | None = None
        self._maps: MappingReader | None = None
        self._since = 0.0
        self._thread = threading.Thread(target=self._run, name=f"engram-watch-{name}", daemon=True)
        self._thread.start()

    def _look(self) -> bool:
        if not self._said and _words(self._memory, 1, 1)[0]:
            self._said = True
            logger.error("Engram reader of the %s refused: %s", self._name, self._reader.error() or "no reason given")
            for line in what_was_asked(self._memory, self._maximum):
                logger.error("Engram reader of the %s: %s", self._name, line)
        return self._said

    def tell(self, told: Callable[[str, list[str]], None], reader: PatientReader) -> None:
        """VLLM_V41_FOUR_ALIKE: the reader goes on when the cards differ; ``told`` hears of the first time, within one look."""
        self._told, self._patient = told, reader

    def map_tables(self, reader: MappingReader) -> None:
        """VLLM_V41_ENGRAM_MAPPED: begin to map, and say once how it ended, within one look. By calls the rows are the same, so a refusal stops nothing."""
        self._since = time.monotonic()
        try:
            reader.map_tables()
        except (RuntimeError, AttributeError) as why:  # AttributeError: a library from before the switch
            logger.error("%s refused: %s. The rows of the %s' reader are read by calls, as without it", MAPPED, why, self._name)
        else:
            self._maps = reader

    def _hear_mapping(self) -> None:
        if self._maps is None or (state := self._maps.mapping()) == NOT_YET:
            return
        self._maps = None
        if state == WHOLE:
            logger.info("%s=1 active: the tables of the %s' reader are mapped, after %.1f s", MAPPED, self._name, time.monotonic() - self._since)
        else:
            logger.error("%s refused: the tables of the %s' reader are not in memory. Their rows are read by calls, as without it", MAPPED, self._name)

    def _listen(self) -> None:
        if self._told is None or self._patient is None:
            return
        words = TABLES * (HEAD + CARDS * (8 + self._maximum))
        if self._patient.differed(0)[0]:
            told, self._told = self._told, None
            told(self._name, what_was_asked(memoryview(self._patient.differed(words)[1]), self._maximum))

    def _run(self) -> None:
        while not self._end.wait(LOOK_S):
            self._hear_mapping()
            self._listen()
            if self._look():
                return

    def close(self) -> None:
        self._end.set()
        self._thread.join()
        self._listen()
        self._look()
