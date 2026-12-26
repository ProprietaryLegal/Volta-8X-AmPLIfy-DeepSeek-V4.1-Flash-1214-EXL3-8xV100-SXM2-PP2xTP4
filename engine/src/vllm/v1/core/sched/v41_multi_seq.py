# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MULTI_SEQ: serve up to eight DeepSeek-V4.1 requests at once.

The V4.1 package keeps per-request state on the device outside the vLLM block
pool: the window rings, the ratio-2 compressor states, the Engram hash
history, the pending commit buffers, the first stage's commit protocol and the
packed long-context KV store (host arena, hot ring, GPU index keys). All of it
is sized for one request, so the model refuses ``max_num_seqs != 1``.

With the knob on, every running request owns one *slot*: a private copy of
that state. A step still runs exactly one request (M <= 6 verify rows, the
fast single-request kernels and their numerics), so nothing in the model's
forward changes. With pipeline parallelism (PP=2) the engine's batch queue
already keeps two steps in flight; two running requests then alternate, one
in each stage, instead of one request leaving a stage idle on every other
step. Three or four requests time-slice the same two stages.

Pieces, all keyed off this module's decision:

- scheduler (``V41SchedulerMultiSeq``): at most one request per step, chosen
  least-recently-scheduled among the running requests that can run, with a
  turn for waiting requests; a slot per running request, released when its
  blocks are freed (finish, abort, preemption), sent to the workers as
  ``SchedulerOutput.v41_slots``; the previous-step record keeps every running
  request the runner holds, so a request's token history is not resent after
  another request's step; one session-prefix record per slot; the
  prefill-beside-decoders policy (``prefill_policy``): decode first, a full
  prefill step owes every decoding request ``VLLM_V41_MULTI_SEQ_DECODE_TURNS``
  steps (pro rata for shorter ones), after up to
  ``VLLM_V41_MULTI_SEQ_PREFILL_BURST`` prefill steps in a row, and
  ``VLLM_V41_MULTI_SEQ_PREFILL_CHUNK`` optionally caps a prefill step's tokens
  while a request is decoding.
- runner (``vllm/v1/worker/v41_multi_seq_runner.py``): binds the step's slot
  before the forward, parks an unscheduled request's token row instead of
  rebuilding it from Python lists, replays one CUDA graph set per slot, and
  hands each step's drafts back with its output.
- model (``vllm/models/deepseek_v41/slots.py``): the slot copies and the
  binding (dictionary swaps, only when the slot changes).

Every request type is served (the concurrency default): a
request with structured output (response_format json/json_schema, guided
json/regex/choice/grammar, required or named tool_choice) is admitted
EXCLUSIVE: only when no request is resident, and nothing is admitted while
it is resident or waiting (the running requests drain, so it cannot starve).
It then runs the one-request step path, exactly as single mode serves it; the
mode returns to grouping when it finishes. Every other request is GROUPED.

With the knob off, nothing here runs and the one-request path is unchanged.

``VLLM_V41_PREFIX_LOG=1`` (unset or 0: off) logs, from the scheduler process,
one INFO line per admitted request: its slot, prompt length, the block pool's
prefix hit, the hit taken, hit or cold and a reason from ``PrefixReason``,
with every slot's processed length and the length of its record that matches
the prompt (numbers only: no token ids, no text, no hashes). It reads the
decision; it changes none.

``VLLM_V41_SNAPSHOT_HIT=1`` (unset or 0: off, today's decisions exactly) adds
one hit. Today a hit must lie within ``VLLM_V41_RING_REACH`` rows of the
slot's last processed position, because the 256-row window rings hold only
the newest rows; a conversation whose last reply does not come back token for
token is read again from position 0. With the switch on every rank copies its
slot's rings to host memory right after the forward that ends a request's
prompt, and a later request that contains that whole prompt may start at the
prompt's end: the rings are copied back first. ``RingTrack`` holds, per slot,
the positions whose ring rows are exact (live rings and snapshot); the
scheduler decides every admission from it and each worker runs the same
arithmetic on the forwards it executes and raises if the two ever disagree.
"""

from __future__ import annotations

import enum
import os
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from copy import copy
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41 import read_half
from vllm.v1.core.sched import v41_read_slices as read_slices
from vllm.v1.token_i32 import common_len

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v41 import last_rows
    from vllm.v1.request import Request

KNOB = "VLLM_V41_MULTI_SEQ"
# Slots are lists sized by the slot count on both sides (V41SlotTable here, V41Slots and SlotOwners on the
# worker); nothing else is sized by this number (each slot costs a stage 183 to 272 MiB of state plus about 160 MiB of graphs per card).
MAX_SLOTS = 8
# Slot k's name in the admission log line's field names (slot_a_free ...): lower-case letters and underscores only.
SLOT_LETTERS = "abcdefgh"
if len(SLOT_LETTERS) != MAX_SLOTS:
    raise RuntimeError(f"VLLM_V41_MULTI_SEQ: {MAX_SLOTS} slots need {MAX_SLOTS} slot letters")
# Slot k > 0 replays CUDA graphs keyed by graph_variant SLOT_VARIANT_BASE - k.
# Negative variants get their own graph memory pool (cuda_graph.py); slot 0
# keeps the default variant, so its graphs are the ones captured today.
SLOT_VARIANT_BASE = -1000
V41_MODEL_TYPE = "deepseek_v41_text"
DECODE_TURNS_KNOB = "VLLM_V41_MULTI_SEQ_DECODE_TURNS"
ALIGN_READS_KNOB = "VLLM_V41_PP_ALIGN_READS"
ALIGN_BURSTS_KNOB = "VLLM_V41_PP_ALIGN_BURSTS"
ALIGN_MANY_KNOB = "VLLM_V41_ALIGN_MANY"
READ_FEWEST_KNOB = "VLLM_V41_READ_FEWEST"
DECODE_PHASE_KNOB = "VLLM_V41_PP_DECODE_PHASE"
PREFILL_BURST_KNOB = "VLLM_V41_MULTI_SEQ_PREFILL_BURST"
PREFILL_CHUNK_KNOB = "VLLM_V41_MULTI_SEQ_PREFILL_CHUNK"
SINGLE_PREFILL_BUDGET_KNOB = "VLLM_V41_MULTI_SEQ_SINGLE_PREFILL_BUDGET"

logger = init_logger(__name__)


def multi_seq_requested() -> bool:
    """Whether the knob is set to 1. Any value other than unset, 0 or 1 is an
    error, so a typo cannot leave the operator believing the path ran."""
    value = (envs.VLLM_V41_MULTI_SEQ or "0").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{KNOB} must be 0 or 1, got {value!r}")
    if value == "0" and align_reads_requested():
        raise ValueError(f"{ALIGN_READS_KNOB}=1 needs {KNOB}=1")
    if value == "0" and align_bursts_requested():
        raise ValueError(f"{ALIGN_BURSTS_KNOB}=1 needs {KNOB}=1")
    if align_many_requested() and not align_bursts_requested():
        raise ValueError(f"{ALIGN_MANY_KNOB}=1 needs {ALIGN_BURSTS_KNOB}=1")
    if value == "0" and envs.VLLM_V41_READ_FEWEST:
        raise ValueError(f"{READ_FEWEST_KNOB}=1 needs {KNOB}=1")
    if value == "0" and decode_phase_requested():
        raise ValueError(f"{DECODE_PHASE_KNOB}=1 needs {KNOB}=1")
    if value == "0" and prefix_log_requested():
        raise ValueError(
            f"{PREFIX_LOG_KNOB}=1 needs {KNOB}=1 (it reports the per-slot "
            f"session records); unset it or turn {KNOB} on"
        )
    snapshot = snapshot_hit_requested()  # a value other than 0 or 1 raises here
    if value == "0" and snapshot:
        raise ValueError(
            f"{SNAPSHOT_HIT_KNOB}=1 needs {KNOB}=1 (the snapshot belongs to a "
            f"slot); unset it or turn {KNOB} on"
        )
    if value == "0" and turn_chunks():  # a value that is no count raises here
        raise ValueError(
            f"{TURN_CHUNKS_KNOB} needs {KNOB}=1 (it is a rule of the slot "
            f"scheduler's step policy); unset it or turn {KNOB} on"
        )
    if value == "0" and prompt_end_hold_rounds():  # a value that is no count raises here
        raise ValueError(
            f"{PROMPT_END_HOLD_KNOB} needs {KNOB}=1 (it is a rule of the slot "
            f"scheduler's step policy); unset it or turn {KNOB} on"
        )
    store = store_requested()  # a value other than 0 or 1 raises here
    if value == "0" and store:
        raise ValueError(
            f"{STORE_KNOB}=1 needs {KNOB}=1 (the store saves a slot's state); "
            f"unset it or turn {KNOB} on"
        )
    return value == "1"


# --- VLLM_V41_PREFIX_LOG: the cached-prefix decision of every admission ------
PREFIX_LOG_KNOB = "VLLM_V41_PREFIX_LOG"
# Session records overwritten by another sequence, or dropped on release, kept
# only to name the reason of a later cold read. Never read by a decision.
PREFIX_LOG_HISTORY = 4


def prefix_log_requested() -> bool:
    """Unset or 0: off; 1: on; anything else is an error."""
    value = os.environ.get(PREFIX_LOG_KNOB, "").strip()
    if value in ("", "0"):
        return False
    if value != "1":
        raise ValueError(f"{PREFIX_LOG_KNOB} must be 0 (off) or 1, got {value!r}")
    return True


# --- VLLM_V41_SNAPSHOT_HIT: a hit at the end of a conversation's last prompt --
SNAPSHOT_HIT_KNOB = "VLLM_V41_SNAPSHOT_HIT"
# attention_ops.WINDOW_RING: each ring layer keeps the row of position q in
# ring row q % 256, so a forward that ends at e leaves the rows of [e - 256, e).
RING_ROWS = 256
# attention_ops._attention_addresses: the row at position q attends q - 127 .. q.
# A forward that starts at s takes the rows of [s - 127, s) from the ring.
RING_WINDOW = 127
# prefill_skip.py (the cone): a prefill forward that ends at least
# VLLM_V41_PREFILL_SKIP_ROWS rows before the prompt's end may skip layers 21-39
# and zero their rings; the ring of layer L then holds exact rows again from
# 127 * (L - 21) rows after the skipped forward's end: 2286 for layer 39.
SKIP_CONE = RING_WINDOW * 18


def rounds_ahead() -> int:
    """VLLM_V41_ROUND_AHEAD: the rows the first stage may have run behind a round
    (v41_round_ahead.py). The same in every process."""
    return 6 if envs.VLLM_V41_ROUND_AHEAD else 0


def snapshot_hit_requested() -> bool:
    """Unset or 0: off; 1: on; anything else is an error."""
    value = os.environ.get(SNAPSHOT_HIT_KNOB, "").strip()
    if value in ("", "0"):
        return False
    if value != "1":
        raise ValueError(f"{SNAPSHOT_HIT_KNOB} must be 0 (off) or 1, got {value!r}")
    return True


# --- VLLM_V41_MULTI_SEQ_PROMPT_END_HOLD: a turn that has read its prompt decodes before a read goes on ---
PROMPT_END_HOLD_KNOB = "VLLM_V41_MULTI_SEQ_PROMPT_END_HOLD"


def align_reads_requested() -> bool:
    value = os.environ.get(ALIGN_READS_KNOB, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{ALIGN_READS_KNOB} must be 0 or 1, got {value!r}")
    return value == "1"


def align_bursts_requested() -> bool:
    return envs.VLLM_V41_PP_ALIGN_BURSTS


def align_many_requested() -> bool:
    return envs.VLLM_V41_ALIGN_MANY


def decode_phase_requested() -> bool:
    value = os.environ.get(DECODE_PHASE_KNOB, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{DECODE_PHASE_KNOB} must be 0 or 1, got {value!r}")
    return value == "1"


def prompt_end_hold_rounds() -> int:
    """How many decode steps the step that ends a request's prompt opens for
    it. Unset or 0: off (the step policy as before); a whole number from 1 to
    4096: on; anything else is an error."""
    value = os.environ.get(PROMPT_END_HOLD_KNOB, "").strip()
    if value == "":
        return 0
    if not value.isdecimal() or not 0 <= int(value) <= 4096:
        raise ValueError(
            f"{PROMPT_END_HOLD_KNOB} must be 0 (off) or a number of decode steps "
            f"from 1 to 4096, got {value!r}"
        )
    return int(value)


# --- VLLM_V41_PP_TURN_CHUNKS: the rows read at full depth are cut so that the stages overlap ---
TURN_CHUNKS_KNOB = "VLLM_V41_PP_TURN_CHUNKS"
TURN_CHUNKS_MAX = 8
# prefill_fused_attn.py: the fused prompt attention runs whole passes of 64 rows. No chunk is cut under that: at 8
# rows or fewer the decode kernels run, at 6 or fewer a graph replays, and a skipped prompt step must be eager.
TURN_CHUNK_GRAIN = 64
# A request with fewer rows to read than this keeps the cut as before (one
# budget chunk): a stage's step costs 55 to 72 ms whatever its rows (MEASURED
# on twelve V100s in three stages: 216 / 233 / 197 ms for an
# 880-row step on the three stages against about 750 / 820 / 720 ms for 4,092
# rows at the same context), so three steps of 300 rows take as long as one of
# 880: turns under 2,048 new rows are not cut.
TURN_CHUNK_MIN_TURN = 2048
# VLLM_V41_PP_SHORT_TURN=n (0: off): a request that begins with SHORT_TURN_MIN to
# 2,047 rows is cut into n chunks as well. The step costs above are
# of an earlier build. MEASURED since (130,000 tokens of context, profiler on): a 900-row
# step keeps the cards of the three stages busy for 159 / 156 / 144 ms, a 32-row
# step for 28 / 25 / 26 ms, so two steps of half the rows overlap to advantage.
# Under SHORT_TURN_MIN the host's launches (about 1,050 a step) set the time.
SHORT_TURN_KNOB = "VLLM_V41_PP_SHORT_TURN"
SHORT_TURN_MIN = 512


def turn_chunks() -> int:
    """The number of chunks a request's tail is cut into. Unset or 0: off
    (budget chunks from where the request starts, as before); a whole number
    from 1 to 8: on; anything else is an error."""
    value = os.environ.get(TURN_CHUNKS_KNOB, "").strip()
    if value == "":
        return 0
    if not value.isdecimal() or not 0 <= int(value) <= TURN_CHUNKS_MAX:
        raise ValueError(
            f"{TURN_CHUNKS_KNOB} must be 0 (off) or a number of chunks from 1 to "
            f"{TURN_CHUNKS_MAX}, got {value!r}"
        )
    return int(value)


def short_turn_chunks() -> int:
    """The number of chunks of a turn under TURN_CHUNK_MIN_TURN rows, 0: one."""
    value = os.environ.get(SHORT_TURN_KNOB, "").strip()
    if value in ("", "0"):
        return 0
    if not value.isdecimal() or not 2 <= int(value) <= TURN_CHUNKS_MAX:
        raise ValueError(
            f"{SHORT_TURN_KNOB} must be 0 (off) or a number of chunks from 2 to "
            f"{TURN_CHUNKS_MAX}, got {value!r}"
        )
    if not turn_chunks():
        raise ValueError(f"{SHORT_TURN_KNOB} needs {TURN_CHUNKS_KNOB} (it is its rule)")
    return int(value)


def turn_chunk_count(first_left: int, n: int, short: int) -> int:
    """How many chunks the tail of a request that began with ``first_left``
    rows is cut into; 0: it is not cut."""
    if first_left >= TURN_CHUNK_MIN_TURN:
        return n
    return short if first_left >= SHORT_TURN_MIN else 0


def turn_chunk_rows(
    left: int, first_left: int, budget: int, skip_rows: int, n: int, short: int = 0
) -> int:
    """The rows of the next prompt chunk of a request (pure).

    ``left``: rows to the end of its prompt now; ``first_left``: when it
    began (a session hit's re-read rows included); ``budget``: the step's row
    budget; ``skip_rows``: VLLM_V41_PREFILL_SKIP_ROWS (a chunk that ends that
    many rows or more before the prompt's end is skipped after the last KV
    source); ``n``: the switch.

    A request that began with fewer than 2,048 rows (TURN_CHUNK_MIN_TURN)
    keeps the cut as before: min(left, budget). With ``short``
    (VLLM_V41_PP_SHORT_TURN) one of SHORT_TURN_MIN rows or more is all tail,
    cut into ``short`` chunks.

    The TAIL is the last min(first_left, skip_rows) rows, the rows no chunk
    can skip: n chunks of one size, ceil(tail / n) up to a multiple of 64,
    with boundaries at multiples of that size from the prompt's end (so the
    odd rows are the first tail chunk's). The HEAD, the rows before the tail,
    goes in budget chunks, the last one ending where the tail begins, so every
    head chunk is skipped. Fewer than 64 rows never stand alone while more
    follow: they join the chunk after them.

    How long another request waits behind a tail (the scheduler's rules in
    V41SchedulerMultiSeq.begin_step: a tail's first chunk waits for the burst
    and a decoder's debt like any prompt step; then the tail runs back to
    back): at most one head chunk (the burst's first step) and the n tail
    chunks of each request that is in its tail at once: 1 + n steps and
    4,092 + 3,072 rows for one reading request, whatever the turn's size
    (10,000 rows or 250,000: the head before that last chunk obeys the burst
    and the debt). Today's bound is the burst's two budget chunks, 8,184
    rows. In seconds at 200 W (MEASURED: a 4,092-row step 0.79 to
    0.89 s on a stage, 1.10 s of wall; a step 55 to 72 ms fixed plus 0.16 to
    0.18 ms a row), ESTIMATE: about 1.1 s for the head chunk and about 1.2 s
    for three 1,024-row chunks through three stages (n + 2 chunk times of
    about 0.24 s), 2.3 s against today's 2.2 s. With k requests in their
    tails at once (k is at most the slots less one) the tails take turns:
    1 + k x n steps.
    """
    if not 1 <= n <= TURN_CHUNKS_MAX:
        raise ValueError(f"{TURN_CHUNKS_KNOB}: {n} chunks (1..{TURN_CHUNKS_MAX})")
    if not 0 < left <= first_left or budget < TURN_CHUNK_GRAIN or skip_rows <= 0:
        raise ValueError(
            f"{TURN_CHUNKS_KNOB}: {left} rows left of {first_left} at the request's "
            f"start, budget {budget}, skip rows {skip_rows}"
        )
    n = turn_chunk_count(first_left, n, short)
    if n == 0:
        return min(left, budget)
    tail = min(first_left, skip_rows)
    size = -(-(-(-tail // n)) // TURN_CHUNK_GRAIN) * TURN_CHUNK_GRAIN
    # never larger than the step's usable rows (then the tail is more than n
    # chunks; 4,092 usable rows hold any tail chunk of 3,072 / n)
    size = min(size, budget // TURN_CHUNK_GRAIN * TURN_CHUNK_GRAIN)
    head = left - tail
    if head >= TURN_CHUNK_GRAIN:
        return min(budget, head)
    tail_left = min(left, tail)
    rows = max(head, 0) + tail_left - (-(-tail_left // size) - 1) * size
    if rows < TURN_CHUNK_GRAIN and left > rows:
        rows += size
    return rows


# --- VLLM_V41_STORE: conversations kept in host RAM and on disk ------
STORE_KNOB = "VLLM_V41_STORE"
STORE_DIR_KNOB = "VLLM_V41_STORE_DIR"
# Four budgets replace the earlier two (VLLM_V41_STORE_RAM_BYTES and
# VLLM_V41_STORE_DISK_BYTES, refused naming these).
STORE_PINNED_RAM_KNOB = "VLLM_V41_STORE_PINNED_RAM_BYTES"
STORE_CONVERSATION_RAM_KNOB = "VLLM_V41_STORE_CONVERSATION_RAM_BYTES"
STORE_PINNED_DISK_KNOB = "VLLM_V41_STORE_PINNED_DISK_BYTES"
STORE_CONVERSATION_DISK_KNOB = "VLLM_V41_STORE_CONVERSATION_DISK_BYTES"
STORE_BUDGET_KNOBS = (
    STORE_PINNED_RAM_KNOB,
    STORE_CONVERSATION_RAM_KNOB,
    STORE_PINNED_DISK_KNOB,
    STORE_CONVERSATION_DISK_KNOB,
)
STORE_RETIRED_KNOBS = {
    "VLLM_V41_STORE_RAM_BYTES": f"{STORE_PINNED_RAM_KNOB} and {STORE_CONVERSATION_RAM_KNOB}",
    "VLLM_V41_STORE_DISK_BYTES": f"{STORE_PINNED_DISK_KNOB} and {STORE_CONVERSATION_DISK_KNOB}",
}
STORE_DUMP_KNOB = "VLLM_V41_STORE_DUMP"  # test only (store_dump.py)
STORE_MARKS_KNOB = "VLLM_V41_STORE_MARKS"  # places inside a cold read (MarkRule)
# The id prefix of the engine's startup warmup requests (vllm/v1/worker/gpu/
# warmup.py builds them on the workers, without the scheduler).
WARMUP_REQUEST_PREFIX = "_warmup_"


def store_requested() -> bool:
    """Unset or 0: off; 1: on; anything else is an error."""
    value = os.environ.get(STORE_KNOB, "").strip()
    if value in ("", "0"):
        return False
    if value != "1":
        raise ValueError(f"{STORE_KNOB} must be 0 (off) or 1, got {value!r}")
    return True


def store_marks_requested() -> bool:
    """Unset or 0: off; 1: on; anything else is an error."""
    value = os.environ.get(STORE_MARKS_KNOB, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{STORE_MARKS_KNOB} must be 0 (off) or 1, got {value!r}")
    return value == "1"


def _store_bytes(name: str) -> int:
    text = os.environ.get(name)
    if text is None:
        raise ValueError(f"{name} is required with {STORE_KNOB}=1 (no default)")
    if not text.strip().isdigit() or int(text) <= 0:
        raise ValueError(f"{name} must be an integer number of bytes > 0, got {text!r}")
    return int(text)


def store_dump_dir():
    """VLLM_V41_STORE_DUMP (test only): the dump directory, or None. It runs
    with the store on, or off with the snapshot hit on (to check rank identity
    before the store's restore is trusted)."""
    text = os.environ.get(STORE_DUMP_KNOB)
    if text is None:
        return None
    if not snapshot_hit_requested():
        raise ValueError(f"{STORE_DUMP_KNOB} needs {SNAPSHOT_HIT_KNOB}=1")
    from pathlib import Path

    directory = Path(text)
    if not directory.is_absolute():
        raise ValueError(f"{STORE_DUMP_KNOB} must be an absolute path, got {text!r}")
    if not directory.is_dir():
        raise ValueError(f"{STORE_DUMP_KNOB}={text!r} is not an existing directory")
    return directory


# Per-request store arguments, carried in vllm_xargs
# (SamplingParams.extra_args): a pin key, or skipping the store's lookup (a
# cold reference read on a store-on server).
STORE_PIN_ARG = "v41_store_pin"
STORE_READ_ARG = "v41_store_read"


class StoreRequest(NamedTuple):
    pin: str | None  # a parsed v41_store.PinKey
    read: bool  # False: the store's lookup is skipped for this request


def store_request(extra_args) -> StoreRequest:
    """Parse a request's store arguments once (the API's input processor
    refuses bad ones; the scheduler parses the validated ones again). Either
    argument with the store off is refused."""
    args = extra_args or {}
    if STORE_PIN_ARG not in args and STORE_READ_ARG not in args:
        return StoreRequest(None, True)
    if not store_requested():
        raise ValueError(
            f"{STORE_PIN_ARG} / {STORE_READ_ARG} need {STORE_KNOB}=1 on the server"
        )
    from vllm.v1.core.sched.v41_store import parse_pin_key

    pin = parse_pin_key(args[STORE_PIN_ARG]) if STORE_PIN_ARG in args else None
    read = args.get(STORE_READ_ARG, "use")
    if read not in ("use", "skip"):
        raise ValueError(f"{STORE_READ_ARG} must be 'use' or 'skip', got {read!r}")
    if pin is not None and read == "skip":
        raise ValueError(f"{STORE_PIN_ARG} with {STORE_READ_ARG}=skip")
    return StoreRequest(pin, read == "use")


def store_config():
    """The store's switches, parsed once; None with the store off (and then
    nothing of the store is imported). Every missing or bad value raises
    naming its switch: the store has no defaults and no fallback."""
    on = store_requested()
    if not on:
        store_dump_dir()  # validates the dump switch, which may run without the store
        for name in (STORE_DIR_KNOB, *STORE_BUDGET_KNOBS, *STORE_RETIRED_KNOBS):
            if name in os.environ:
                raise ValueError(f"{name} is set but {STORE_KNOB} is not 1")
        return None
    if not snapshot_hit_requested():
        raise ValueError(
            f"{STORE_KNOB}=1 needs {SNAPSHOT_HIT_KNOB}=1 (a store hit is a "
            "snapshot hit in another slot)"
        )
    if not multi_seq_requested():
        raise ValueError(f"{STORE_KNOB}=1 needs {KNOB}=1")
    from pathlib import Path

    from vllm.v1.core.sched.v41_store import Budgets, ByteCount, StoreRoot

    for name, instead in STORE_RETIRED_KNOBS.items():
        if name in os.environ:
            raise ValueError(f"{name} is retired: set {instead}")

    text = os.environ.get(STORE_DIR_KNOB)
    if text is None:
        raise ValueError(f"{STORE_DIR_KNOB} is required with {STORE_KNOB}=1 (no default)")
    directory = Path(text)
    if not directory.is_absolute():
        raise ValueError(f"{STORE_DIR_KNOB} must be an absolute path, got {text!r}")
    if not directory.is_dir():
        raise ValueError(f"{STORE_DIR_KNOB}={text!r} is not an existing directory")
    return StoreRoot(
        directory=directory,
        budgets=Budgets(
            pinned_ram=ByteCount(_store_bytes(STORE_PINNED_RAM_KNOB)),
            conversation_ram=ByteCount(_store_bytes(STORE_CONVERSATION_RAM_KNOB)),
            pinned_disk=ByteCount(_store_bytes(STORE_PINNED_DISK_KNOB)),
            conversation_disk=ByteCount(_store_bytes(STORE_CONVERSATION_DISK_KNOB)),
        ),
        dump=store_dump_dir(),
    )


class RingPath(enum.Enum):
    """How a request that starts at a position finds its window rows."""

    FRESH = "fresh"  # position 0: no row before it
    LIVE = "live"  # the slot's rings still hold the 127 rows before it
    RESTORE = "restore"  # the slot's host snapshot holds them: copy it back
    STALE = "stale"  # neither does: the request may not start there
    # VLLM_V41_STORE=1 only: another conversation's rings, saved at its prompt
    # end, are copied into the slot (RingTrack.start_store)
    STORE = "store"


class RingTrack:
    """One slot's window rings as positions: which rows are exact.

    ``[lo, end)``: the positions whose rows the live rings hold, written at
    that position by the slot's current sequence (rows at or past a request's
    accepted length are rejected drafts; the token comparison of the session
    record excludes them). ``[snap_lo, snap_end)``: the same for the host
    snapshot, taken right after the forward that ended at ``snap_end``, a
    request's prompt length; ``snap_end`` -1: none.

    The scheduler keeps one per slot and feeds it every admission and every
    scheduled forward; each worker keeps its own and feeds it the forwards it
    executes. Pure integers: no tokens, no tensors.

    ``skip_rows``: VLLM_V41_PREFILL_SKIP_ROWS. A forward that the skip rule
    may skip (it ends ``skip_rows`` or more before the prompt's end) leaves no
    exact row before ``its end + SKIP_CONE``, whether or not a worker skipped.

    ``last``: VLLM_V41_LAST_ROWS' rule (last_rows.py), which then says from
    where on the rings are good, also behind a chunk that no worker cut.

    ``ahead``: VLLM_V41_ROUND_AHEAD. Behind every round of a chat's own tokens
    the first stage may have run so many rows more, and nobody is told whether
    it did.
    """

    __slots__ = ("skip_rows", "last", "ahead", "lo", "end", "snap_lo", "snap_end")

    def __init__(self, skip_rows: int = 0, last: "last_rows.Rule | None" = None, ahead: int = 0) -> None:
        if skip_rows < 0 or 0 < skip_rows < SKIP_CONE + RING_ROWS:
            # the rows at a prompt's end must be exact again
            raise ValueError(
                f"{SNAPSHOT_HIT_KNOB}: skip rows {skip_rows} (0 or at least "
                f"{SKIP_CONE + RING_ROWS})"
            )
        self.skip_rows = skip_rows
        self.last = last
        self.ahead = ahead
        self.lo = 0
        self.end = 0
        self.snap_lo = 0
        self.snap_end = -1

    @staticmethod
    def _holds(lo: int, end: int, at: int) -> bool:
        # the rows of [at - 127, at) (from 0) are all in [lo, end)
        return 0 < at <= end and lo <= max(0, at - RING_WINDOW)

    def live_clean(self, at: int) -> bool:
        return self._holds(self.lo, self.end, at)

    def snap_clean(self, at: int) -> bool:
        return self.snap_end >= 0 and self._holds(self.snap_lo, self.snap_end, at)

    def path(self, at: int) -> RingPath:
        """The live rings first, then the snapshot: the same order everywhere."""
        if at == 0:
            return RingPath.FRESH
        if self.live_clean(at):
            return RingPath.LIVE
        if self.snap_clean(at):
            return RingPath.RESTORE
        return RingPath.STALE

    def start(self, at: int) -> RingPath:
        """A request starts in the slot at ``at`` (0: a new sequence)."""
        path = self.path(at)
        if path is RingPath.STALE:
            raise RuntimeError(
                f"{SNAPSHOT_HIT_KNOB}: a request starts at {at}, but the slot's "
                f"rings hold [{self.lo}, {self.end}) and its snapshot "
                f"[{self.snap_lo}, {self.snap_end})"
            )
        if path is RingPath.FRESH:
            self.lo = 0
            self.snap_end = -1
        elif path is RingPath.LIVE:
            # The request may leave the snapshot's prompt from ``at`` on, and
            # would then rewrite packed rows the snapshot's prompt owns.
            if at < self.snap_end:
                self.snap_end = -1
        else:
            self.lo = self.snap_lo
        self.end = at
        return path

    def start_store(self, at: int, ring_lo: int, prompt_end: int) -> RingPath:
        """VLLM_V41_STORE: a request starts at ``at`` from a store entry whose
        rings were saved at its prompt end (rows [ring_lo, prompt_end)). The
        slot's own snapshot belonged to another conversation, and its packed
        rows are about to be overwritten: it is dropped."""
        if at % 2 or not self._holds(ring_lo, prompt_end, at):
            raise RuntimeError(
                f"{STORE_KNOB}: a store start at {at}, but the entry's rings hold "
                f"[{ring_lo}, {prompt_end}) (the start must be even and the 127 "
                "rows before it in the rings)"
            )
        self.lo = ring_lo
        self.end = at
        self.snap_end = -1
        return RingPath.STORE

    def start_mark(self, at: int, ring_lo: int) -> RingPath:
        """VLLM_V41_STORE_MARKS: a request starts at a mark, where the cold
        read's forward, skipped after the last KV source, ended: the rings as
        that forward left them, no exact row before ``at + SKIP_CONE``."""
        if at <= 0 or at % 2 or ring_lo != at + SKIP_CONE:
            raise RuntimeError(f"{STORE_MARKS_KNOB}: a start at {at}, rings from {ring_lo}")
        self.lo = ring_lo
        self.end = at
        self.snap_end = -1
        return RingPath.STORE

    def forward(self, start: int, rows: int, prompt_len: int) -> bool:
        """A forward of ``rows`` rows from ``start``; True: it ended the
        request's prompt, and the rings as they now stand are the snapshot."""
        if rows <= 0 or not 0 <= start <= self.end:
            raise RuntimeError(
                f"{SNAPSHOT_HIT_KNOB}: a forward of {rows} rows from {start}, but "
                f"the slot's rings end at {self.end}"
            )
        self.end = start + rows
        self.lo = max(self.lo, self.end - RING_ROWS)
        if self.last is not None:
            self.lo = self.last.good_from(self.lo, start, rows, prompt_len)
        elif self.skip_rows > 0 and self.end <= prompt_len - self.skip_rows:
            self.lo = max(self.lo, self.end + SKIP_CONE)
        if self.ahead and start >= prompt_len:
            self.touched(self.end + self.ahead)
        if self.end != prompt_len:
            return False
        self.snap_lo, self.snap_end = self.lo, self.end
        return True

    def touched(self, upto: int) -> None:
        """VLLM_V41_SHADOW, VLLM_V41_ROUND_AHEAD: a round was run ahead up to position ``upto``. Whether or not it is used, its rows lie where the
        oldest ones lay."""
        self.lo = max(self.lo, upto - RING_ROWS)


@dataclass(frozen=True)
class MarkRule:
    """VLLM_V41_STORE_MARKS: where a cold read leaves a mark (pure).

    A read from position 0 goes in chunks of ``rows`` up to its last
    ``skip_rows`` rows (turn_chunk_rows), and each of these chunks is skipped
    after the last KV source. So the state at such an edge, and the chunks
    after it, are the same for every prompt that shares the tokens before it
    and ends ``skip_rows`` or more after it. Edges 1 to 4 (the opening of a new
    chat) and every 8th are kept."""

    rows: int
    skip_rows: int

    def __post_init__(self) -> None:
        if self.rows < TURN_CHUNK_GRAIN or self.rows % 2 or self.skip_rows <= 0:
            raise ValueError(
                f"{STORE_MARKS_KNOB}: chunks of {self.rows} rows, skip rows {self.skip_rows}"
            )

    def last(self, prompt_len: int) -> int:
        return prompt_len - self.skip_rows

    def keeps(self, end: int, prompt_len: int) -> bool:
        k, odd = divmod(end, self.rows)
        return not odd and (0 < k <= 4 or k % 8 == 0) and end <= self.last(prompt_len)


class SnapshotVerdict(enum.Enum):
    """What one free slot's snapshot gives a request (snapshot_verdict)."""

    HIT = "hit"
    NONE = "none"  # no snapshot, or the pool hit leaves this conversation first
    PARTIAL_PROMPT = "partial_prompt"  # the request does not contain the snapshot's whole prompt
    POOL_SHORT = "pool_short"  # the pool's hit ends more than ring_reach before the prompt's end
    RING_STALE = "ring_stale"  # the snapshot does not hold the 127 rows before the hit


def snapshot_verdict(
    common: int,
    pool_hit: int,
    grain: int,
    ring_reach: int,
    snap_lo: int,
    snap_end: int,
) -> tuple[SnapshotVerdict, int]:
    """The snapshot hit of one slot (pure). ``common``: how many of the
    request's first tokens equal the snapshot's prompt; ``snap_end``: that
    prompt's length (-1: no snapshot). The hit is the pool hit cut to the
    prompt's end and floored to the grain; 0 unless the verdict is HIT."""
    if snap_end < 0:
        return SnapshotVerdict.NONE, 0
    if common < snap_end:
        if common >= max(pool_hit, grain):
            return SnapshotVerdict.PARTIAL_PROMPT, 0
        return SnapshotVerdict.NONE, 0
    hit = min(pool_hit, snap_end) // grain * grain
    if hit <= 0 or hit < snap_end - ring_reach:
        return SnapshotVerdict.POOL_SHORT, 0
    if not RingTrack._holds(snap_lo, snap_end, hit):
        return SnapshotVerdict.RING_STALE, 0
    return SnapshotVerdict.HIT, hit


class PrefixReason(enum.Enum):
    """Why an admitted request starts where it does. Each value names the
    predicate of KVCacheManager.get_computed_blocks or V41SlotTable.session_hit
    that decided it; checked in this order (classify_prefix)."""

    HIT = "hit"  # a hit was taken (session_hit accepted a free slot's record)
    NO_LOOKUP = "no_lookup"  # admitted with computed tokens, no local lookup
    CACHE_READ_OFF = "cache_read_off"  # caching off or skip_reading_prefix_cache
    ODD_HIT = "odd_hit"  # session_hit: hit % 2
    SLOT_BUSY = "slot_busy"  # the record that continues the prompt is in a slot that is not free
    UNEXPLAINED = "unexplained"  # a free slot passes both predicates, yet no hit: must not occur
    PAST_PROCESSED = "past_processed"  # pool hit > the record's processed length
    EVICTED = "evicted"  # the record reaches processed - ring_reach, the pool hit does not
    MISMATCH_BEYOND_REWIND = "mismatch_beyond_rewind"  # prompt leaves the record (after a block or more) too early: the hit in reach of the rings would pass processed - ring_reach
    DISPLACED = "displaced"  # the continuing record was overwritten by another sequence's release
    RECORD_DROPPED = "record_dropped"  # the continuing record was dropped on release (session_record_ok)
    NO_RECORD = "no_record"  # no slot holds a record and none was overwritten or dropped
    NO_SESSION = "no_session"  # no record, current or recent, continues this prompt
    # VLLM_V41_SNAPSHOT_HIT=1 only (never produced with the switch off):
    SNAPSHOT = "snapshot"  # a hit was taken at the end of a free slot's snapshot prompt (snapshot_verdict HIT)
    PARTIAL_PROMPT = "partial_prompt"  # a free slot holds this conversation's last prompt, the request only a leading part of it
    RING_STALE = "ring_stale"  # the record or snapshot continues the prompt, its rings no longer hold the rows before the hit
    SNAPSHOT_POOL_SHORT = "snapshot_pool_short"  # the request contains a free slot's snapshot prompt, the pool cannot serve the hit at its end
    # VLLM_V41_STORE=1 only (never produced with the switch off):
    STORE = "store"  # a hit was taken from the store (the request contains an entry's whole prompt)
    STORE_REFUSED = "store_refused"  # an entry continued the prompt but failed the check; the request reads cold
    STORE_WRITING = "store_writing"  # an entry continued the prompt, a chunk of it that left RAM is still being written; the request reads cold, the entry stays


class PrefixNote(NamedTuple):
    """get_computed_blocks' result for one lookup, with the slot table as the
    session guard saw it (free flag and record of every slot, recent history)."""

    pool_hit: int | None  # None: the lookup was skipped (CACHE_READ_OFF)
    hit: int
    grain: int  # hit granularity (lcm of the KV cache groups' block sizes)
    slots: tuple[tuple[bool, tuple[list[int], int] | None], ...]
    history: tuple[tuple[str, tuple[list[int], int]], ...]
    # VLLM_V41_SNAPSHOT_HIT=1 only: every slot's ring state, the slot whose
    # snapshot the lookup took (-1: none) and whether the pool then served it.
    rings: tuple[RingNote, ...] = ()
    snapshot_slot: int = -1
    unserved: bool = False
    # VLLM_V41_STORE=1 only: the store's lookup result (v41_store.StoreLookup),
    # None when the store was not asked (today's decision was a hit).
    store_on: bool = False
    store: object | None = None


class RingNote(NamedTuple):
    """One slot's RingTrack and prompts as the session guard saw them."""

    live_lo: int
    live_end: int
    snap_lo: int
    snap_end: int
    snap_tokens: list[int] | None  # the snapshot's prompt
    record_prompt: int | None  # prompt length of the slot's record


class SnapView(NamedTuple):
    ring_lo: int  # the live rings hold rows from here
    snap_prompt: int | None  # the snapshot's prompt length
    snap_lo: int | None  # the snapshot holds rows from here
    snap_matched: int | None  # tokens of the snapshot's prompt equal to the request's first tokens


class SlotView(NamedTuple):
    free: bool
    processed: int | None
    matched: int | None  # tokens of the record equal to the prompt's first tokens


class PrefixDecision(NamedTuple):
    slot: int
    prompt: int
    resumed: bool
    pool_hit: int | None
    hit: int
    reason: PrefixReason
    ref: str | None  # "s<k>" (slot) or "h<i>" (history) the reason refers to
    processed: int | None
    matched: int | None
    rewind: int | None  # processed - hit (taken) or processed - pool hit (cold)
    slots: tuple[SlotView, ...]
    snaps: tuple[SnapView, ...] = ()  # VLLM_V41_SNAPSHOT_HIT=1 only
    # VLLM_V41_STORE=1 only: the prompt end of the entry the lookup found
    # (None: no entry) and whether that entry was refused.
    store_on: bool = False
    store_prompt: int | None = None
    store_refused: bool = False


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """Length of the longest common prefix (list compares, then a bisection
    that compares each element at most a few times)."""
    if isinstance(a, np.ndarray):
        return common_len(a, b)  # VLLM_V41_TOKEN_I32
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n  # a[:lo] == b[:lo]; a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def classify_prefix(
    tokens: Sequence[int],
    slot: int,
    resumed: bool,
    note: PrefixNote | None,
    ring_reach: int,
) -> PrefixDecision:
    """The reason of one admission from its lookup note (pure: data in, data out)."""
    n = len(tokens)
    if note is None:
        return PrefixDecision(
            slot, n, resumed, None, 0, PrefixReason.NO_LOOKUP, None, None, None, None, ()
        )
    views = []
    matched: list[int | None] = []
    for free, record in note.slots:
        if record is None:
            views.append(SlotView(free, None, None))
            matched.append(None)
            continue
        c = common_prefix(tokens, record[0])
        views.append(SlotView(free, record[1], c))
        matched.append(c)
    views_t = tuple(views)
    # VLLM_V41_SNAPSHOT_HIT=1: each slot's snapshot against this prompt.
    rings = note.rings
    snap_common: list[int | None] = [
        None if ring.snap_tokens is None else common_prefix(tokens, ring.snap_tokens)
        for ring in rings
    ]
    snaps_t = tuple(
        SnapView(
            ring.live_lo,
            ring.snap_end if ring.snap_end >= 0 else None,
            ring.snap_lo if ring.snap_end >= 0 else None,
            snap_common[k],
        )
        for k, ring in enumerate(rings)
    )

    store_prompt, store_refused, store_writing, store_at = None, False, False, 0
    if note.store is not None:
        # Imported only with the store on (the note carries a store result).
        from vllm.v1.core.sched.v41_store import StoreHit, StoreRefused, StoreWriting, TooShort

        if isinstance(note.store, (StoreHit, StoreRefused, StoreWriting, TooShort)):
            store_prompt = note.store.prompt_end
        store_refused = isinstance(note.store, StoreRefused)
        store_writing = isinstance(note.store, StoreWriting)
        if isinstance(note.store, StoreHit):
            store_at = note.store.at

    def done(reason, ref=None, processed=None, c=None, rewind=None):
        return PrefixDecision(
            slot, n, resumed, note.pool_hit, store_at or note.hit, reason, ref,
            processed, c, rewind, views_t, snaps_t, note.store_on, store_prompt,
            store_refused,
        )

    raw = note.pool_hit
    if store_at:
        return done(PrefixReason.STORE)
    if note.hit > 0:
        reason = PrefixReason.SNAPSHOT if note.snapshot_slot >= 0 else PrefixReason.HIT
        record = note.slots[slot][1]
        if record is None:
            return done(reason, f"s{slot}" if note.snapshot_slot >= 0 else None)
        return done(reason, f"s{slot}", record[1], matched[slot],
                    record[1] - note.hit)
    if store_refused:
        return done(PrefixReason.STORE_REFUSED)
    if store_writing:
        return done(PrefixReason.STORE_WRITING)
    if raw is None:
        return done(PrefixReason.CACHE_READ_OFF)
    if raw % 2:
        return done(PrefixReason.ODD_HIT)
    grain = note.grain

    def reach(c: int, processed: int) -> bool:
        # the record continues the prompt far enough for some hit in reach
        return (min(c, n - 1, processed) // grain * grain) >= processed - ring_reach

    def would_hit(c: int, processed: int) -> bool:
        # session_hit's predicates at the pool hit
        return processed - ring_reach <= raw <= processed and c >= raw

    found = [
        (k, free, record[1], matched[k])
        for k, (free, record) in enumerate(note.slots)
        if record is not None
    ]
    by_slot = {k: (p, c) for k, _, p, c in found}

    def snap_done(reason, k):
        p, c = by_slot.get(k, (None, None))
        return done(reason, f"s{k}", p, c, None if p is None else p - raw)

    if rings and note.unserved:
        # the lookup took a snapshot hit and the pool then did not serve it
        return snap_done(PrefixReason.SNAPSHOT_POOL_SHORT, note.snapshot_slot)

    def busy_snapshot(k: int, c: int, p: int) -> bool:
        # the busy slot's record finished its prompt, the request contains that
        # prompt and the pool hit reaches its end: a snapshot hit, were it free
        prompt = rings[k].record_prompt if rings else None
        return (
            prompt is not None
            and p >= prompt
            and snapshot_verdict(min(c, prompt), raw, grain, ring_reach, 0, prompt)[0]
            is SnapshotVerdict.HIT
        )

    for k, free, p, c in found:
        if not free and (
            (raw > 0 and would_hit(c, p)) or reach(c, p) or busy_snapshot(k, c, p)
        ):
            return done(PrefixReason.SLOT_BUSY, f"s{k}", p, c, p - raw)
    for k, free, p, c in found:
        if free and raw > 0 and would_hit(c, p):
            if rings and not RingTrack._holds(rings[k].live_lo, rings[k].live_end, raw):
                return done(PrefixReason.RING_STALE, f"s{k}", p, c, p - raw)
            return done(PrefixReason.UNEXPLAINED, f"s{k}", p, c, p - raw)
    for k, free, p, c in found:
        if free and reach(c, p) and raw > p:
            return done(PrefixReason.PAST_PROCESSED, f"s{k}", p, c, p - raw)
    for k, free, p, c in found:
        if free and reach(c, p) and raw < p - ring_reach:
            return done(PrefixReason.EVICTED, f"s{k}", p, c, p - raw)
    if rings:
        for k, ring in enumerate(rings):
            if not note.slots[k][0] or snap_common[k] is None:
                continue
            verdict, _ = snapshot_verdict(
                snap_common[k], raw, grain, ring_reach, ring.snap_lo, ring.snap_end
            )
            if verdict is SnapshotVerdict.HIT:
                return snap_done(PrefixReason.UNEXPLAINED, k)
            if verdict is SnapshotVerdict.PARTIAL_PROMPT:
                return snap_done(PrefixReason.PARTIAL_PROMPT, k)
            if verdict is SnapshotVerdict.POOL_SHORT:
                return snap_done(PrefixReason.SNAPSHOT_POOL_SHORT, k)
            if verdict is SnapshotVerdict.RING_STALE:
                return snap_done(PrefixReason.RING_STALE, k)
        for k, free, p, c in found:
            # a record that remembers its prompt, without a snapshot
            prompt = rings[k].record_prompt
            if (
                free
                and prompt is not None
                and c < prompt
                and c >= max(raw, grain)
                and not reach(c, p)
            ):
                return done(PrefixReason.PARTIAL_PROMPT, f"s{k}", p, c, p - raw)
    for k, free, p, c in found:
        if free and c >= max(raw, grain) and not reach(c, p):
            return done(PrefixReason.MISMATCH_BEYOND_REWIND, f"s{k}", p, c, p - raw)
    for i, (kind, (h_tokens, p)) in enumerate(note.history):
        c = common_prefix(tokens, h_tokens)
        if reach(c, p) or (raw > 0 and c >= raw):
            reason = (
                PrefixReason.RECORD_DROPPED if kind == "dropped" else PrefixReason.DISPLACED
            )
            return done(reason, f"h{i}", p, c, p - raw)
    if not found:
        return done(PrefixReason.NO_RECORD)
    return done(PrefixReason.NO_SESSION)


def format_prefix(req_id: str, d: PrefixDecision) -> str:
    """The log line: lower-case field names, integers (-1: none), the decision and reason words, the request id."""

    def num(x):
        return -1 if x is None else x

    ref_slot = int(d.ref[1:]) if d.ref and d.ref[0] == "s" else -1
    ref_history = int(d.ref[1:]) if d.ref and d.ref[0] == "h" else -1
    # slot 0, 1, 2 ... -> slot_a, slot_b, slot_c ...: field names stay lower-case letters and underscores
    slots = "".join(
        f" slot_{SLOT_LETTERS[k]}_free {int(v.free)} slot_{SLOT_LETTERS[k]}_processed {num(v.processed)}"
        f" slot_{SLOT_LETTERS[k]}_matched {num(v.matched)}"
        for k, v in enumerate(d.slots)
    )
    # VLLM_V41_SNAPSHOT_HIT=1: four more integers per slot, after every older field
    snaps = "".join(
        f" slot_{SLOT_LETTERS[k]}_ring_lo {v.ring_lo} slot_{SLOT_LETTERS[k]}_snap_prompt {num(v.snap_prompt)}"
        f" slot_{SLOT_LETTERS[k]}_snap_lo {num(v.snap_lo)} slot_{SLOT_LETTERS[k]}_snap_matched {num(v.snap_matched)}"
        for k, v in enumerate(d.snaps)
    )
    # VLLM_V41_STORE=1: two more integers, after every older field
    store = (
        f" store_prompt {num(d.store_prompt)} store_refused {int(d.store_refused)}"
        if d.store_on
        else ""
    )
    return (
        f"{PREFIX_LOG_KNOB} request {req_id} slot {d.slot} prompt {d.prompt} "
        f"resumed {int(d.resumed)} pool_hit {num(d.pool_hit)} hit {d.hit} "
        f"decision {'hit' if d.hit > 0 else 'cold'} reason {d.reason.value} "
        f"ref_slot {ref_slot} ref_history {ref_history} processed {num(d.processed)} "
        f"matched {num(d.matched)} rewind {num(d.rewind)}{slots}{snaps}{store}"
    )


def is_v41_model(vllm_config: VllmConfig) -> bool:
    model_config = vllm_config.model_config
    if model_config is None:
        return False
    text_config = getattr(model_config, "hf_text_config", None)
    return getattr(text_config, "model_type", None) == V41_MODEL_TYPE


def _unsupported(vllm_config: VllmConfig) -> list[str]:
    """Every configuration this path does not cover, in words."""
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config
    model_config = vllm_config.model_config
    speculative_config = vllm_config.speculative_config
    problems = []
    max_num_seqs = scheduler_config.max_num_seqs
    if not 1 <= max_num_seqs <= MAX_SLOTS:
        problems.append(f"max_num_seqs={max_num_seqs} (supported: 1..{MAX_SLOTS})")
    if scheduler_config.async_scheduling:
        problems.append(
            "async scheduling (its PP path rebuilds requests from the history "
            "and broadcasts drafts by batch row)"
        )
    if parallel_config.pipeline_parallel_size not in (1, 2, 3, 5):
        problems.append(
            f"pipeline_parallel_size={parallel_config.pipeline_parallel_size}"
        )
    if not vllm_config.use_v2_model_runner:
        problems.append("this concurrency port requires Model Runner V2")
    if speculative_config is None or speculative_config.method != "dspark":
        problems.append("MRV2 concurrency requires DSpark")
    elif speculative_config.num_speculative_tokens != 5:
        problems.append("MRV2 concurrency requires five DSpark drafts")
    if model_config is not None and model_config.runner_type != "generate":
        problems.append("MRV2 concurrency requires text generation")
    if vllm_config.compilation_config.cudagraph_mode.name not in ("FULL", "NONE"):
        problems.append("MRV2 concurrency supports FULL or eager graphs")
    if vllm_config.compilation_config.pass_config.enable_sp:
        problems.append("sequence parallelism")
    if parallel_config.distributed_executor_backend == "external_launcher":
        problems.append("the external_launcher backend")
    if vllm_config.kv_transfer_config is not None:
        problems.append("a KV connector")
    if vllm_config.ec_transfer_config is not None:
        problems.append("an encoder-cache connector")
    if vllm_config.lora_config is not None:
        problems.append("LoRA")
    if model_config is not None and getattr(model_config, "enable_prompt_embeds", 0):
        problems.append("prompt embeddings")
    if speculative_config is not None:
        if speculative_config.use_ngram_gpu():
            problems.append("ngram_gpu drafting (GPU token tensors per batch row)")
        if speculative_config.use_dflash_ddtree():
            problems.append("dflash_ddtree (tree payloads per batch row)")
    if int(envs.VLLM_V41_TRUNC_CUTOFF or 0):
        problems.append(
            "VLLM_V41_TRUNC_CUTOFF (decided on the previous step's batch, which "
            "can be another request)"
        )
    return problems


def _snapshot_unsupported(vllm_config: VllmConfig) -> list[str]:
    """Every configuration VLLM_V41_SNAPSHOT_HIT=1 does not cover, in words."""
    from vllm.models.deepseek_v41 import multi_rows

    problems = []
    if envs.VLLM_V41_SESSION_PREFIX != "1":
        problems.append("VLLM_V41_SESSION_PREFIX off (no session records)")
    if envs.VLLM_V41_WINDOW_RING != "1":
        problems.append("VLLM_V41_WINDOW_RING off (no window rings to copy)")
    if multi_rows.ENABLED:
        problems.append("VLLM_V41_MULTI_ROWS (several requests in one forward)")
    if envs.VLLM_V41_PACKED_KV != "1":
        problems.append("VLLM_V41_PACKED_KV off (compressed rows outside the slot's store)")
    model_config = vllm_config.model_config
    hot = int(envs.VLLM_V41_KV_HOT_POSITIONS)
    if model_config is not None and hot < model_config.max_model_len:
        problems.append(
            f"VLLM_V41_KV_HOT_POSITIONS={hot} below max_model_len="
            f"{model_config.max_model_len} (the hot ring wraps: rows past a far "
            "rewind would sit in slots the readers treat as current)"
        )
    if vllm_config.cache_config.partial_prefix_cache:
        problems.append("the partial prefix cache (hits off the block grain)")
    drafter = getattr(vllm_config, "v41_drafter", None)
    if drafter is not None and type(drafter).__name__ not in ("NotApplicable", "Local"):
        problems.append(
            f"the remote drafter backend {type(drafter).__name__} (it keeps "
            "256 context rows per slot and no snapshot of them)"
        )
    return problems


def multi_seq_decision(vllm_config: VllmConfig) -> tuple[bool, str]:
    """Return ``(enabled, reason)``; the same answer in every process.

    Knob off: ``(False, "")``. Knob on for a model other than V4.1: ``(False,
    reason)``, the knob is inert. Knob on for V4.1: ``(True, reason)``, or a
    ``ValueError`` naming every unsupported setting (fail closed: never fall
    back silently to a path the operator did not ask for).
    """
    if not multi_seq_requested():
        return False, ""
    if not is_v41_model(vllm_config):
        return False, "the model is not DeepSeek-V4.1"
    problems = _unsupported(vllm_config)
    if problems:
        raise ValueError(
            f"{KNOB}=1 does not support: "
            + "; ".join(problems)
            + f". Unset {KNOB} or change the configuration."
        )
    if snapshot_hit_requested():
        problems = _snapshot_unsupported(vllm_config)
        if problems:
            raise ValueError(
                f"{SNAPSHOT_HIT_KNOB}=1 does not support: "
                + "; ".join(problems)
                + f". Unset {SNAPSHOT_HIT_KNOB} or change the configuration."
            )
    pp_size = vllm_config.parallel_config.pipeline_parallel_size
    max_num_seqs = vllm_config.scheduler_config.max_num_seqs
    overlap = (
        "PP=1: requests time-slice one stage (no overlap)"
        if pp_size == 1
        else f"{pp_size} pipeline stages overlap {pp_size} requests"
    )
    return True, (
        f"{max_num_seqs} slot(s), one request per step (M<=6 single-request "
        f"kernels), {overlap}"
    )


class DraftingCapacity(NamedTuple):
    configured_requests: int
    forward_requests: int
    single_prefill_budget: bool
    decode_requests: int


def drafting_request_capacity(vllm_config: VllmConfig) -> DraftingCapacity:
    """Requests that can add draft slots to one target forward.

    Prefill always runs one request;
    MULTI_ROWS decode can run several. Its bounded decode geometry must also
    fit the unchanged allocation before the one-request prefill reserve is
    valid. Resident capacity and token allocation are unchanged.
    """
    value = envs.VLLM_V41_MULTI_SEQ_SINGLE_PREFILL_BUDGET.strip()
    if value not in ("0", "1"):
        raise ValueError(f"{SINGLE_PREFILL_BUDGET_KNOB} must be 0 or 1, got {value!r}")
    configured = vllm_config.scheduler_config.max_num_seqs
    if value == "0":
        return DraftingCapacity(configured, configured, False, configured)
    target = vllm_config
    if vllm_config.is_speculative_draft:
        # DSpark constructs derived VllmConfigs with its draft model/TP
        # geometry but the target-owned scheduler. Revalidate the explicit
        # target owner rather than treating the draft as another target model.
        speculative = vllm_config.speculative_config
        if (
            speculative is None
            or speculative.target_model_config is None
            or speculative.target_parallel_config is None
        ):
            raise ValueError(
                f"{SINGLE_PREFILL_BUDGET_KNOB}=1 requires the draft's target config"
            )
        target = copy(vllm_config)
        target.model_config = speculative.target_model_config
        target.parallel_config = speculative.target_parallel_config
        target.is_speculative_draft = False
    enabled, reason = multi_seq_decision(target)
    if not enabled:
        raise ValueError(
            f"{SINGLE_PREFILL_BUDGET_KNOB}=1 requires the admitted "
            f"{KNOB}=1 adapter; {reason or 'the adapter is disabled'}"
        )
    from vllm.models.deepseek_v41 import multi_rows

    decode_requests = group_size(configured, multi_rows.ENABLED)
    # DSpark5: each grouped decoder has <=6 verify rows and can add four
    # drafting slots. Unlike prefill, a group never approaches the 8192-row
    # allocation. Refuse a small allocation that cannot cover that bound.
    assert target.speculative_config is not None  # admission requires DSpark5
    extra = target.speculative_config.max_num_new_target_slots_for_drafting
    decode_slots = decode_requests * (multi_rows.REQUEST_ROWS + extra)
    if target.scheduler_config.max_num_batched_tokens < decode_slots:
        raise ValueError(
            f"{SINGLE_PREFILL_BUDGET_KNOB}=1 needs {decode_slots} token slots "
            f"for {decode_requests} grouped decoder(s)"
        )
    return DraftingCapacity(configured, 1, True, decode_requests)


def _int_knob(name: str, value: str | None, default: str, minimum: int) -> int:
    text = (value or default).strip()
    try:
        number = int(text)
    except ValueError:
        number = minimum - 1
    if number < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {text!r}")
    return number


class PrefillPolicy(NamedTuple):
    """A prefill beside decoding requests (``prefill_policy``)."""

    decode_turns: int = 1
    prefill_burst: int = 1
    prefill_chunk: int = 0


def prefill_policy(chunked_prefill: bool = True) -> PrefillPolicy:
    """The prefill-beside-decoders policy from the environment.

    With one request per step, a prefill step of a long prompt holds a
    pipeline stage for seconds, and a decoding request's next round waits
    behind it. Decode first: a full prefill step gives every decoding
    request ``decode_turns`` steps before the next prefill step (a shorter
    step pro rata; 1 = alternate). Up to ``prefill_burst`` prefill steps
    may run back to back first, the later ones a running request's next
    chunks (with PP2, 2 overlaps two chunks across the stages; the debt is
    the sum). ``prefill_chunk`` > 0 caps a prefill step's tokens
    while another request is decoding; 0 keeps the full token budget,
    because on SM70 every prefill step pays a large fixed cost (1Cat #1295:
    small chunks beside decoders lowered prefill speed and decode rounds
    alike).
    """
    policy = PrefillPolicy(
        _int_knob(DECODE_TURNS_KNOB, envs.VLLM_V41_MULTI_SEQ_DECODE_TURNS, "16", 1),
        _int_knob(PREFILL_BURST_KNOB, envs.VLLM_V41_MULTI_SEQ_PREFILL_BURST, "2", 1),
        _int_knob(PREFILL_CHUNK_KNOB, envs.VLLM_V41_MULTI_SEQ_PREFILL_CHUNK, "0", 0),
    )
    if policy.prefill_chunk and not chunked_prefill:
        # Without chunked prefill a prompt above the cap could not be admitted
        # while another request decodes.
        raise ValueError(f"{PREFILL_CHUNK_KNOB} > 0 needs chunked prefill")
    return policy


def slot_variant(slot: int) -> int:
    """CUDA graph variant of a slot (0 keeps today's graphs)."""
    if not 0 <= slot < MAX_SLOTS:
        raise ValueError(f"{KNOB}: slot {slot} outside 0..{MAX_SLOTS - 1}")
    return 0 if slot == 0 else SLOT_VARIANT_BASE - slot


def _tokens_of(request: Request, end: int | None = None) -> Sequence[int]:
    """The request's tokens [0, end), unchanged by what it appends later: a view
    of its int32 row (VLLM_V41_TOKEN_I32), else a new list."""
    if request.token_row is not None:
        return request.token_row.view(end)
    return list(request.all_token_ids if end is None else request.all_token_ids[:end])


def _session_tokens_match(request: Request, tokens: Sequence[int], hit: int) -> bool:
    if request.token_row is not None:
        return bool(np.array_equal(request.token_row.view(hit), tokens[:hit]))
    return list(request.all_token_ids)[:hit] == list(tokens[:hit])


class V41SlotTable:
    """Which running request owns which slot, plus one session record per slot.

    A slot's device state continues the last sequence that ran in it, so a
    same-session prefix hit is admissible only in the slot that ran that
    session, and only while the slot is free.
    """

    def __init__(
        self,
        num_slots: int,
        ring_reach: int,
        record_sessions: bool,
        log_prefix: bool = False,
        snapshot_hits: bool = False,
        skip_rows: int = 0,
        store=None,
        marks: MarkRule | None = None,
        last: "last_rows.Rule | None" = None,
    ):
        if not 1 <= num_slots <= MAX_SLOTS:
            raise ValueError(f"{KNOB}: {num_slots} slots (supported 1..{MAX_SLOTS})")
        # VLLM_V41_STORE (v41_store_files.SchedulerStore), None with it off.
        if store is not None and not snapshot_hits:
            raise ValueError(f"{STORE_KNOB}=1 needs {SNAPSHOT_HIT_KNOB}=1")
        self.store = store
        # VLLM_V41_STORE_MARKS (None: off), and the running requests that
        # started at 0 or a mark and read whole chunks only since then.
        if marks is not None and store is None:
            raise ValueError(f"{STORE_MARKS_KNOB}=1 needs {STORE_KNOB}=1")
        self.marks = marks
        self.on_edges: set[str] = set()
        # Request id -> the RestoreOp of the store hit its lookup took.
        self.store_matched: dict = {}
        # Entries restored in this step (not evicted by this step's saves).
        self.store_pinned: set = set()
        # Request id -> its pin result, for the reply at its finish.
        self.pin_results: dict = {}
        # VLLM_V41_SNAPSHOT_HIT: off, the table decides and records as before.
        self.snapshot_hits = snapshot_hits
        # Per slot: the positions its rings and its snapshot hold.
        self.rings: list[RingTrack] = [
            RingTrack(skip_rows, last, rounds_ahead()) for _ in range(num_slots)
        ]
        # Per slot: the prompt its snapshot ends (None with rings[k].snap_end -1).
        self.snap_tokens: list[list[int] | None] = [None] * num_slots
        # Per slot: the prompt length of records[k] (None with it).
        self.record_prompt: list[int | None] = [None] * num_slots
        # Running requests by id (their scheduled forwards move the rings).
        self.requests: dict[str, Request] = {}
        # Request id -> the free slot whose snapshot its lookup took.
        self.snap_matched: dict[str, int] = {}
        # Requests admitted by a snapshot hit, until released.
        self.snapshot_admitted: set[str] = set()
        # VLLM_V41_PREFIX_LOG: the lookup notes and the overwritten/dropped
        # records behind the log line; read by no decision.
        self.log_prefix = log_prefix
        self.notes: dict[str, PrefixNote] = {}
        self.history: deque[tuple[str, tuple[list[int], int]]] = deque(
            maxlen=PREFIX_LOG_HISTORY
        )
        self.num_slots = num_slots
        self.ring_reach = ring_reach
        self.record_sessions = record_sessions
        self.owner: list[str | None] = [None] * num_slots
        self.by_req: dict[str, int] = {}
        # Per slot: (all token ids, num computed tokens) of the last request
        # freed from it, like KVCacheManager._v41_last for one request.
        self.records: list[tuple[list[int], int] | None] = [None] * num_slots
        # Request id -> the free slot its admitted session hit continues.
        self.matched: dict[str, int] = {}
        # Per slot: when it was last freed (a count of releases). A fresh
        # prefill overwrites the record that has waited longest, so a chat
        # that has ended gives up its slot before one still taking turns.
        self.freed_at: list[int] = [0] * num_slots
        self.releases = 0

    def slot_of(self, req_id: str) -> int | None:
        return self.by_req.get(req_id)

    def free_slots(self) -> list[int]:
        return [k for k, owner in enumerate(self.owner) if owner is None]

    def forget_lookup(self, req_id: str) -> None:
        """The slot an earlier lookup found: the request is looked up anew (its
        blocks may be gone since) or ends without having been admitted."""
        self.matched.pop(req_id, None)
        self.snap_matched.pop(req_id, None)

    def session_hit(self, request: Request, hit: int) -> bool:
        """KVCacheManager._v41_session_hit, per slot. Remembers the slot."""
        self.forget_lookup(request.request_id)
        if hit % 2:
            return False
        for slot in self.free_slots():
            record = self.records[slot]
            if record is None:
                continue
            tokens, processed = record
            if not processed - self.ring_reach <= hit <= processed:
                continue
            if self.snapshot_hits and not self.rings[slot].live_clean(hit):
                # A request that ended before the previous one's end left rows
                # of the previous one in the ring rows before this hit.
                continue
            if _session_tokens_match(request, tokens, hit):
                self.matched[request.request_id] = slot
                return True
        return False

    def snapshot_hit(self, request: Request, pool_hit: int, grain: int) -> int:
        """VLLM_V41_SNAPSHOT_HIT, after session_hit refused the pool hit: the
        hit at the end of a free slot's snapshot prompt, or 0. Remembers the slot."""
        if not self.snapshot_hits:
            return 0
        tokens = _tokens_of(request)
        for slot in self.free_slots():
            prompt = self.snap_tokens[slot]
            if prompt is None:
                continue
            ring = self.rings[slot]
            verdict, hit = snapshot_verdict(
                common_prefix(tokens, prompt),
                pool_hit,
                grain,
                self.ring_reach,
                ring.snap_lo,
                ring.snap_end,
            )
            if verdict is SnapshotVerdict.HIT:
                self.matched[request.request_id] = slot
                self.snap_matched[request.request_id] = slot
                return hit
        return 0

    def snapshot_unserved(self, request: Request) -> int:
        """The pool did not serve the snapshot hit: the request reads cold.
        Returns the slot whose snapshot was taken (for the log)."""
        self.matched.pop(request.request_id, None)
        return self.snap_matched.pop(request.request_id)

    def store_lookup(self, request: Request, grain: int) -> None:
        """VLLM_V41_STORE, where today's decision is cold: the store's lookup
        (and its check, for an entry with a piece on disk). A hit is kept on
        the request for the scheduler (external tokens) and NewRequestData."""
        req_id = request.request_id
        params = request.sampling_params
        if not store_request(params.extra_args if params is not None else None).read:
            return  # a cold reference read (v41_store_read=skip)
        if self.marks is None:
            found, restore = self.store.lookup(_tokens_of(request), grain, req_id)
        else:
            from vllm.v1.core.sched.v41_store import MarkUse

            use = MarkUse(self.marks.rows, self.marks.last(request.num_prompt_tokens))
            found, restore = self.store.lookup(_tokens_of(request), grain, req_id, use)
        if restore is not None:
            self.store_matched[req_id] = restore
            request.v41_store_hit = found
            request.v41_store_restore = restore
        if self.log_prefix and req_id in self.notes:
            self.notes[req_id] = self.notes[req_id]._replace(store=found)

    def store_release(self, req_id: str) -> None:
        """VLLM_V41_STORE: the request's restore hold ends (its step's output
        came back, its lookup is redone, or it ends)."""
        self.store_matched.pop(req_id, None)
        self.store.release(req_id)

    def take_store_ops(self) -> tuple:
        """VLLM_V41_STORE: this step's ops for SchedulerOutput."""
        self.store_pinned.clear()
        return self.store.take_ops()

    def forward(self, req_id: str, rows: int) -> None:
        """VLLM_V41_SNAPSHOT_HIT: a step of ``rows`` rows was scheduled for a
        running request, from its computed position (end_step runs before the
        scheduler advances it)."""
        request = self.requests[req_id]
        slot = self.by_req[req_id]
        if self.rings[slot].forward(
            request.num_computed_tokens, rows, request.num_prompt_tokens
        ):
            self.snap_tokens[slot] = _tokens_of(request, request.num_prompt_tokens)
            if self.store is not None:
                # VLLM_V41_STORE: the forward ends the prompt: save it (
                # as a pinned entry when the request carries a pin key).
                params = request.sampling_params
                pin = store_request(params.extra_args if params is not None else None).pin
                _, result = self.store.save(
                    slot,
                    self.snap_tokens[slot],
                    self.rings[slot].snap_lo,
                    frozenset(self.store_pinned),
                    req_id,
                    request.num_computed_tokens,  # the forward's first position
                    pin,
                )
                if result is not None:
                    self.pin_results[req_id] = result
        elif req_id in self.on_edges:
            self._mark(request, slot, rows)

    def _mark(self, request: Request, slot: int, rows: int) -> None:
        """VLLM_V41_STORE_MARKS: a chunk of a read that is on the cold read's
        edges was scheduled: keep the slot at its end where the rule says so."""
        assert self.marks is not None
        start = request.num_computed_tokens
        end = start + rows
        if rows != self.marks.rows:
            self.on_edges.discard(request.request_id)
        elif self.marks.keeps(end, request.num_prompt_tokens):
            self.store.mark(
                slot,
                _tokens_of(request, end),
                self.rings[slot].lo,
                frozenset(self.store_pinned),
                request.request_id,
                start,
            )

    def assign(self, request: Request) -> int:
        """Give an admitted (new or resumed) request its slot."""
        req_id = request.request_id
        if req_id in self.by_req:
            raise RuntimeError(f"{KNOB}: request {req_id} already owns a slot")
        free = self.free_slots()
        if not free:
            raise RuntimeError(
                f"{KNOB}: no free slot for request {req_id} "
                f"({self.num_slots} slots, owners {self.owner})"
            )
        matched = self.matched.pop(req_id, None)
        restore = self.store_matched.pop(req_id, None)
        if restore is not None:
            # VLLM_V41_STORE: a store hit starts in any free slot.
            if matched is not None or request.num_computed_tokens != restore.at:
                raise RuntimeError(
                    f"{STORE_KNOB}: request {req_id} admitted at "
                    f"{request.num_computed_tokens} with a store hit at "
                    f"{restore.at} (session slot {matched})"
                )
            return self._assign_store(request, restore, free)
        if request.num_computed_tokens > 0:
            # A prefix hit continues one slot's device state; any other slot
            # would read another sequence's rings and packed rows.
            if matched is None or matched not in free:
                raise RuntimeError(
                    f"{KNOB}: request {req_id} starts at "
                    f"{request.num_computed_tokens} cached tokens without a "
                    "free slot that holds that session"
                )
            slot = matched
        else:
            # Fresh prefill: prefer a slot without a session record worth
            # keeping (an unused slot), else the free slot freed longest ago.
            # The lowest free slot instead made every new chat evict slot 0
            # while ended chats' records pinned the others, so most prompt
            # tokens missed the cache.
            unused = [k for k in free if self.records[k] is None]
            slot = (
                unused[0]
                if unused
                else min(free, key=lambda k: self.freed_at[k])
            )
        self.owner[slot] = req_id
        self.by_req[req_id] = slot
        if self.snapshot_hits:
            self.rings[slot].start(request.num_computed_tokens)
            if self.rings[slot].snap_end < 0:
                self.snap_tokens[slot] = None
            self.requests[req_id] = request
            if self.snap_matched.pop(req_id, None) is not None:
                self.snapshot_admitted.add(req_id)
        if self.store is not None:
            # The slot's rows that are still an entry's.
            if request.num_computed_tokens == 0:
                self.store.index.set_base(slot, None)
                self._edges_from_here(request)
            else:
                self.store.index.base_after_hit(slot, request.num_computed_tokens)
                if self.store.dump is not None and req_id in self.snapshot_admitted:
                    # VLLM_V41_STORE_DUMP: a snapshot hit, the reference of
                    # a store hit.
                    self.store.dump_start(
                        req_id, slot, request.num_computed_tokens,
                        _tokens_of(request, self.rings[slot].snap_end),
                    )
        return slot

    def _edges_from_here(self, request: Request) -> None:
        """VLLM_V41_STORE_MARKS: the request starts on an edge. One that asks
        for prompt log-probabilities is never skipped (prefill_skip.py): its
        rings are not a cold read's. A reference read (v41_store_read=skip)
        leaves no marks."""
        if self.marks is None:
            return
        params = request.sampling_params
        if params is None or (
            params.prompt_logprobs is None and store_request(params.extra_args).read
        ):
            self.on_edges.add(request.request_id)

    def _fresh_slot(self, free: list[int]) -> int:
        """The slot a fresh prefill takes (the same choice as in assign)."""
        unused = [k for k in free if self.records[k] is None]
        return unused[0] if unused else min(free, key=lambda k: self.freed_at[k])

    def _assign_store(self, request: Request, restore, free: list[int]) -> int:
        """VLLM_V41_STORE: the slot a fresh prefill would take; its rings,
        packed rows and pages are the entry's after the workers' restore."""
        req_id = request.request_id
        slot = self._fresh_slot(free)
        self.owner[slot] = req_id
        self.by_req[req_id] = slot
        from vllm.v1.core.sched.v41_store import MarkRestoreOp

        if isinstance(restore, MarkRestoreOp):
            self.rings[slot].start_mark(restore.at, restore.ring_lo)
            self._edges_from_here(request)
        else:
            self.rings[slot].start_store(restore.at, restore.ring_lo, restore.prompt_end)
        self.snap_tokens[slot] = None
        # The slot's record stays until the release, as for a fresh prefill: no
        # hit can take it while the slot is busy, and the release reports it as
        # overwritten in the prefix log's history.
        self.requests[req_id] = request
        self.store.index.set_base(slot, (restore.entry, restore.at))
        self.store_pinned.add(restore.entry)
        # Freed before its prompt end, it is treated as a snapshot hit is
        # (release: no ordinary hit continues it).
        self.snapshot_admitted.add(req_id)
        if self.store.dump is not None:
            self.store.dump_start(
                req_id, slot, restore.at, _tokens_of(request, restore.prompt_end)
            )
        return slot

    def release(self, request: Request, *, record_session: bool = True) -> None:
        """Blocks freed (finish, abort, preemption): record and free the slot."""
        req_id = request.request_id
        self.forget_lookup(req_id)
        self.on_edges.discard(req_id)
        if self.store_matched.pop(req_id, None) is not None:
            # VLLM_V41_STORE: looked up, never admitted: its hold ends. An
            # admitted request's hold ends with its first step's output.
            self.store.release(req_id)
        self.notes.pop(req_id, None)  # VLLM_V41_PREFIX_LOG (empty when off)
        slot = self.by_req.pop(req_id, None)
        if slot is None:
            return
        self.owner[slot] = None
        self.releases += 1
        self.freed_at[slot] = self.releases
        if self.snapshot_hits:
            self.requests.pop(req_id, None)
            if (
                req_id in self.snapshot_admitted
                and request.num_computed_tokens < request.num_prompt_tokens
            ):
                # Freed while reading the rows after its snapshot hit: no
                # ordinary hit may continue it (the snapshot itself stands:
                # the request wrote nothing before its hit).
                record_session = False
            self.snapshot_admitted.discard(req_id)
        if self.log_prefix:
            self._note_release(slot, request, record_session)
        if self.record_sessions and record_session:
            self.records[slot] = (
                _tokens_of(request),
                request.num_computed_tokens,
            )
            if self.snapshot_hits:
                self.record_prompt[slot] = request.num_prompt_tokens
        else:
            self.records[slot] = None
            if self.snapshot_hits:
                self.record_prompt[slot] = None

    # -- VLLM_V41_PREFIX_LOG (reads the table, changes no decision) ----------
    def _note_release(self, slot: int, request: Request, record_session: bool) -> None:
        old = self.records[slot]
        tokens = _tokens_of(request)
        if old is not None and (
            not (self.record_sessions and record_session)
            or common_prefix(tokens, old[0]) < old[1] - self.ring_reach
        ):
            self.history.appendleft(("overwritten", old))
        if self.record_sessions and not record_session:
            self.history.appendleft(("dropped", (tokens, request.num_computed_tokens)))

    def note(
        self,
        request: Request,
        pool_hit: int | None,
        hit: int,
        grain: int,
        snapshot_slot: int = -1,
        unserved: bool = False,
    ) -> None:
        """get_computed_blocks' result; the latest one before admission counts."""
        self.notes[request.request_id] = PrefixNote(
            pool_hit,
            hit,
            grain,
            tuple(
                (owner is None, record)
                for owner, record in zip(self.owner, self.records)
            ),
            tuple(self.history),
            tuple(
                RingNote(
                    ring.lo, ring.end, ring.snap_lo, ring.snap_end, prompt, record_prompt
                )
                for ring, prompt, record_prompt in zip(
                    self.rings, self.snap_tokens, self.record_prompt
                )
            )
            if self.snapshot_hits
            else (),
            snapshot_slot,
            unserved,
            self.store is not None,
        )

    def log_admission(self, request: Request, slot: int) -> None:
        decision = classify_prefix(
            _tokens_of(request),
            slot,
            request.num_preemptions > 0,
            self.notes.pop(request.request_id, None),
            self.ring_reach,
        )
        logger.info("%s", format_prefix(request.request_id, decision))


_WAITING = "waiting"


class _Burst(enum.Enum):
    NORMAL = enum.auto()
    READ_LONGEST = enum.auto()
    ADMIT_ONE = enum.auto()


class Admission(enum.Enum):
    """How MULTI_SEQ admits a request (K4d)."""

    GROUPED = "grouped"  # shares the server with the other resident requests
    EXCLUSIVE = "exclusive"  # structured output: served as the only resident request


def admission(request: Request) -> Admission:
    return Admission.EXCLUSIVE if request.use_structured_output else Admission.GROUPED


def may_admit(
    candidate: Admission, resident: Sequence[Admission], exclusive_waiting: bool
) -> bool:
    """Whether a waiting request may be admitted now. Nothing joins an
    EXCLUSIVE request; an EXCLUSIVE request enters only an empty server; while
    one waits, no GROUPED request is admitted (the server drains for it)."""
    if Admission.EXCLUSIVE in resident:
        return False
    if candidate is Admission.EXCLUSIVE:
        return not resident
    return not exclusive_waiting


def group_size(num_slots: int, multi_rows: bool) -> int:
    """Decoding requests per step: min(slots, 4) with VLLM_V41_MULTI_ROWS=1, else today's one."""
    return min(num_slots, 4) if multi_rows else 1


class V41SchedulerMultiSeq:
    """Scheduler side: the step policy, slots and the held record."""

    def __init__(
        self,
        num_slots: int,
        ring_reach: int,
        record_sessions: bool,
        policy: PrefillPolicy | None = None,
        token_budget: int = 8192,
        group_decode: int = 1,
        pipeline_depth: int = 1,
        store=None,
        slices: read_slices.ReadSlices | None = None,
    ):
        policy = policy or PrefillPolicy()
        if (
            policy.decode_turns < 1
            or policy.prefill_burst < 1
            or policy.prefill_chunk < 0
            or token_budget < 1
        ):
            raise ValueError(f"{KNOB}: {policy}, token_budget {token_budget}")
        if not 1 <= group_decode <= 4:
            raise ValueError(f"{KNOB}: group_decode {group_decode} (1..4)")
        if not 1 <= pipeline_depth <= 5:
            raise ValueError(f"{KNOB}: pipeline_depth {pipeline_depth} (1..5)")
        skip_rows, last = 0, None
        if snapshot_hit_requested():
            # The workers' value (model.py: _v41_skip_rows), from the same
            # environment. Imported here: the model package is not needed off.
            from vllm.models.deepseek_v41 import last_rows, prefill_skip

            skip_rows, last = prefill_skip.skip_rows(), last_rows.rule()
        marks = None
        if store_marks_requested():
            if not turn_chunks():
                raise ValueError(f"{STORE_MARKS_KNOB}=1 needs {TURN_CHUNKS_KNOB}")
            marks = MarkRule(token_budget, skip_rows)
            logger.info(
                "%s=1 active (scheduler): a read from a prompt's start leaves a place to "
                "resume at the end of chunks 1 to 4 and of every 8th chunk of %d rows, up to "
                "%d rows before the prompt's end.", STORE_MARKS_KNOB, token_budget, skip_rows,
            )
        self.slots = V41SlotTable(
            num_slots,
            ring_reach,
            record_sessions,
            prefix_log_requested(),
            snapshot_hit_requested(),
            skip_rows,
            store,
            marks,
            last,
        )
        if self.slots.snapshot_hits:
            if not record_sessions or group_decode != 1:
                raise ValueError(
                    f"{SNAPSHOT_HIT_KNOB}=1 needs session records and one "
                    f"request per step (records {record_sessions}, group "
                    f"{group_decode})"
                )
            logger.info(
                "%s=1 active (scheduler): a request that contains a free slot's "
                "whole last prompt may start at that prompt's end (the hit is "
                "the pool hit cut to it, floored to the grain, at most %d rows "
                "before it); every admission is decided from the slot's ring "
                "positions (%d ring rows, %d rows read before a forward, "
                "prefill skip rows %d).",
                SNAPSHOT_HIT_KNOB,
                ring_reach,
                RING_ROWS,
                RING_WINDOW,
                skip_rows,
            )
        if self.slots.log_prefix:
            logger.info(
                "%s=1 active (scheduler): one line per admitted request with its "
                "slot, the pool hit, the hit taken and the reason (numbers only); "
                "ring reach %d, session records %s.",
                PREFIX_LOG_KNOB,
                ring_reach,
                "on" if record_sessions else "off",
            )
        self.policy = policy
        self.token_budget = token_budget
        # VLLM_V41_MULTI_ROWS: up to group_decode decoding
        # requests share one step (one forward, several requests' rows);
        # 1 = one request per step. Prefill steps always run one request.
        self.group_decode = group_decode
        # The engine's batch queue holds pipeline_depth steps
        # (the PP size) and a decoding request has at most one step in flight.
        # Up to pipeline_depth single-request steps already share the stages,
        # so decoders group only when there are more of them than that
        # (simulated, PP2 at the measured cost of an overlap: 2
        # decoders 156.9 tok/s alternating vs 141.1 in one group; 3 decoders
        # 159.0 in one group vs 156.9 alternating, 144.4 in groups of 2 + 1).
        self.pipeline_depth = pipeline_depth
        self.decoding_now = 0
        # This step's requests when several decode together (LRU order),
        # else () and ``turn`` names the one request.
        self.group: tuple[str, ...] = ()
        self.last_step: dict[str, int] = {}
        self.turn: str | None = None  # a running request id, _WAITING or None
        self.last_turn_running = False
        self.waiting_backoff = False
        # Prefill beside decoders: the decode steps each decoding request is
        # owed (a full prefill step adds decode_turns, each of its own steps
        # pays one), the prefill steps in a row since the last decode step,
        # and this step's choice.
        self.owed: dict[str, Fraction] = {}
        self.prefill_run = 0
        self.step_decoders: list[str] = []
        self.prefill_turn = False
        self.holding_prefill = False
        self.token_cap: int | None = None
        # The requests of the latest step that scheduled any. A request runs
        # every pipeline_depth-th step at the earliest, so while one request
        # decodes alone its step is the latest that scheduled any until its
        # next one (with several, each one's step is in flight in turn).
        self.in_flight: frozenset[str] = frozenset()
        self.held_empty_steps = 0
        # K4d admission (Admission): the resident requests' admissions and
        # whether an EXCLUSIVE request waits, as of this step's begin_step.
        self.resident: tuple[Admission, ...] = ()
        self.exclusive_waiting = False
        # VLLM_V41_MULTI_SEQ_PROMPT_END_HOLD=N (0: off, nothing below is
        # read). The step that ends a request's prompt opens N decode steps
        # for it: ``opening`` holds what is left of them per request. While a
        # running request has any left, no prompt chunk of a request that is
        # already running is scheduled (``read_held``: this step held one);
        # admissions and decode steps go on as before.
        # VLLM_V41_PP_TURN_CHUNKS=n (0: off, nothing below is read): the cut
        # of a request's prompt rows (turn_chunk_rows) from the rows it had
        # left when it began (``first_left``), and a request in its tail
        # reads before any request that is not (_tail_first).
        self.turn_chunks = turn_chunks()
        self.short_turn = short_turn_chunks()
        self.turn_skip_rows = 0
        self.first_left: dict[str, int] = {}
        self.cuts: dict[str, list[int]] = {}  # the chunks scheduled so far (_note_cut)
        if self.turn_chunks:
            from vllm.models.deepseek_v41 import prefill_skip

            self.turn_skip_rows = prefill_skip.skip_rows()
            if self.turn_skip_rows <= 0:
                raise ValueError(
                    f"{TURN_CHUNKS_KNOB}={self.turn_chunks} needs "
                    f"{prefill_skip.KNOB} (the cut is made around the rows the "
                    "prompt skip cannot skip; the skip is off)"
                )
            logger.info(
                "%s=%d active (scheduler): a request's last min(rows, %d) prompt "
                "rows are read in %d chunk(s) of a multiple of %d rows, the rows "
                "before them in chunks of at most %d ending %d rows before the "
                "prompt's end; a request in those last rows reads before a "
                "request that is not; a request with fewer than %d rows to read "
                "is cut as before.",
                TURN_CHUNKS_KNOB,
                self.turn_chunks,
                self.turn_skip_rows,
                self.turn_chunks,
                TURN_CHUNK_GRAIN,
                token_budget,
                self.turn_skip_rows,
                TURN_CHUNK_MIN_TURN,
            )
            if self.short_turn:
                logger.info(
                    "%s=%d active (scheduler): a request that begins with %d to %d "
                    "rows is read in %d chunks.",
                    SHORT_TURN_KNOB,
                    self.short_turn,
                    SHORT_TURN_MIN,
                    TURN_CHUNK_MIN_TURN - 1,
                    self.short_turn,
                )
        self.prompt_end_hold = prompt_end_hold_rounds()
        self.align_reads = align_reads_requested()
        if self.align_reads:
            if pipeline_depth not in (3, 5) or not self.turn_chunks or group_decode != 1:
                raise ValueError(
                    f"{ALIGN_READS_KNOB}=1 requires PP3 or PP5, turn chunks and "
                    "one request per step"
                )
            logger.info(
                "%s=1 active (scheduler): align four or more similar long "
                "reads before the first answer",
                ALIGN_READS_KNOB,
            )
        self.align_bursts = align_bursts_requested()
        self.large_group: set[str] = set()
        # The most reads one group holds, and the most requests (running and
        # queued) with which the scheduler still names the queued ones.
        self.burst_reads, self.burst_requests = 4, 5
        if align_many_requested():
            if not self.align_bursts:
                raise ValueError(
                    f"{ALIGN_MANY_KNOB}=1 needs {ALIGN_BURSTS_KNOB}=1"
                )
            self.burst_reads = self.burst_requests = 8
            logger.info(
                "%s=1 active (scheduler): align nearby reads in groups of 2-8",
                ALIGN_MANY_KNOB,
            )
        if self.align_bursts:
            if pipeline_depth not in (3, 5) or not self.turn_chunks or group_decode != 1:
                raise ValueError(
                    f"{ALIGN_BURSTS_KNOB}=1 requires PP3 or PP5, turn chunks and "
                    "one request per step"
                )
            logger.info(
                "%s=1 active (scheduler): align nearby reads in groups of 2-4",
                ALIGN_BURSTS_KNOB,
            )
        # VLLM_V41_READ_FEWEST: which of several prompts is read. ``passing``:
        # the request whose chunk goes in between two of another's in this step,
        # beside the burst's count; the writers are owed their steps for it.
        self.read_fewest = envs.VLLM_V41_READ_FEWEST
        self.passing: str | None = None
        if self.read_fewest:
            if self.align_reads or self.align_bursts or slices is not None:
                raise ValueError(
                    f"{READ_FEWEST_KNOB}=1 is an order of reads of its own: unset "
                    f"{ALIGN_READS_KNOB}, {ALIGN_BURSTS_KNOB} and {read_slices.KNOB}"
                )
            from vllm.models.deepseek_v41 import prefill_skip

            self.read_skip_rows = prefill_skip.skip_rows()
            logger.info(
                "%s=1 active (scheduler): of the prompts being read the one with "
                "the fewest rows left is read to its end first, the older on a tie",
                READ_FEWEST_KNOB,
            )
        # VLLM_V41_READ_HALF: this step's rows if it takes several chunks of a lone read (take_wide), else 0.
        self.wide = 0
        if read_half.ON:
            if token_budget != read_half.CHUNK or slices is not None or group_decode != 1:
                raise ValueError(
                    f"{read_half.KNOB}=1 needs prompt chunks of {read_half.CHUNK} rows (they have {token_budget}), "
                    f"one request per step, and not {read_slices.KNOB}"
                )
            logger.info(
                "%s=1 active (scheduler): while one request reads and nobody waits, a step takes its next two or three "
                "chunks, %d rows at most, as long as they end %d rows before its prompt does",
                read_half.KNOB, read_half.STEP, read_half.SKIPPED,
            )
        self.decode_phase = 0
        if decode_phase_requested():
            if (
                pipeline_depth not in (3, 5)
                or not self.prompt_end_hold
                or not self.turn_chunks
                or policy.prefill_burst != 2
                or group_decode != 1
            ):
                raise ValueError(
                    f"{DECODE_PHASE_KNOB}=1 requires PP3 or PP5, opening protection, "
                    "turn chunks, a two-step burst and one request per step"
                )
            self.decode_phase = min(self.prompt_end_hold, 96)
            logger.info(
                "%s=1 active (scheduler): after two full prompt steps, "
                "protect %d decode steps against resident reads. "
                "Admission debt and prompt tails are unchanged.",
                DECODE_PHASE_KNOB,
                self.decode_phase,
            )
        self.opening: dict[str, int] = {}
        self.hold_logged: set[str] = set()
        self.read_held = False
        self._step_requests: dict[str, Request] = {}
        # VLLM_V41_READ_SLICES (None: off, nothing below is read): the order of
        # steps while a chat reads beside others, what it chose for the next
        # step, and the ended requests whose last chunk is still in a lane.
        self.slices = slices
        self.choice: read_slices.Choice | None = None
        self.held: dict[str, Request] = {}
        if slices is not None:
            if group_decode != 1:
                raise ValueError(f"{read_slices.KNOB} needs one request per step, not {group_decode}")
            from vllm.models.deepseek_v41 import prefill_skip

            self.read_skip_rows = prefill_skip.skip_rows()
        if self.prompt_end_hold:
            logger.info(
                "%s=%d active (scheduler): the step that ends a request's prompt "
                "opens %d decode step(s) for it; while a running request has "
                "opening steps left, no prompt chunk of a request that is "
                "already running is scheduled. Admissions and decode steps are "
                "scheduled as before.",
                PROMPT_END_HOLD_KNOB,
                self.prompt_end_hold,
                self.prompt_end_hold,
            )

    # -- VLLM_V41_READ_SLICES -----------------------------------------------
    @property
    def sliced(self) -> bool:
        """The order of steps is v41_read_slices': no decode debt, no opening
        steps. With one chat open the two orders are the same."""
        return self.slices is not None and self.slices.enabled

    def next_turn(
        self,
        running: list[Request],
        has_waiting: bool,
        can_admit: bool,
        step: int,
        exclusive_waiting: bool,
        open_requests: int,
        now: float,
    ) -> read_slices.Choice:
        """What the step numbered ``step`` is to be; ``begin_step`` or
        ``begin_cut`` carries it out."""
        slices = self.slices
        assert slices is not None
        writers = tuple(
            read_slices.Writer(r.request_id, r.next_decode_eligible_step)
            for r in running
            if self.is_decoding(r) and not slices.answer_owed(r.request_id)
        )
        view = read_slices.View(
            step,
            writers,
            self._next_reader(running, has_waiting, can_admit, exclusive_waiting),
            open_requests,
            now,
        )
        self.choice = slices.choose(view)
        return self.choice

    def _next_reader(
        self, running: list[Request], has_waiting: bool, can_admit: bool, exclusive_waiting: bool
    ) -> read_slices.Reader | None:
        """Whose chunk is next, by today's rules among readers: a prompt that
        is in its last rows first, else the one that waited longest, and a
        waiting request every other time."""
        slices = self.slices
        assert slices is not None
        reading = [r for r in running if not self.is_decoding(r)]
        tails = begun = False
        if self.turn_chunks:
            reading, tails, begun = self._tail_first(reading)
        if begun:
            reading = [r for r in reading if self._tail_begun(r)]
        resident = [admission(r) for r in running]
        admit = (
            has_waiting
            and can_admit
            and bool(self.slots.free_slots())
            and Admission.EXCLUSIVE not in resident
            and not (exclusive_waiting and (running or not slices.lanes.empty()))
            and not self.waiting_backoff
            and not tails
        )
        if admit and (self.last_turn_running or not reading):
            return read_slices.Arriving()
        if not reading:
            return None
        request = min(reading, key=lambda r: self.last_step.get(r.request_id, -1))
        computed = request.num_computed_tokens
        rows = self.prompt_chunk_rows(
            request, computed, min(request.num_tokens - computed, self.token_budget)
        )
        return read_slices.Reading(request.request_id, rows)

    def begin_cut(
        self, choice: read_slices.Choice, running: list[Request], exclusive_waiting: bool
    ) -> None:
        """This step's turn as v41_read_slices chose it."""
        self.resident = tuple(admission(r) for r in running)
        self.exclusive_waiting = exclusive_waiting
        self.waiting_backoff = self.prefill_turn = False
        self.holding_prefill = self.read_held = False
        self.group = ()
        self.step_decoders = []
        self.token_cap = None
        self.prefill_run = 0
        self.turn = None
        if isinstance(choice, read_slices.SendRound):
            self.turn = choice.chat
        elif isinstance(choice, read_slices.SendSmall):
            self.turn = choice.chat
            self.prefill_turn = self.last_turn_running = True
        elif isinstance(choice, read_slices.SendPart):
            if isinstance(choice.enter, read_slices.Arriving):
                self.turn = _WAITING
                self.prefill_turn = True
                self.last_turn_running = False
            elif isinstance(choice.enter, read_slices.Reading):
                self.turn = choice.enter.chat
                self.prefill_turn = self.last_turn_running = True
        elif not isinstance(choice, read_slices.SendEmpty):
            raise read_slices.Fault(f"{read_slices.KNOB}: no step to schedule for {choice}")

    def hold_small(self, rows: int, unwritten: bool) -> bool:
        """A request being admitted has so few rows left that its step would
        go uncut past the chunks in the lanes: it waits while one of them is
        still to be saved (the request may start from that save), and while one
        fills blocks it starts from (``unwritten``: the same text asked twice)."""
        slices = self.slices
        return (
            slices is not None
            and rows <= read_slices.SMALL
            and not slices.lanes.empty()
            and (unwritten or not slices.small_may_go(None))
        )

    def _awaits_held(self, request: Request) -> bool:
        """The request goes on where one ended whose chunk is still in a lane:
        it is admitted once that slot is free, and finds its rows."""
        if not self.held or not self.slots.record_sessions:
            return False
        tokens = _tokens_of(request)
        return any(
            common_prefix(tokens, _tokens_of(h))
            >= max(1, h.num_computed_tokens - self.slots.ring_reach)
            for h in self.held.values()
        )

    def seal(
        self,
        requests: dict[str, Request],
        scheduled: dict[str, int],
        slots: dict[str, int],
        saves: bool,
        set_back: bool,
    ) -> tuple[read_slices.ReadStep, read_slices.Cut | None]:
        """The step was scheduled (computed counts not advanced yet): what the
        workers do in it, and the chunk that leaves the last board in it.
        ``saves``: the workers save the slot behind it; ``set_back``: a chat was
        set back for want of blocks, perhaps the step's own."""
        slices = self.slices
        assert slices is not None
        choice, self.choice = self.choice, None
        if choice is None:
            raise read_slices.Fault(f"{read_slices.KNOB}: a step was scheduled that nobody chose")
        rows = sum(scheduled.values())
        part = choice if isinstance(choice, read_slices.SendPart) else None
        if part is not None and rows <= read_slices.SMALL * bool(scheduled):
            # nothing could be scheduled, or a first step of a few rows, which goes uncut
            if not scheduled:
                if slices.lanes.empty():
                    return slices.send_empty(), None
                return slices.send_part(None, part.parts)
            part = None
        if part is not None:
            ((chat, n),) = scheduled.items()
            request = requests[chat]
            end = request.num_computed_tokens + n
            params = request.sampling_params
            stops = (
                0 < self.read_skip_rows <= request.num_prompt_tokens - end
                and (params is None or params.prompt_logprobs is None)
            )
            cut = slices.cut(
                chat, slots[chat], n, read_slices.LAYERS_WHEN_SKIPPED if stops else None,
                end >= request.num_tokens, saves,
            )
            return slices.send_part(cut, part.parts)
        if not scheduled:
            sends = isinstance(choice, read_slices.SendRound | read_slices.SendSmall)
            if sends and not slices.draining and not set_back:
                raise read_slices.Fault(f"{read_slices.KNOB}: {choice} scheduled nothing")
            return slices.send_empty(), None
        ends = None
        for chat, n in scheduled.items():
            request = requests[chat]
            first = request.num_output_tokens == 0 or not self.is_decoding(request)
            if first and request.num_computed_tokens + n >= request.num_tokens:
                ends = chat
        return slices.send_uncut(tuple(scheduled), rows, ends), None

    # -- the step policy -------------------------------------------------
    @staticmethod
    def can_run(request: Request, current_step: int) -> bool:
        """A running request with work and no step of it still in flight."""
        if current_step < request.next_decode_eligible_step:
            return False
        return (
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens
            > 0
        )

    @staticmethod
    def is_decoding(request: Request) -> bool:
        """Its prompt (or resumed history) is scheduled: at most the last
        sampled token is left (an in-flight verify step leaves fewer)."""
        return request.num_tokens - request.num_computed_tokens <= 1

    def _owes(self, request: Request) -> bool:
        return self.owed.get(request.request_id, 0) >= 1

    def _prefill_held(
        self,
        running: list[Request],
        candidates: list[Request],
        admit: bool,
        current_step: int,
    ) -> bool:
        """Decode first: a prefill step waits while a decoding request that
        can run, or whose step is in flight, is owed a step."""
        if not admit and all(self.is_decoding(r) for r in candidates):
            return False  # no prefill step wants to run
        owing = [
            r
            for r in running
            if self.is_decoding(r)
            and self._owes(r)
            and (self.can_run(r, current_step) or r.request_id in self.in_flight)
        ]
        if not owing:
            return False
        if self.held_empty_steps >= max(2, self.pipeline_depth):
            # A request runs every pipeline_depth-th step (the PP sampled-token
            # ring), so an owed decoder alone leaves pipeline_depth - 1 held
            # steps that schedule nothing between two of its own: one at two
            # stages, two at three. That many and one more: the request that
            # holds the prefill is neither runnable nor in flight. Never stall.
            raise RuntimeError(
                f"{KNOB}: prefill debt remains with no runnable or in-flight request"
            )
        return True

    def begin_step(
        self,
        running: Iterable[Request],
        has_waiting: bool,
        can_admit: bool,
        current_step: int,
        exclusive_waiting: bool = False,
        burst_waiting: tuple[Request, ...] = (),
    ) -> None:
        """Choose this step's turn: one running request or the waiting queue.

        Waiting requests get every other turn (and any turn when no running
        request can run); a waiting turn that schedules nothing hands the
        next turn to the running requests, so a full KV pool cannot stall
        the requests that would free it. Among running requests, the least
        recently scheduled goes first.

        Decode first: a prefill step (a waiting request's admission or a
        running request's prefill chunk) of t tokens, against a full step of
        T tokens (the token budget, or the chunk cap while it applies), owes
        every decoding request ``decode_turns * t / T`` steps (fractions carry
        over). A running request's prefill may first take ``prefill_burst``
        steps in a row. Then the next prefill step waits: the decoding
        requests that are owed steps go first, then the other decoding
        requests, and the step stays empty while the only one owed is in
        flight.
        """
        self.wide = 0
        running = list(running)
        candidates = [r for r in running if self.can_run(r, current_step)]
        if self.prompt_end_hold and not self.sliced:
            candidates = self._hold_reads(running, candidates)
        self.passing = None
        if self.read_fewest:
            candidates = self._fewest_first(candidates)
        burst = _Burst.NORMAL
        # Keep the ordering as a larger read group drains. An
        # intervening short turn is not a fifth large reader.
        if (
            self.align_bursts
            and len(running) > self.burst_reads
            and len(self.large_group) < len(running)
            and all(
                self.first_left.get(r.request_id, 0) >= 2 * self.token_budget
                for r in running
            )
        ):
            self.large_group.update(r.request_id for r in running)
        eligible = (
            self.align_bursts
            and not self.large_group
            and len(running) == len(candidates)
        )
        if (
            eligible
            and len(burst_waiting) == 1
            and 2 <= len(running) <= self.burst_reads
            and can_admit
            and not exclusive_waiting
            and sum(not self._in_tail(r) for r in running) <= 1
            and all(
                r.num_tokens - r.num_computed_tokens
                <= self.turn_skip_rows + self.token_budget
                for r in running
            )
            and self._nearby_reads(running, ())
        ):
            # Abandoning rotation here lets the first decoder hold back
            # every other reader, then the new turn. Prefix hits are only
            # known at admission. Finish at most one budget of heads,
            # give each tail its first chunk and let the newcomer take
            # one step. Started tails can finish under the debt rules.
            burst = (
                _Burst.ADMIT_ONE
                if all(self._tail_begun(r) for r in running)
                else _Burst.READ_LONGEST
            )
        elif (
            eligible
            and running
            and 2 <= len(running) + len(burst_waiting) <= self.burst_reads
            and (not has_waiting or burst_waiting)
            and self._nearby_reads(running, burst_waiting)
        ):
            # Two head steps can take an 8K prompt into its tail before
            # the next admission. Give an already queued peer a turn.
            burst = _Burst.ADMIT_ONE if burst_waiting else _Burst.READ_LONGEST
        if burst is _Burst.READ_LONGEST:
            candidates = self._longest_first(candidates)
        elif (
            self.align_reads
            and len(running) >= 4
            and not has_waiting
            and len(candidates) == len(running)
        ):
            candidates = self._align_reads(candidates)
        tail_reads = tail_begun = False
        if self.turn_chunks:
            candidates, tail_reads, tail_begun = self._tail_first(candidates)
        self.resident = tuple(admission(r) for r in running)
        self.exclusive_waiting = exclusive_waiting
        # No admission turn when no waiting request may enter (K4d): an
        # EXCLUSIVE request is resident, or one waits for the server to drain.
        admissible = Admission.EXCLUSIVE not in self.resident and not (
            exclusive_waiting and running
        )
        admit = has_waiting and can_admit and admissible and not self.waiting_backoff
        if burst is _Burst.READ_LONGEST or (tail_reads and burst is _Burst.NORMAL):
            # Only an already queued peer in a bounded burst may interrupt
            # the tail. Otherwise it is n steps or fewer from its token.
            admit = False
        self.waiting_backoff = False
        self.prefill_turn = False
        self.holding_prefill = False
        self.group = ()
        prefilling = [r for r in candidates if not self.is_decoding(r)]
        self.decoding_now = sum(1 for r in running if self.is_decoding(r))
        if burst is _Burst.ADMIT_ONE and admit:
            self.turn = _WAITING
            self.last_turn_running = False
            self.prefill_turn = True
        elif tail_begun:
            # VLLM_V41_PP_TURN_CHUNKS: a tail that has begun is read back to
            # back, as the one chunk it was before the switch: neither the
            # burst's limit nor a decoder's debt comes between its chunks (the
            # debt of each chunk is counted as ever and holds the next prompt
            # step after the tail). Its FIRST chunk waits for the burst and
            # the debt like any prompt step. Two tails take turns, the least
            # recently scheduled first.
            self._choose_running(
                [r for r in prefilling if self._tail_begun(r)]
            )
            self.prefill_turn = True
        elif prefilling and (
            0 < self.prefill_run < self.policy.prefill_burst
            or (self.passing is not None and not admit)
        ):
            self._choose_running(prefilling)  # the burst goes on
            self.prefill_turn = True
        else:
            self.holding_prefill = self._prefill_held(
                running, candidates, admit, current_step
            )
            if self.holding_prefill:
                decoding = [r for r in candidates if self.is_decoding(r)]
                owed = [r for r in decoding if self._owes(r)]
                self._choose_running(owed or decoding)
                # owed decoders first, then the others, LRU within each
                self._group([*self._lru(owed), *self._lru(decoding)])
            elif admit and (self.last_turn_running or not candidates):
                self.turn = _WAITING
                self.last_turn_running = False
                self.prefill_turn = True
            else:
                self._choose_running(candidates)
                self.prefill_turn = any(r.request_id == self.turn for r in prefilling)
                if not self.prefill_turn:
                    self._group(
                        self._lru([r for r in candidates if self.is_decoding(r)])
                    )
        self.step_decoders = (
            [
                r.request_id
                for r in running
                if self.is_decoding(r) and r.request_id != self.turn
            ]
            if self.prefill_turn and not self.sliced
            else []
        )
        self.token_cap = (
            self.policy.prefill_chunk
            if self.step_decoders and self.policy.prefill_chunk > 0
            else None
        )

    def prompt_chunk_rows(
        self, request: Request, computed: int, rows: int, admission: bool = False
    ) -> int:
        """VLLM_V41_PP_TURN_CHUNKS: this step's rows for ``request`` at
        ``computed`` rows, given the ``rows`` the scheduler would take (its
        budget and every other cap already applied). Off, or a decode step:
        ``rows``. ``admission``: the request is waiting (new or resumed) and
        this would be its first step: the rows it has left now are the rows
        it begins with (an earlier try to admit it may have seen another hit).
        """
        if self.wide and rows != self.wide:
            raise RuntimeError(f"{read_half.KNOB}: {rows} rows for a step of {self.wide}")
        if not self.turn_chunks or rows <= 0:
            return rows
        left = request.num_tokens - computed
        if left <= 1:
            return rows  # a decode step (is_decoding)
        if admission:
            self.cuts.pop(request.request_id, None)
        first = None if admission else self.first_left.get(request.request_id)
        if first is None or left > first:
            # its first prompt step (an admission, or a request this table
            # has not seen read)
            first = left
            if turn_chunk_count(first, self.turn_chunks, self.short_turn):
                self.first_left[request.request_id] = first
            else:
                # the cut as before, and no part in the tail rules below
                self.first_left.pop(request.request_id, None)
        if self.wide:
            return rows
        take = min(
            rows,
            turn_chunk_rows(
                left,
                first,
                self.token_budget,
                self.turn_skip_rows,
                self.turn_chunks,
                self.short_turn,
            ),
        )
        if turn_chunk_count(first, self.turn_chunks, self.short_turn):
            # A step that is offered fewer rows than the rule's chunk (a cap
            # beside decoding requests, a sliver that joined a full chunk)
            # leaves no piece under 64 rows behind it.
            rest = left - take
            if 0 < rest < TURN_CHUNK_GRAIN <= take - (TURN_CHUNK_GRAIN - rest):
                take -= TURN_CHUNK_GRAIN - rest
        return take

    def admits_alone(self) -> bool:
        """VLLM_V41_READ_HALF: whether the step just chosen admits a waiting request and nothing limits its rows."""
        return self.turn == _WAITING and self.token_cap is None

    def wide_rows(self, request: Request, computed: int, admission: bool = False) -> int:
        """VLLM_V41_READ_HALF: the rows of ``request``'s next two or three chunks behind ``computed``, cut as ever, if one
        step may take them all; else 0. A resumed answer and prompt log-probabilities are read as ever."""
        params = request.sampling_params
        if (
            self.turn != (_WAITING if admission else request.request_id)
            or self.group
            or self.token_cap is not None
            or request.num_output_tokens != 0
            or request.num_tokens != request.num_prompt_tokens
            or (params is not None and params.prompt_logprobs is not None)
        ):
            return 0
        left = request.num_tokens - computed
        first = left if admission else max(left, self.first_left.get(request.request_id, left))
        return read_half.joined(computed, left, self._cuts_ahead(left, first))

    def _cuts_ahead(self, left: int, first: int) -> Iterator[int]:
        """The chunks prompt_chunk_rows gives, step for step, a lone request that began with ``first`` rows and has ``left``."""
        while left > 0:
            rows = min(left, self.token_budget)
            if self.turn_chunks:
                rows = turn_chunk_rows(left, first, self.token_budget, self.turn_skip_rows, self.turn_chunks, self.short_turn)
            yield rows
            left -= rows

    def take_wide(self, rows: int) -> None:
        """VLLM_V41_READ_HALF: the step just chosen takes these rows (wide_rows)."""
        if not read_half.is_step(rows):
            raise RuntimeError(f"{read_half.KNOB}: {rows} rows are not a step of several chunks")
        self.wide = rows

    def _note_cut(self, scheduled: list[str], num_tokens: int) -> None:
        """VLLM_V41_PP_TURN_CHUNKS: one log line per request that took the
        rule's cut, when its last prompt chunk is scheduled (a request under
        2,048 rows, cut as before, is not in ``first_left`` and logs nothing).
        """
        for req_id in scheduled:
            first = self.first_left.get(req_id)
            if first is None:
                continue
            cuts = self.cuts.setdefault(req_id, [])
            cuts.append(num_tokens)
            if sum(cuts) < first:
                continue
            head_end = first - min(first, self.turn_skip_rows)
            ends = [sum(cuts[: i + 1]) for i in range(len(cuts))]
            head = [c for c, end in zip(cuts, ends) if end <= head_end]
            logger.info(
                "%s request %s rows %d n %d: head %d rows in %d chunk(s), tail %s",
                TURN_CHUNKS_KNOB,
                req_id,
                first,
                turn_chunk_count(first, self.turn_chunks, self.short_turn),
                sum(head),
                len(head),
                "+".join(str(c) for c in cuts[len(head) :]),
            )
            self.cuts.pop(req_id, None)

    def _in_tail(self, request: Request) -> bool:
        """VLLM_V41_PP_TURN_CHUNKS: every row the request has left is read at
        full depth (it is in the last min(rows, skip rows) rows of its prompt)."""
        first = self.first_left.get(request.request_id)
        left = request.num_tokens - request.num_computed_tokens
        return first is not None and 1 < left <= min(first, self.turn_skip_rows)

    def _tail_begun(self, request: Request) -> bool:
        """VLLM_V41_PP_TURN_CHUNKS: a chunk of the request's tail has been
        scheduled and rows of it are left."""
        first = self.first_left.get(request.request_id)
        left = request.num_tokens - request.num_computed_tokens
        return first is not None and 1 < left < min(first, self.turn_skip_rows)

    def _long_read_phase(self, req_id: str, full: int) -> bool:
        """Only extend a single, established reader's gap between bursts.

        Near the prompt end, getting the reader into the decode rotation
        sooner saves more than avoiding another drain. Keep at least four
        full two-chunk bursts in reserve, and never delay a second reader.
        end_step runs before num_computed_tokens advances.
        """
        if len(self._step_requests) != len(self.step_decoders) + 1:
            return False
        reader = self._step_requests.get(req_id)
        if reader is None:
            return False
        remaining = reader.num_tokens - reader.num_computed_tokens - full
        if remaining < 8 * full:
            return False
        # A reader finishing on its first sample needs no decode slot.
        # Otherwise protect the overlap with its answer. Extend only if
        # even one accepted token per step can finish every incumbent
        # within the normal debt of the remaining full head chunks.
        if reader.max_tokens == 1:
            return True
        chunks = (remaining - self.turn_skip_rows) // full
        turns = chunks * self.policy.decode_turns
        for key in self.step_decoders:
            decoder = self._step_requests[key]
            if decoder.max_tokens - decoder.num_output_tokens > turns:
                return False
        return True

    def _nearby_reads(
        self, running: list[Request], waiting: tuple[Request, ...]
    ) -> bool:
        """Never wait for arrivals. Only reorder a finite set already here.

        Use actual post-hit sizes after admission. A new short turn, active
        answer, blocked reader or late request returns to ordinary priority.
        Start every tail before the first one finishes. Otherwise the next
        reader can still be held back by the first decoder's debt.
        """
        if any(self.is_decoding(r) for r in running):
            return False
        # Very short answers finish quickly enough that delaying the
        # earliest one can worsen the mean time to first token.
        if any(r.max_tokens < 64 for r in (*running, *waiting)):
            return False
        sizes = [self.first_left.get(r.request_id, 0) for r in running]
        sizes.extend(r.num_tokens - r.num_computed_tokens for r in waiting)
        shortest = min(sizes)
        if shortest < 2 * self.token_budget or (
            len(sizes) == 4 and shortest >= 16 * self.token_budget
        ):
            return False
        if max(sizes) - shortest > min(shortest // 8, self.token_budget):
            return False
        arrivals = [r.arrival_time for r in (*running, *waiting)]
        if max(arrivals) - min(arrivals) > 1.0:
            return False
        remaining = [r.num_tokens - r.num_computed_tokens for r in running]
        if waiting:
            # PP3 can already have submitted the first of three tail
            # chunks when the next arrival is observed. Do not interrupt
            # the final chunk. Longer reads have ordinary admission time.
            if shortest >= 4 * self.token_budget + self.turn_skip_rows:
                return False
            if min(remaining) * self.turn_chunks <= self.turn_skip_rows:
                return False
            remaining.extend(sizes[len(running) :])
        # Once any reader reaches the tail, at most two more full head
        # chunks per peer can pass it. Never wait for another request.
        return (
            min(remaining) > self.turn_skip_rows
            or max(remaining) - min(remaining) <= 2 * self.token_budget
        )

    def _align_reads(self, candidates: list[Request]) -> list[Request]:
        """Finish near-equal long reads together so their answers overlap.

        Largest remaining first, LRU on ties. This keeps each request's
        row cuts intact and makes all tails start before the first ends.
        Restrict to a closed set of readers. A waiter, a short turn or a
        decoder immediately restores the existing debt and priority rules.
        """
        if any(self.is_decoding(r) for r in candidates):
            return candidates
        sizes = [self.first_left.get(r.request_id, 0) for r in candidates]
        if min(sizes) < 16 * self.token_budget or max(sizes) - min(sizes) > min(
            min(sizes) // 3, 8 * self.token_budget
        ):
            return candidates
        # A fourth long prompt admitted between tails can have a similar
        # *initial* size while the other three are only two steps from
        # answering. Never restart the old alignment behind that arrival.
        if (
            self.align_bursts
            and not self.large_group
            and any(self._tail_begun(r) for r in candidates)
            and not all(self._in_tail(r) for r in candidates)
        ):
            return candidates
        return self._longest_first(candidates)

    def _fewest_first(self, candidates: list[Request]) -> list[Request]:
        """VLLM_V41_READ_FEWEST: of the requests that read only one may take the
        next chunk, the one with the fewest rows left, the older on a tie.

        Reads in turns all end together, at the time the last one must. One after
        the other the last ends when it did and the others before it, for a read
        fills both boards by itself. The shortest rest goes first, not the oldest
        prompt: so a short prompt that arrives behind a long one does not wait
        for it. Prompts that all have two chunks or less to go keep their turns.
        Writers stay candidates; what they are owed is not touched."""
        reading = [r for r in candidates if not self.is_decoding(r)]
        if len(reading) < 2:
            return candidates
        fewest = sorted(
            reading,
            key=lambda r: (r.num_tokens - r.num_computed_tokens, r.arrival_time),
        )
        if (
            fewest[-1].num_tokens - fewest[-1].num_computed_tokens
            <= 2 * self.token_budget
        ):
            return candidates  # short prompts: in turns their ends overlap
        first = fewest[0]
        if self._last_board_reads(first):
            # The last board has this prompt's last full chunk to do. Until then
            # nobody can write and the first board would stand still, for the
            # queue holds as many steps as there are boards. One chunk of the
            # next prompt fits in between; the rest of this one follows it.
            first = fewest[1]
            self.passing = first.request_id
        return [r for r in candidates if r is first or self.is_decoding(r)]

    def _last_board_reads(self, request: Request) -> bool:
        """The latest step was a chunk of this request that every layer read, and
        rows of its prompt are left (so few that one more chunk ends it)."""
        return (
            not self.turn_chunks  # which overlaps such rows by its own cut
            and request.request_id in self.in_flight
            and request.num_tokens - request.num_computed_tokens < self.read_skip_rows
        )

    @staticmethod
    def _longest_first(candidates: list[Request]) -> list[Request]:
        left = [r.num_tokens - r.num_computed_tokens for r in candidates]
        longest = max(left)
        return [
            r for r, n in zip(candidates, left, strict=True) if n == longest
        ]

    def _tail_first(
        self, candidates: list[Request]
    ) -> tuple[list[Request], bool, bool]:
        """VLLM_V41_PP_TURN_CHUNKS: while a request that can run is in its
        tail, no request that reads and is not in its tail is a candidate.
        Returns the candidates, whether a tail reads, and whether one of
        them has begun."""
        tails = [
            r for r in candidates if not self.is_decoding(r) and self._in_tail(r)
        ]
        if not tails:
            return candidates, False, False
        ids = {r.request_id for r in tails}
        return (
            [r for r in candidates if self.is_decoding(r) or r.request_id in ids],
            True,
            any(self._tail_begun(r) for r in tails),
        )

    def _hold_reads(
        self, running: list[Request], candidates: list[Request]
    ) -> list[Request]:
        """VLLM_V41_MULTI_SEQ_PROMPT_END_HOLD: this step's candidates without
        the running requests that would read a prompt chunk, while a running
        request has opening decode steps left."""
        self._step_requests = {r.request_id: r for r in running}
        for req_id in [r for r in self.opening if r not in self._step_requests]:
            del self.opening[req_id]  # finished, aborted or preempted
        self.read_held = False
        if not self.opening:
            return candidates
        # With VLLM_V41_PP_TURN_CHUNKS a request in its tail is no read to
        # hold: it is itself a few chunks from its first token.
        reads = [
            r
            for r in candidates
            if not self.is_decoding(r) and not (self.turn_chunks and self._in_tail(r))
        ]
        if not reads:
            return candidates
        if self.held_empty_steps >= max(2, self.pipeline_depth):
            # A request's step is in flight for at most pipeline_depth - 1
            # steps that schedule nothing (_prefill_held: the same count).
            # More: the request the read waits for neither runs nor has a
            # step in flight. Never stall.
            raise RuntimeError(
                f"{PROMPT_END_HOLD_KNOB}: a read is held for {sorted(self.opening)} "
                f"({self.held_empty_steps} steps scheduled nothing) and none of "
                "them runs or has a step in flight"
            )
        self.read_held = True
        for holder in sorted(set(self.opening) - self.hold_logged):
            # one line per request whose opening steps hold a read
            self.hold_logged.add(holder)
            logger.info(
                "%s request %s holds %d read(s) of other request(s); opening "
                "steps left %d",
                PROMPT_END_HOLD_KNOB,
                holder,
                len(reads),
                self.opening[holder],
            )
        held = {r.request_id for r in reads}
        return [r for r in candidates if r.request_id not in held]

    def _opening_after_step(
        self, scheduled: list[str], new_or_resumed: list[Request], num_tokens: int
    ) -> None:
        """VLLM_V41_MULTI_SEQ_PROMPT_END_HOLD: the step that ends a request's
        prompt opens its decode steps; each of its decode steps takes one."""
        if not scheduled:
            return
        if not self.prefill_turn:
            for req_id in scheduled:
                left = self.opening.get(req_id, 0) - 1
                if left > 0:
                    self.opening[req_id] = left
                else:
                    self.opening.pop(req_id, None)
            return
        (req_id,) = scheduled  # a prompt step carries one request (checked by end_step)
        request = next(
            (r for r in new_or_resumed if r.request_id == req_id),
            self._step_requests.get(req_id),
        )
        if request is None:
            raise RuntimeError(
                f"{PROMPT_END_HOLD_KNOB}: the prompt step of {req_id} is of a "
                "request that neither ran at this step's start nor was admitted in it"
            )
        # end_step runs before the scheduler advances the computed count
        if request.num_computed_tokens + num_tokens >= request.num_tokens:
            self.opening[req_id] = self.prompt_end_hold

    def _lru(self, requests: list[Request]) -> list[Request]:
        return sorted(requests, key=lambda r: self.last_step.get(r.request_id, -1))

    def _group(self, decoders: list[Request]) -> None:
        """A decode step: up to group_decode decoders (deduplicated, in the
        given order) share it when there are at least two and more decoding
        requests than pipeline_depth (else they take turns in the stages)."""
        ids = list(dict.fromkeys(r.request_id for r in decoders))
        if (
            self.group_decode > 1
            and len(ids) > 1
            and self.decoding_now > self.pipeline_depth
        ):
            self.group = tuple(ids[: self.group_decode])
            self.turn = self.group[0]
            self.last_turn_running = True

    def _choose_running(self, candidates: list[Request]) -> None:
        if candidates:
            chosen = min(candidates, key=lambda r: self.last_step.get(r.request_id, -1))
            self.turn = chosen.request_id
            self.last_turn_running = True
        else:
            self.turn = None

    def step_token_budget(self, token_budget: int) -> int:
        """This step's token budget: capped for a prefill beside decoders."""
        if self.token_cap is None:
            return token_budget
        return min(token_budget, self.token_cap)

    def skip_running(self, request: Request) -> bool:
        if self.group:
            return request.request_id not in self.group
        return self.turn != request.request_id

    def skip_waiting(self, num_scheduled: int) -> bool:
        return self.turn != _WAITING or num_scheduled > 0

    def defer_waiting(self, request: Request) -> bool:
        """This waiting request may not be admitted now (may_admit)."""
        return not may_admit(
            admission(request), self.resident, self.exclusive_waiting
        ) or self._awaits_held(request)

    def end_step(
        self,
        scheduled_req_ids: Iterable[str],
        new_or_resumed: Iterable[Request],
        current_step: int,
        num_tokens: int = 0,
    ) -> dict[str, int]:
        """After a step of ``num_tokens`` scheduled tokens: slots for newly
        admitted requests, the LRU stamps, the decode debt and the step's
        ``v41_slots`` (request id -> slot, every scheduled one)."""
        scheduled = list(scheduled_req_ids)
        new_or_resumed = list(new_or_resumed)
        if self.group:
            foreign = [r for r in scheduled if r not in self.group]
            if foreign:
                raise RuntimeError(
                    f"{KNOB}: the scheduler scheduled {foreign} outside the "
                    f"step's decode group {self.group}"
                )
        elif len(scheduled) > 1:
            raise RuntimeError(
                f"{KNOB}: the scheduler scheduled {len(scheduled)} requests in "
                "one step; V4.1 runs one request per step"
            )
        for request in new_or_resumed:
            slot = self.slots.assign(request)
            if self.slots.log_prefix:
                self.slots.log_admission(request, slot)
        if self.slots.snapshot_hits:
            for req_id in scheduled:  # one request (checked above)
                self.slots.forward(req_id, num_tokens)
        if self.turn == _WAITING and not scheduled:
            self.waiting_backoff = True
        if self.prompt_end_hold and not self.sliced:
            self._opening_after_step(scheduled, new_or_resumed, num_tokens)
        if scheduled:
            self.in_flight = frozenset(scheduled)
            self.held_empty_steps = 0
            if self.prefill_turn:
                if self.turn_chunks:
                    self._note_cut(scheduled, num_tokens)
                if scheduled[0] != self.passing:
                    self.prefill_run += 1
                full = self.token_cap or self.token_budget
                debt = Fraction(self.policy.decode_turns * num_tokens, full)
                for decoder in self.step_decoders:
                    self.owed[decoder] = self.owed.get(decoder, 0) + debt
                    if (
                        self.decode_phase
                        and self.prefill_run == 2
                        and num_tokens == full
                        and self.owed[decoder] >= 2 * self.policy.decode_turns
                        and self._long_read_phase(scheduled[0], full)
                    ):
                        # Avoid draining PP3 for another large read every 32
                        # rounds. Reuse the bounded protection against ongoing
                        # reads only. Raising the admission debt too would
                        # block new short turns. The normal opening countdown,
                        # finish, abort and preemption paths own the lifetime.
                        self.opening[decoder] = max(
                            self.opening.get(decoder, 0), self.decode_phase
                        )
            else:
                self.prefill_run = 0
                for req_id in scheduled:
                    if req_id in self.owed:
                        self.owed[req_id] = max(Fraction(0), self.owed[req_id] - 1)
        elif self.holding_prefill or self.read_held:
            self.held_empty_steps += 1
        else:
            self.held_empty_steps = 0
        slots = {}
        for req_id in scheduled:
            slot = self.slots.slot_of(req_id)
            if slot is None:
                raise RuntimeError(f"{KNOB}: scheduled request {req_id} has no slot")
            slots[req_id] = slot
            self.last_step[req_id] = current_step
        return slots

    def forget(self, req_id: str) -> None:
        self.large_group.discard(req_id)
        self.last_step.pop(req_id, None)
        self.owed.pop(req_id, None)
        self.opening.pop(req_id, None)
        self.first_left.pop(req_id, None)
        self.cuts.pop(req_id, None)
        self.hold_logged.discard(req_id)

    @staticmethod
    def held_record(
        previous: set[str], scheduled: Iterable[str], running_ids: set[str]
    ) -> None:
        """The runner holds every running request it has seen (in its batch
        or parked); a preempted or finished request leaves the record, so a
        resumed request is never treated as held. Updates ``previous``."""
        previous.update(scheduled)
        previous.intersection_update(running_ids)
