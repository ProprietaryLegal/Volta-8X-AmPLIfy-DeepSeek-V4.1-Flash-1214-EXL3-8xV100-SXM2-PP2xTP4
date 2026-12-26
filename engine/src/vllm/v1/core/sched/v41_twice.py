# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_TWICE=<folder of an add-on>: who thinks twice, and when.

The add-on runs some layers a second time (``vllm/models/deepseek_v41/think_twice.py``).
This file is the scheduler's part and knows no layer and no board. It is the one owner of
three facts:

* the DEFAULT for requests that say nothing: off, until ``think-twice on|off`` changes it on
  the running server (the route ``/v41/think-twice``). VLLM_V41_TWICE_SAID=<file> keeps the
  last word over a restart; without it a server starts with off;
* each request's own word, ``think_twice: true|false``, which wins over the default. It is
  settled once, when the request arrives: a later change of the default never turns a
  request that is already running;
* whether a request THINKS now: the last mark in its text so far is ``<think>``, not
  ``</think>``, a user mark or the end of a text. Only a round that writes while thinking is
  run twice. A prompt is not, but for its last rows with VLLM_V41_TWICE_READS=<rows>, where
  the text it ends is a thought.

A round checks drafts too, and one of them may be ``</think>``. The host cannot know that
before the round, so the workers look at the round's rows on the card themselves; the word
from here may come one round late and changes no text.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

KNOB = "VLLM_V41_TWICE"
ARG = "think_twice"
THINK, THINK_END = 128821, 128822  # <think> and </think> of DeepSeek-V4.1
USER, TEXT_END = 128803, 1
ROUND = 6  # a token and five guesses
READS = (128, 2048)  # VLLM_V41_TWICE_READS: a window at least; 82 KB of card memory a row and state
AS_ROUND = 2  # a test's word: this text thinks, and a last piece of its prompt no longer than a round is run as one
THINKING_ENDS = (THINK_END, USER, TEXT_END)  # each ends thinking, its own row included
_MARKS = frozenset((THINK, *THINKING_ENDS))


class _Request(Protocol):
    """What this file reads of a request (vllm/v1/request.py)."""

    v41_think: Thinking | None
    num_computed_tokens: int
    num_prompt_tokens: int
    sampling_params: Any

    @property
    def all_token_ids(self) -> Sequence[int]: ...


def reads(rows: int) -> int:
    """VLLM_V41_TWICE_READS, checked: 0, or how many of a prompt's last rows are read through every pass."""
    if rows and not READS[0] <= rows <= READS[1]:
        raise ValueError(f"{KNOB}_READS: 0 or {READS[0]} to {READS[1]}, got {rows}")
    return rows


def asked(extra_args: Mapping[str, Any] | None) -> bool | None:
    """The request's own word, None if it says nothing. ``vllm_xargs`` carries no booleans,
    so its 0 and 1 count as well, and AS_ROUND, for tests; everything else is refused."""
    if not extra_args or ARG not in extra_args:
        return None
    value = extra_args[ARG]
    if value is True or value is False:
        return value
    if type(value) is int and value in (0, 1, AS_ROUND):
        return value > 0
    raise ValueError(f"{ARG} must be true or false, got {value!r}")


def check(extra_args: Mapping[str, Any] | None, folder: str) -> None:
    """At the web server's door: a request that asks for it on a server that has no add-on
    is refused, never answered as if it had taken effect."""
    if asked(extra_args) and not folder:
        raise ValueError(f"{ARG}: this server has no add-on loaded ({KNOB} is not set)")


class Thinking:
    """One request that thinks twice: whether its text so far stands inside its thinking."""

    __slots__ = ("as_round", "inside", "seen")

    def __init__(self, tokens: Sequence[int], as_round: bool = False) -> None:
        self.seen = len(tokens)
        self.as_round = as_round
        self.inside = as_round
        for i in range(self.seen - 1, -1, -1):
            if tokens[i] in _MARKS:
                self.inside = tokens[i] == THINK
                break

    def look(self, tokens: Sequence[int]) -> bool:
        for i in range(self.seen, len(tokens)):
            if tokens[i] in _MARKS:
                self.inside = tokens[i] == THINK
        self.seen = len(tokens)
        return self.inside


class ThinkTwice:
    """The scheduler's switch. One object per server, made only with the add-on loaded."""

    def __init__(self, folder: str, said: str = "", read_rows: int = 0) -> None:
        """``said``: the file that holds the last "on" or "off"; none yet is off."""
        self.folder = folder
        self.read_rows = reads(read_rows)
        self.said = Path(said) if said else None
        self.default = False
        if self.said is not None and self.said.exists():
            word = self.said.read_text().strip()
            if word not in ("on", "off"):
                raise ValueError(f"{KNOB}_SAID: {said} says {word!r}, not on or off")
            self.default = word == "on"
        self.requests = {True: 0, False: 0}

    def add(self, request: _Request) -> None:
        """When a request arrives: settle its on or off for good."""
        word = asked(request.sampling_params.extra_args) if request.sampling_params else False
        on = self.default if word is None else word
        self.requests[on] += 1
        if on:
            assert request.sampling_params is not None
            as_round = (request.sampling_params.extra_args or {}).get(ARG) == AS_ROUND
            request.v41_think = Thinking(request.all_token_ids, as_round)
        else:
            request.v41_think = None

    def step(self, requests: Mapping[str, _Request], rows: Mapping[str, int]) -> frozenset[str]:
        """The requests of a step whose round is run twice. Called before the step's rows are
        counted as computed: a request that still reads its prompt has less than its prompt."""
        twice = []
        for req_id, count in rows.items():
            request = requests[req_id]
            if request.v41_think is None or count <= 0:
                continue
            start, text = request.num_computed_tokens, request.all_token_ids
            # A prompt, or text that is read again: the scheduler's own rule (its ``prefill_end``). A chat stopped while it thinks
            # reads its answer again in pieces, and one of them may be just as long as a round.
            if start < max(request.num_prompt_tokens, len(text) - 1):
                last = self.read_rows and start + count > len(text) - self.read_rows
                if not last and not (count <= ROUND and request.v41_think.as_round):
                    continue
            if request.v41_think.look(text):
                twice.append(req_id)
        return frozenset(twice)

    def admin(self, action: str) -> dict[str, Any]:
        if action in ("on", "off"):
            if self.said is not None:  # first the file: a word that cannot be kept is not taken
                self.said.write_text(action + "\n")
            self.default = action == "on"
        elif action != "status":
            raise ValueError(f"think twice: unknown action {action!r}")
        return {
            "add_on": self.folder,
            "default": "on" if self.default else "off",
            "kept": self.said is not None,
            "requests_on": self.requests[True],
            "requests_off": self.requests[False],
        }
