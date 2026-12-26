# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_KEPT_CHAT: encoding_1214_lean.encode_messages of a chat that goes on from a kept one renders its end only.

THE RULE. With tools given, nothing that comes later changes the text of an earlier message: thinking is never dropped
(encode_messages drops it without tools alone). An assistant message is never merged with a neighbour. So the prompt can
be cut in front of any assistant message, and also at its own end, which is written as if an assistant came next:

    text(messages) == text(messages[:cut]) + text of messages[cut:]

What the second part has to know of the first is one thing: the last tool calls before the cut, whose order the results
behind it may still have to take. A kept prompt serves a new one if tools, mode and effort are the same and the entries
before the cut are the same: the same objects (entrypoints/kept_chat.py hands them on), or messages of plain texts with
equal texts (the front system message is made anew for every request; the last message comes back without its cache mark).

Chats without tools, with tasks, reminders or roles of their own are not served: the lean encoder renders them whole.
The control spans of the kept part are the kept prompt's, those of the new part are moved by the cut.
"""

import json
import threading
from bisect import bisect_right
from collections.abc import Callable
from typing import Any, NamedTuple

from . import encoding_1214 as ref
from . import encoding_1214_lean as lean

_Prompt = ref._Prompt
_ROLES = frozenset(("system", "user", "assistant", "tool"))
CHATS = 8  # as many as the token cache keeps (renderers/prefix_token_cache.py, ENTRIES)


class _Cut(NamedTuple):
    at: int  # entries before it
    chars: int
    spans: int
    calls: list | None  # the last tool calls before it


class _Kept(NamedTuple):
    entries: list[dict[str, Any]]
    tools: str
    mode: tuple
    prompt: _Prompt
    cuts: list[_Cut]  # one before every assistant message, one at the end


def _served(entry: dict[str, Any]) -> bool:
    return entry.get("role") in _ROLES and not (entry.keys() & {"task", "tools", "response_format", "wo_eos"})


def _same(new: dict[str, Any], old: dict[str, Any]) -> bool:
    """Equality of dicts takes 1, 1.0 and True for the same; a message whose values are texts has none of them."""
    return new is old or (new == old and all(type(value) is str for value in new.values()))


def _render(messages: list[dict[str, Any]], first: int, thinking_mode: str, effort: Any) -> tuple[list[str], list[int]]:
    """encode_messages' pieces of messages[first:], and how many of them stand before each assistant message and in all."""
    for message in messages[first:]:
        ref._validate_no_image_sp_tokens(message)
    full = ref.sort_tool_results_by_call_order(lean._merge_tool_messages(messages))
    lean._process_in_place(full)
    out: list[str] = [] if first else [ref._special(ref.bos_token)]
    before = []
    for index in range(first, len(full)):
        if full[index]["role"] == "assistant":
            before.append(len(out))
        lean._message_pieces(index, full, -1, thinking_mode == "thinking", False, effort, out)
    before.append(len(out))
    return out, before


def _join(out: list[str], before: list[int]) -> tuple[str, list[tuple[int, int]], list[tuple[int, int]]]:
    """The text, its control spans, and (characters, spans) in front of each piece named in before."""
    spans: list[tuple[int, int]] = []
    places = []
    chars, wanted = 0, 0
    for number, piece in enumerate(out):
        while before[wanted] == number:
            places.append((chars, len(spans)))
            wanted += 1
        if isinstance(piece, _Prompt):
            spans.extend((start + chars, end + chars) for start, end in piece.special_spans)
        chars += len(piece)
    places += [(chars, len(spans))] * (len(before) - wanted)
    return "".join(out), spans, places


class KeptTexts:
    def __init__(self, chats: int = CHATS):
        self._most = chats
        self._kept: list[_Kept] = []  # newest first
        self._lock = threading.Lock()  # the renderer may have several threads

    def _find(self, entries: list, tools: str, mode: tuple) -> tuple[_Kept, int] | None:
        """The kept prompt and its cut that leave the least to render."""
        best = None
        for kept in self._kept:
            if kept.mode != mode or kept.tools != tools:
                continue
            n = 0
            for new, old in zip(entries, kept.entries):
                if not _same(new, old):
                    break
                n += 1
            i = bisect_right(kept.cuts, n, key=lambda cut: cut.at) - 1
            if i >= 0 and kept.cuts[i].at == n < len(entries) and entries[n].get("role") != "assistant":
                i -= 1  # the kept prompt had an assistant message, or its end, where this one goes on differently
            if i >= 0 and (best is None or kept.cuts[i].at > best[0].cuts[best[1]].at):
                best = kept, i
        return best

    def encode(
        self, entries: list[dict[str, Any]], tools: list[dict[str, Any]], thinking_mode: str, effort: Any,
        check: Callable[[dict[str, Any]], None],
    ) -> _Prompt:
        """encode_messages([{"role": "system", "tools": tools}, *entries], thinking_mode, reasoning_effort=effort), after
        check(entry) of every entry that was not checked before."""
        head = {"role": "system", "tools": tools}
        key, mode = json.dumps(tools), (thinking_mode, type(effort), effort)
        with self._lock:
            found = self._find(entries, key, mode)
        base, cut = (found[0], found[0].cuts[found[1]]) if found else (None, _Cut(0, 0, 0, None))
        new = entries[cut.at :]
        for entry in new:
            check(entry)
        if not all(map(_served, new)):
            return lean.encode_messages([head, *entries], thinking_mode, reasoning_effort=effort)
        if base is None:
            out, before = _render([head, *new], 0, thinking_mode, effort)
        else:
            before_it = {"role": "assistant", "tool_calls": cut.calls} if cut.calls else {"role": "assistant"}
            out, before = _render([before_it, *new], 1, thinking_mode, effort)
        text, spans, places = _join(out, before)
        starts = [cut.at + i for i, entry in enumerate(new) if entry["role"] == "assistant"] + [len(entries)]
        assert len(starts) == len(places), "an assistant message was merged"
        if base is not None:
            shift = cut.chars
            text = base.prompt[:shift] + text
            spans = [*base.prompt.special_spans[: cut.spans], *((start + shift, end + shift) for start, end in spans)]
        prompt = _Prompt(text, tuple(spans))
        cuts, calls = base.cuts[: found[1]] if base is not None else [], cut.calls
        for at, (chars, n) in zip(starts, places):
            cuts.append(_Cut(at, cut.chars + chars, cut.spans + n, calls))
            calls = (at < len(entries) and entries[at].get("tool_calls")) or calls
        with self._lock:
            if base is not None:
                prompt.goes_on_from = (base.prompt, cut.chars, cut.spans)  # for the token cache (span_token_cache.py)
                base.prompt.goes_on_from = None  # no chain of old prompts
                if 2 * found[1] >= len(base.cuts) - 1:
                    self._kept = [kept for kept in self._kept if kept is not base]
            self._kept.insert(0, _Kept(entries, key, mode, prompt, cuts))
            del self._kept[self._most :]
        return prompt


KEPT = KeptTexts()
