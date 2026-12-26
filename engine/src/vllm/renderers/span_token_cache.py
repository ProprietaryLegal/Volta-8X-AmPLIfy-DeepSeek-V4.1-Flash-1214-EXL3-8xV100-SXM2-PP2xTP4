# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_PREFIX_TOKEN_CACHE under VLLM_V41_ENCODING_1214: the prefix token cache for 1214 prompts.

The other cache (prefix_token_cache.py) cuts at every added-token SPELLING it finds in the text, because under the 1017
encoding every spelling is a control id. Under 1214 that premise is false: a spelling in user text or a tool result
is plain text. A 1214 prompt (tokenizers/deepseek_v41.py, Prompt1214) carries the spans of the control tokens the
template wrote, and encoding_1214.tokenize_prompt encodes the plain text between two spans with a tokenizer that has
no added tokens, each piece alone, then puts the control id at each span. So:

THE RULE. A cut at span j of a cached prompt (start c, end e, control id at token index t) is usable for a new
prompt only if (1) the two texts are equal up to e, and (2) the two span lists are equal up to and including span j.
Then every piece before c is the same text between the same spans in both, so its ids are the same, and
ids(new) == ids(old)[:t] + tokenize_prompt(new[c:] with the new spans from j on, shifted by c).
Equal text alone is not enough: the same characters can be a span in one prompt and plain text in the other.

Served as the other cache serves (prefix_token_cache.served_max_length): calls that add no special tokens, with
truncation / max_length only; a hit whose joined ids exceed max_length, and every miss, runs today's call
(tokenizer.encode of the intact prompt). Entries, replacement of a continued chain, MIN_REUSE and the lock are that
cache's (ENTRIES, MIN_REUSE). One cache per tokenizer object.
"""

from __future__ import annotations

import atexit
import sys
import threading
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable

from vllm.logger import init_logger
from vllm.v1.token_i32 import FixedIds, TokenIds, as_i32
from vllm.v1.token_i32 import enabled as token_i32_enabled
from vllm.v1.token_i32 import once as token_ids_once

from .prefix_token_cache import (
    ENTRIES, KNOB, MIN_REUSE, _PREFIX_RAM, common_prefix_len, copy_ids, store_ids,
)

logger = init_logger(__name__)


class _Entry:
    __slots__ = ("text", "spans", "ends", "ids", "marks", "i32")

    def __init__(self, text: str, spans: tuple, ids: list[int], marks: list[int]):
        self.text = text            # immutable text, separate span snapshot
        self.spans = spans          # ((start, end), ...) of the template's control tokens
        self.ends = [e for _, e in spans]
        # VLLM_V41_IDS_ONCE: the list itself, which nobody may change; else a copy of it.
        self.ids = ids if isinstance(ids, FixedIds) else store_ids(ids)
        self.i32 = as_i32(ids) if token_i32_enabled() else None  # the ids once more, as one array
        self.marks = marks          # token index of each span's control id


class SpanTokenCache:
    def __init__(self, encode_with_marks: Callable, prompt_type: type, entries: int = ENTRIES):
        self._encode = encode_with_marks      # (prompt) -> (ids, marks); tokenizers.deepseek_v41.encode_1214_with_marks
        self._prompt_type = prompt_type       # Prompt1214
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._max = entries
        self._next = 0
        self._lock = threading.Lock()
        self.stats = {"hits": 0, "misses": 0, "tokens_reused": 0, "tokens_encoded": 0, "evictions": 0,
                      "different": 0}

    def _continued(self, text: str, spans: tuple, goes_on_from: tuple | None):
        """_best for a prompt that was rendered on from a kept one (VLLM_V41_KEPT_CHAT, encoding_1214_kept.py): (that prompt,
        the characters and the spans taken over from it). They are equal without a look, so only what follows is compared."""
        if goes_on_from is None:
            return None
        old, chars, count = goes_on_from
        for key, e in self._entries.items():
            if e.text is old:
                n = chars + common_prefix_len(text[chars:], e.text[chars:])
                m = count + common_prefix_len(spans[count:], e.spans[count:])
                j = bisect_right(e.ends, n, 0, m) - 1
                if j >= 0 and e.marks[j] >= MIN_REUSE:
                    return key, e, j, j == len(e.spans) - 1
        return None

    def _best(self, text: str, spans: tuple):
        """(key, entry, span index j, continues) of the usable cut reusing the most ids, or None."""
        best = None
        for key, e in self._entries.items():
            n = common_prefix_len(text, e.text)
            m = common_prefix_len(spans, e.spans)          # spans equal in both, from the first on
            j = bisect_right(e.ends, n, 0, m) - 1          # the last of those spans whose end lies in equal text
            if j < 0:
                continue
            t = e.marks[j]
            if t < MIN_REUSE:
                continue
            if best is None or t > best[1].marks[best[2]]:
                best = (key, e, j, j == len(e.spans) - 1)
        return best

    def _add(self, text: str, spans: tuple, ids: list[int], marks: list[int]) -> int:
        key = self._next
        self._entries[key] = _Entry(text, spans, ids, marks)
        self._next += 1
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)
            self.stats["evictions"] += 1
        return key

    def tokenize(self, prompt, full_call: Callable[[], list[int]], max_length: int | None):
        """(ids, ids reused, stored entry key) for an intact 1214 prompt."""
        if not isinstance(prompt, self._prompt_type):
            raise TypeError(f"{KNOB}: the 1214 cache needs the intact prompt from the 1214 encoder")
        # The checkpoint's exact str subclass has immutable characters.
        # Keep a separate span tuple even if a caller rebinds special_spans.
        text = prompt if _PREFIX_RAM and type(prompt) is self._prompt_type else str(prompt)
        spans = tuple(prompt.special_spans)
        goes_on_from = getattr(prompt, "goes_on_from", None)
        if goes_on_from is not None:
            prompt.goes_on_from = None  # the old prompt is not held any longer than the cache holds it
        with self._lock:
            found = self._continued(text, spans, goes_on_from) or self._best(text, spans)
            if found is not None:
                key, e, j, continues = found
                c, t = e.spans[j][0], e.marks[j]
                head = None if e.i32 is not None else copy_ids(e.ids, t)
                old = e.ids  # one name in each thread that found this entry
                head_marks = e.marks[:j]
        if found is not None:
            tail = self._prompt_type(text[c:], tuple((s - c, x - c) for s, x in spans[j:]))
            tail_ids, tail_marks = self._encode(tail)
            if isinstance(old, FixedIds):  # VLLM_V41_IDS_ONCE
                logger.info_once("VLLM_V41_IDS_ONCE=1 ran: a chat's ids went on in the list of its last request", scope="process", key="VLLM_V41_IDS_ONCE")
                if continues and (max_length is None or t + len(tail_ids) <= max_length):
                    with self._lock:
                        if self._entries.get(key) is e:  # the entry goes, as below; its list may go on as the new one
                            del self._entries[key]
                            e.ids = None
                # Held by this name alone (the 2: the name and the question): the request it was made for is over.
                ids = old.grow(t, tail_ids) if sys.getrefcount(old) == 2 else FixedIds.grown(old, t, tail_ids)
            elif head is None:  # VLLM_V41_TOKEN_I32
                ids = TokenIds.join(tuple(old), e.i32, t, tail_ids)
            elif _PREFIX_RAM:
                head.extend(tail_ids)
                ids = head
            else:
                ids = head + tail_ids
            if max_length is None or len(ids) <= max_length:
                marks = head_marks + [t + k for k in tail_marks]
                with self._lock:
                    if continues and key in self._entries:
                        del self._entries[key]   # this chain's next prompt replaces the entry it continued
                    new = self._add(text, spans, ids, marks)
                    self.stats["hits"] += 1
                    self.stats["tokens_reused"] += t
                    self.stats["tokens_encoded"] += len(ids) - t
                return ids, t, new
        ids, marks = self._encode(prompt)
        if token_i32_enabled():
            ids = (FixedIds if token_ids_once() else TokenIds)(ids, as_i32(ids))
        if max_length is not None and len(ids) > max_length:
            # today's call with its own truncation; not stored (the result is not this prompt's ids)
            ids = list(full_call())
            with self._lock:
                self.stats["misses"] += 1
                self.stats["tokens_encoded"] += len(ids)
            return ids, 0, None
        with self._lock:
            new = self._add(text, spans, ids, marks)
            self.stats["misses"] += 1
            self.stats["tokens_encoded"] += len(ids)
        return ids, 0, new

    def drop(self, key: int | None) -> None:
        with self._lock:
            if key is not None:
                self._entries.pop(key, None)
            self.stats["different"] += 1

    def summary(self) -> str:
        with self._lock:
            s = dict(self.stats)
        return (f"{KNOB} (1214 spans) summary: hits {s['hits']}, misses {s['misses']}, ids reused "
                f"{s['tokens_reused']}, ids tokenized {s['tokens_encoded']}, evictions {s['evictions']}, "
                f"different {s['different']}")


_CACHES: dict[int, SpanTokenCache] = {}
_CACHES_LOCK = threading.Lock()


def cache_for(tokenizer) -> SpanTokenCache:
    from vllm.tokenizers.deepseek_v41 import Prompt1214, encode_1214_with_marks

    with _CACHES_LOCK:
        key = id(tokenizer)
        if key not in _CACHES:
            cache = SpanTokenCache(lambda p: encode_1214_with_marks(p, tokenizer), Prompt1214)
            _CACHES[key] = cache
            atexit.register(lambda c=cache: logger.info("%s", c.summary()))
        return _CACHES[key]
