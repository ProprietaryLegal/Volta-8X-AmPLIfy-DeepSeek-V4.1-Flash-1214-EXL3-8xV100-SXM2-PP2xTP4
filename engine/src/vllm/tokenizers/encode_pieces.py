# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ENCODE_THREADS: a long text of a DeepSeek-V4.1-Flash-1214 chat is encoded in pieces, by several threads.

A chat's first read of 130,000 tokens spent about 0.6 s in the tokenizer, on one thread, before its first chunk could start.
The same ids come from its pieces, encoded side by side, when no piece of the tokenizer's own splitting lies across a cut:

THE RULE. A cut lies behind a line break that a letter A to Z or a to z follows. This tokenizer has no normalizer. Its first two
splits isolate digits and CJK characters: neither stands on either side of the cut. Its third is one regular expression, found from
left to right. The match that takes the line break ends with it: it is the one of punctuation with line breaks behind it, or of white
space up to its last line break, which stands before the two for other white space. The next match starts at the letter, whatever came
before, because the expression never looks back; it looks ahead only behind white space that holds no line break. What is left is
encoded by itself (byte-level BPE without dropout), split by split. ``PieceEncoder`` refuses a tokenizer with any other rules.

The offsets of the tokens in the text, which nobody reads here, are not computed either (``encode_batch_fast``): that alone takes
a third of the time of a short text.

``N`` > 0: that many threads. 0: off.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Final

from vllm.logger import init_logger

logger = init_logger(__name__)

SWITCH: Final = "VLLM_V41_ENCODE_THREADS"
PIECE: Final = 16_000  # characters; a thread takes 8 ms for them
CUT: Final = re.compile(r"\n(?=[A-Za-z])")

NORMALIZER: Final = {"type": "Sequence", "normalizers": []}
SPLITS: Final = (
    "\\p{N}{1,3}",
    "[一-龥\u3040-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
)
PRE_TOKENIZER: Final = {
    "type": "Sequence",
    "pretokenizers": [
        *({"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": False} for r in SPLITS),
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}


def pieces(text: str, size: int = PIECE) -> list[str]:
    """The text in order, cut by the rule at the first place behind every ``size`` characters that allows it."""
    out: list[str] = []
    at = 0
    while len(text) - at > 2 * size:
        found = CUT.search(text, at + size)
        if found is None:
            break
        out.append(text[at : found.end()])
        at = found.end()
    out.append(text[at:])
    return out


def check_rules(tokenizer: Any) -> None:
    rules = json.loads(tokenizer.to_str())
    model = rules["model"]
    known = (
        rules["normalizer"] == NORMALIZER
        and rules["pre_tokenizer"] == PRE_TOKENIZER
        and model["type"] == "BPE"
        and model["dropout"] is None
        and not rules["added_tokens"]
        and rules["truncation"] is None
        and rules["padding"] is None
    )
    if not known:
        raise RuntimeError(f"{SWITCH}: the cut rule is proven for DeepSeek-V4.1-Flash-1214's plain-text tokenizer, not for this one")


class PieceEncoder:
    """ids(text) == tokenizer.encode(text, add_special_tokens=False).ids"""

    def __init__(self, tokenizer: Any, threads: int) -> None:
        if threads < 1:
            raise ValueError(f"{SWITCH}: {threads} threads")
        check_rules(tokenizer)
        self._tokenizer = tokenizer
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="encode")

    def _one(self, piece: str) -> list[int]:
        return self._tokenizer.encode_batch_fast([piece], add_special_tokens=False)[0].ids

    def ids(self, text: str) -> list[int]:
        parts = pieces(text)
        if len(parts) == 1:
            return self._one(text)
        logger.info_once("%s ran: a text in %d pieces", SWITCH, len(parts), scope="process", key=SWITCH)
        out: list[int] = []
        for ids in self._pool.map(self._one, parts):
            out.extend(ids)
        return out
