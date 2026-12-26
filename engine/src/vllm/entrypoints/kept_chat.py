# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_KEPT_CHAT: a chat's next request pays for its new messages only.

Every turn of a grown chat sends the whole chat again, and the web server reads, checks, converts, parses and renders
every old message again before it reaches the new one. With the switch it keeps, for the last CHATS bodies, what each
of these steps made of each message:

  loads        json.loads of a body of /v1/messages. A message whose bytes stand where an earlier body had them, behind
               the same messages, comes back as the very same object;
  made / keep  a step finds what it made of an object by the object's identity and does only the rest.

Why this is exact: a JSON object ends at its own closing brace, so equal bytes at a message's place are that message; and
a message found again stands behind the same messages as before, so whatever a step made of it, it would make again.
Everything out of the ordinary (a body of another form, a message that is refused, an image) goes the whole way as with
the switch off, so refusals keep their words. Nothing is kept that does not belong to one of the last CHATS bodies.

Used on the web server's event loop only. The rendered text has its own keeper (third_party/deepseek_v41/
encoding_1214_kept.py), which knows the conversation's entries by the same identity.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from json.decoder import scanstring
from typing import Any

from pydantic import ValidationError

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

KNOB = "VLLM_V41_KEPT_CHAT"
ON = envs.VLLM_V41_KEPT_CHAT  # read once, at import
CHATS = 8  # as many as the token cache keeps (prefix_token_cache.ENTRIES)

_KEY = b'"messages"'
_COLON, _COMMA, _OPEN, _CLOSE = b":,[]"
_space = re.compile(r"[ \t\n\r]*").match
_space_in_bytes = re.compile(rb"[ \t\n\r]*").match
_value = json.JSONDecoder().raw_decode


class _Part:
    """One message of a kept body: its bytes, its object, and the ids of all objects that were made of it."""

    __slots__ = ("raw", "message", "chats", "held")

    def __init__(self, raw: bytes, message: dict):
        self.raw, self.message = raw, message
        self.chats = 0  # kept bodies that hold it
        self.held: list[int] = []


class _Link:
    """An object that one step handed to the next, and what the next made of it (None: nothing yet)."""

    __slots__ = ("source", "part", "made")

    def __init__(self, source: Any, part: _Part):
        self.source, self.part, self.made = source, part, None  # holding the source keeps its id its own


def _member(text: str, at: int, body: dict[str, Any]) -> int:
    """Reads one `"key": value` at text[at] into body; the next place that is no space."""
    if text[at] != '"':
        raise ValueError(f"no key at {at}")
    key, at = scanstring(text, at + 1, True)
    at = _space(text, at).end()
    if text[at] != ":":
        raise ValueError(f"no value at {at}")
    body[key], at = _value(text, _space(text, at + 1).end())
    return _space(text, at).end()


def _skip(raw: bytes, at: int) -> int:
    return at if raw[at] > 32 else _space_in_bytes(raw, at).end()


class KeptChats:
    def __init__(self, chats: int = CHATS):
        self._most = chats
        self._chats: list[list[_Part]] = []  # newest first
        self._links: dict[int, _Link] = {}

    # ---- the body

    def loads(self, raw: bytes) -> Any:
        """json.loads(raw)."""
        try:
            return self._read(raw)
        except (ValueError, IndexError, StopIteration):
            return json.loads(raw)  # not the usual form, or refused: the whole reader decides, and words the refusal

    def _read(self, raw: bytes) -> dict[str, Any]:
        key = raw.find(_KEY)
        if key < 0 or raw[:1] != b"{":
            raise ValueError("no object with messages")
        # The members before the messages. If the find met the word inside a text, the text is cut open here and this fails.
        head = raw[:key].decode("utf-8", "surrogatepass")
        body: dict[str, Any] = {}
        at = _space(head, 1).end()
        while at < len(head):
            at = _member(head, at, body)
            if head[at] != ",":
                raise ValueError(f"no comma at {at}")
            at = _space(head, at + 1).end()
        at = _skip(raw, key + len(_KEY))
        if raw[at] != _COLON:
            raise ValueError(f"no value at {at}")
        at = _skip(raw, at + 1)
        if raw[at] != _OPEN:
            raise ValueError(f"no list at {at}")
        first = _skip(raw, at + 1)

        count, at, ended, known = 0, first, False, None
        for chat in self._chats:
            n, place, end = self._walk(raw, first, chat)
            if place > at:
                count, at, ended, known = n, place, end, chat
        parts = known[:count] if known is not None else []
        if parts:
            logger.info_once("%s=1 ran: a chat went on from %d kept messages", KNOB, count, scope="process", key=KNOB)

        text = raw[at:].decode("utf-8", "surrogatepass")
        at = 0
        while not ended:
            if text[at] != "{":
                raise ValueError(f"no message at {at}")
            message, end = _value(text, at)
            parts.append(_Part(text[at:end].encode("utf-8", "surrogatepass"), message))
            at = _space(text, end).end()
            ended = text[at] == "]"
            if not ended and text[at] != ",":
                raise ValueError(f"no comma at {at}")
            at = _space(text, at + 1).end()
        body["messages"] = [part.message for part in parts]
        at = _space(text, at).end()
        while text[at] == ",":
            at = _member(text, _space(text, at + 1).end(), body)
        if text[at] != "}" or _space(text, at + 1).end() != len(text):
            raise ValueError(f"no end at {at}")

        self._take(parts, known if 2 * count >= len(known or ()) else None)
        return body

    @staticmethod
    def _walk(raw: bytes, at: int, chat: list[_Part]) -> tuple[int, int, bool]:
        """(messages of chat that stand in raw from at on, the place behind them, was that the end of the list)."""
        n = 0
        for part in chat:
            if not raw.startswith(part.raw, at):
                break
            n += 1
            at = _skip(raw, at + len(part.raw))
            mark = raw[at]
            if mark != _COMMA and mark != _CLOSE:
                raise ValueError(f"no comma at {at}")
            at = _skip(raw, at + 1)
            if mark == _CLOSE:
                return n, at, True
        return n, at, False

    def _take(self, parts: list[_Part], continued: list[_Part] | None) -> None:
        """Keeps a body's messages, in place of the body it continues; the oldest beyond the limit goes."""
        for part in parts:
            if not part.chats:
                self._hold(part.message, part)
            part.chats += 1
        gone = [chat for chat in self._chats if chat is continued]
        self._chats = [parts] + [chat for chat in self._chats if chat is not continued]
        gone += self._chats[self._most :]
        del self._chats[self._most :]
        for chat in gone:
            for part in chat:
                part.chats -= 1
                if not part.chats:
                    for held in part.held:
                        self._links.pop(held, None)

    # ---- the steps

    def _hold(self, item: Any, part: _Part) -> None:
        self._links[id(item)] = _Link(item, part)
        part.held.append(id(item))

    def made(self, source: Any) -> Any:
        """What the step that takes source made of it before, or None."""
        link = self._links.get(id(source))
        return None if link is None else link.made

    def keep(self, source: Any, made: Any, *handed_on: Any) -> None:
        """A step made `made` of source; handed_on: the objects in it that the next step will ask for. Nothing is kept of
        a source that does not come from a kept body."""
        link = self._links.get(id(source))
        if link is not None:
            link.made = made
            for item in handed_on:
                self._hold(item, link.part)

    def check(self, value: Any, handler: Callable[[Any], Any], finish: Callable[[Any], None] | None = None) -> Any:
        """Pydantic's check of a list of messages (a wrap validator): the known ones are taken over, the rest goes through
        handler together. finish: what is still to be done to a checked message before it can be kept."""
        if type(value) is not list:
            return handler(value)
        out = [self.made(item) for item in value]
        fresh = [item for item, known in zip(value, out) if known is None]
        if len(fresh) == len(value) and not any(id(item) in self._links for item in value):
            return handler(value)
        try:
            checked = handler(fresh) if fresh else []
            if finish is not None:
                for message in checked:
                    finish(message)
        except ValidationError:
            return handler(value)  # the refusal names the message's place in the whole list
        at = iter(checked)
        for i, known in enumerate(out):
            if known is None:
                out[i] = known = next(at)
                self.keep(value[i], known, known)
        return out


KEPT = KeptChats()
