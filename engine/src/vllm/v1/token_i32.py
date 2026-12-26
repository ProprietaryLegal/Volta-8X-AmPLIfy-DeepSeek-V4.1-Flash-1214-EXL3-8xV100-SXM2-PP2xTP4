# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_TOKEN_I32: a prompt's token ids travel as one int32 array.

Every turn of a grown chat carries its whole prompt again. As Python lists, 130,000 ids are decoded, hashed, compared,
copied and pickled number by number about twenty times between the web server and the workers. As one array each of
these is a memory copy or a memory compare. Three pieces, all with the same results as the lists:

  TokenIds    a list of ids that also holds its int32 array (made by the web server's token cache);
  TokenRow    one request's prompt and answer in the engine core, append only; readers take read-only views;
  ChainCache  the last prompts seen by the engine core with their block hashes. A prompt that begins like one of them takes
              over the hashes of the full blocks inside the common part. A block hash is a function of its parent's hash, its
              tokens and its extra keys; a chain is used only by requests without images, embeddings or LoRA and with the
              chain's own cache salt, so equal tokens give equal extra keys and equal hashes.

Values: 0 = off (the lists, as before); 1 = on.

VLLM_V41_IDS_ONCE, on top of it: no list of a whole chat is made that nobody needs. With the arrays there, every turn still
built five lists or tuples of all its ids, number by number, before the first launch.

  FixedIds    the web server's TokenIds that nobody may change. The token cache keeps the very list it handed out, where it
              made a tuple of it, and the next prompt's list is one copy of it instead of two; or no copy but the same list
              grown at its end, once the request it was made for is over and only the cache still holds it;
  RowIds      the engine core's prompt and text of a request, read from its TokenRow. It is no list on purpose: what needs a
              true list fails there and then, and what asks for a piece of it gets one.
"""

from __future__ import annotations

import operator
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple, overload

import msgspec
import numpy as np

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.engine import EngineCoreRequest

logger = init_logger(__name__)

KNOB = "VLLM_V41_TOKEN_I32"
ONCE = "VLLM_V41_IDS_ONCE"
CHAINS = 16  # prompts remembered: eight slots' chats and others beside them
ROOM = 4096  # numbers left free behind a prompt for its answer; a longer answer moves the row once


def enabled() -> bool:
    return envs.VLLM_V41_TOKEN_I32


def once() -> bool:
    if envs.VLLM_V41_IDS_ONCE and not enabled():
        raise ValueError(f"{ONCE}=1 needs {KNOB}=1: it leaves out the lists beside the arrays")
    return envs.VLLM_V41_IDS_ONCE


class TokenIds(list):
    """Token ids as the callers know them (a list), with the same ids as an int32 array beside them."""

    __slots__ = ("i32",)

    def __init__(self, ids: Iterable[int], i32: np.ndarray):
        super().__init__(ids)
        if i32.dtype != np.int32 or i32.ndim != 1 or len(i32) != len(self):
            raise ValueError(f"{KNOB}: array {i32.dtype} {i32.shape} beside {len(self)} ids")
        self.i32 = i32


    @classmethod
    def join(cls, head: tuple[int, ...], head_i32: np.ndarray, end: int, tail: list[int]) -> TokenIds:
        """head[:end] followed by tail."""
        ids = cls.__new__(cls)
        ids.extend(head if end == len(head) else head[:end])
        ids.extend(tail)
        ids.i32 = np.concatenate((head_i32[:end], np.array(tail, dtype=np.int32)))
        return ids


def _no_change(self, *_args, **_kwargs):
    raise TypeError(f"{ONCE}: these ids are kept for the chat's next prompt and stay as they are; copy them first")


class FixedIds(TokenIds):
    """TokenIds that the token cache and its callers share."""

    __slots__ = ()

    append = extend = insert = pop = remove = clear = sort = reverse = _no_change
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _no_change

    def __reduce__(self):
        return FixedIds, (list(self), self.i32)

    @classmethod
    def grown(cls, head: FixedIds, end: int, tail: list[int]) -> FixedIds:
        """head[:end] followed by tail."""
        head_i32 = as_i32(head)
        if not 0 <= end <= len(head):
            raise IndexError(f"{ONCE}: {end} of {len(head)} ids")
        ids = cls.__new__(cls)
        list.extend(ids, head)  # one block copy; the few ids behind the cut go again
        list.__delitem__(ids, slice(end, None))
        list.extend(ids, tail)
        ids.i32 = np.concatenate((head_i32[:end], np.array(tail, dtype=np.int32)))
        return ids

    def grow(self, end: int, tail: list[int]) -> FixedIds:
        """grown(self, end, tail) in this very list, for an owner who knows that nobody else holds it: no copy of the chat."""
        head_i32 = as_i32(self)
        if not 0 <= end <= len(self):
            raise IndexError(f"{ONCE}: {end} of {len(self)} ids")
        list.__delitem__(self, slice(end, None))
        list.extend(self, tail)
        self.i32 = np.concatenate((head_i32[:end], np.array(tail, dtype=np.int32)))
        return self


def as_i32(ids: Sequence[int]) -> np.ndarray:
    """The ids as int32: the array they carry, or a new one. A TokenIds changed in length since it was made has lost its
    array's meaning and is an error, not a conversion."""
    if isinstance(ids, np.ndarray):
        if ids.dtype != np.int32 or ids.ndim != 1:
            raise ValueError(f"{KNOB}: expected int32 ids, got {ids.dtype} {ids.shape}")
        return ids
    if isinstance(ids, TokenIds):
        if len(ids.i32) != len(ids):
            raise RuntimeError(f"{KNOB}: {len(ids)} ids beside an array of {len(ids.i32)}")
        return ids.i32
    return np.array(ids, dtype=np.int32)


def common_len(a: np.ndarray, b: np.ndarray) -> int:
    """Length of the common prefix of two id arrays."""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    differ = a[:n] != b[:n]
    at = int(differ.argmax())
    return at if differ[at] else n


def common_len_by_parts(a: np.ndarray, b: np.ndarray) -> int:
    """common_len, looking at a small piece first and at larger ones behind it: another chat's prompt differs early."""
    n, at, size = min(len(a), len(b)), 0, 2048
    while at < n:
        end = min(n, at + size)
        differ = a[at:end] != b[at:end]
        first = int(differ.argmax())
        if differ[first]:
            return at + first
        at, size = end, size * 8
    return n


def wire(request: EngineCoreRequest) -> EngineCoreRequest:
    """The request as it goes to the engine core: its ids as the array (one buffer) instead of a list of numbers."""
    if not enabled() or request.prompt_token_ids is None:
        return request
    return msgspec.structs.replace(request, prompt_token_ids=None, prompt_i32=as_i32(request.prompt_token_ids))


class TokenRow:
    """A request's tokens, prompt first, append only. A view stays valid and unchanged when the row grows or moves."""

    __slots__ = ("_buf", "_n")

    def __init__(self, prompt: np.ndarray):
        self._n = len(prompt)
        self._buf = np.empty(self._n + ROOM, dtype=np.int32)
        self._buf[: self._n] = prompt

    def __len__(self) -> int:
        return self._n

    def extend(self, ids: Sequence[int]) -> None:
        end = self._n + len(ids)
        if end > len(self._buf):
            grown = np.empty(end + max(ROOM, end // 8), dtype=np.int32)
            grown[: self._n] = self._buf[: self._n]
            self._buf = grown
        self._buf[self._n : end] = ids
        self._n = end

    def view(self, end: int | None = None) -> np.ndarray:
        end = self._n if end is None else end
        if not 0 <= end <= self._n:
            raise IndexError(f"{KNOB}: {end} of {self._n} tokens")
        view = self._buf[:end]
        view.flags.writeable = False
        return view


class RowIds(Sequence[int]):
    """A request's ids read from its row: the first ``end`` of them, or with None all there are when somebody asks. A piece is
    a new list of Python numbers, as a list's piece is. Only TokenRow.extend adds to them."""

    __slots__ = ("_row", "_end")
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, row: TokenRow, end: int | None = None):
        if end is not None and not 0 <= end <= len(row):
            raise IndexError(f"{ONCE}: {end} of {len(row)} ids")
        self._row, self._end = row, end

    def view(self) -> np.ndarray:
        return self._row.view(self._end)

    def __len__(self) -> int:
        return len(self._row) if self._end is None else self._end

    @overload
    def __getitem__(self, at: int) -> int: ...

    @overload
    def __getitem__(self, at: slice) -> list[int]: ...

    def __getitem__(self, at: int | slice) -> int | list[int]:
        if isinstance(at, slice):
            return self.view()[at].tolist()
        at, n = operator.index(at), len(self)
        if not -n <= at < n:
            raise IndexError(f"{ONCE}: id {at} of {n}")
        return int(self._row.view(n)[at])

    def __iter__(self) -> Iterator[int]:
        at = 0
        while at < len(self):
            piece = self[at : at + ROOM]
            yield from piece
            at += len(piece)

    def __reversed__(self) -> Iterator[int]:
        at = len(self)
        while at > 0:
            yield from reversed(self[max(0, at - ROOM) : at])
            at -= ROOM

    def __contains__(self, item: object) -> bool:
        return isinstance(item, (int, np.integer)) and bool((self.view() == item).any())

    def index(self, item: int, start: int = 0, stop: int | None = None) -> int:
        start, stop, _ = slice(start, stop).indices(len(self))
        found = np.flatnonzero(self.view()[start:stop] == item)
        if not len(found):
            raise ValueError(f"{item} is not in these ids")
        return start + int(found[0])

    def count(self, item: int) -> int:
        return int(np.count_nonzero(self.view() == item))

    def copy(self) -> list[int]:
        return self.view().tolist()

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RowIds):
            return np.array_equal(self.view(), other.view())
        return self.copy() == other if isinstance(other, list) else NotImplemented

    def __repr__(self) -> str:
        return f"RowIds({self.copy()})"

    def __reduce__(self):
        raise TypeError(f"{ONCE}: a request's ids leave the engine core as an array (TokenRow.view), not as this")


class _Chain(NamedTuple):
    salt: str | None
    ids: np.ndarray
    tokens: Sequence[int]
    hashes: list[BlockHash]


class Adopted(NamedTuple):
    """What a new request takes over: its ids as a list, its row, and the hashes of its first full blocks."""

    tokens: list[int] | RowIds
    row: TokenRow
    hashes: list[BlockHash]


class ChainCache:
    """Owned by the engine core's input thread; no other thread touches it."""

    def __init__(self, block_size: int, chains: int = CHAINS):
        self._block = block_size
        self._max = chains
        self._chains: OrderedDict[int, _Chain] = OrderedDict()
        self._next = 0
        logger.info("%s=1 active (engine core: %d prompts' block hashes kept)", KNOB, chains)

    @staticmethod
    def plain(request: EngineCoreRequest) -> bool:
        """Equal tokens and salt mean equal block hashes for this request."""
        return not request.mm_features and request.prompt_embeds is None and request.lora_request is None

    def adopt(
        self, ids: np.ndarray, salt: str | None, plain: bool, lists: bool = True
    ) -> tuple[Adopted, int | None]:
        """The request's tokens and the hashes it may take over; the chain it continues to its end, or None. Without
        ``lists`` (VLLM_V41_IDS_ONCE) the tokens are the row's own."""
        same = common_len if lists else common_len_by_parts
        best, key = 0, None
        if plain:
            for k, chain in self._chains.items():
                if chain.salt == salt and (n := same(ids, chain.ids)) > best:
                    best, key = n, k
        if not lists:
            row = TokenRow(ids)
            chain = None if key is None else self._chains[key]
            hashes = [] if chain is None else chain.hashes[: best // self._block]
            return Adopted(RowIds(row, len(ids)), row, hashes), key if chain and best == len(chain.ids) else None
        if key is None:
            return Adopted(ids.tolist(), TokenRow(ids), []), None
        chain = self._chains[key]
        tokens = chain.tokens[:best]
        tokens.extend(ids[best:].tolist())
        hashes = chain.hashes[: best // self._block]
        return Adopted(tokens, TokenRow(ids), hashes), key if best == len(chain.ids) else None

    def store(self, adopted: Adopted, salt: str | None, hashes: list[BlockHash], continues: int | None) -> None:
        """Remember a prompt with the hashes of its full blocks, in place of the chain it continues."""
        ids = adopted.row.view()
        if len(hashes) != len(ids) // self._block:
            raise RuntimeError(f"{KNOB}: {len(hashes)} block hashes for {len(ids)} tokens")
        if continues is not None:
            del self._chains[continues]
        # The request owns its list and extends it; the chain keeps the prompt alone.
        self._chains[self._next] = _Chain(salt, ids, adopted.tokens, list(hashes))
        self._next += 1
        while len(self._chains) > self._max:
            self._chains.popitem(last=False)
