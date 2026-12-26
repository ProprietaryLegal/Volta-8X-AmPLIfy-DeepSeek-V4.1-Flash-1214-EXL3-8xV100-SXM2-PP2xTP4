# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_RESTING_CHAT: a chat that rests keeps the window its next turn starts from.

A turn may start where its slot's rings still reach, if the pool of window blocks holds the
133 rows before that place. Nobody holds those blocks while a chat rests: they lie in the
free queue, and whatever the other chats write pushes them towards its old end. When they
are gone the next turn reads its whole chat again.

Two things push. A reply's blocks behind its window: they keep normal cache priority, since
a follow-up needs the last of them. Only the last few can
serve, though; ``SingleTypeKVCacheManager.keep_behind`` holds exactly those and hands the
others out first, as a passed prompt's blocks. And the ends of turns, a few blocks each: when
a request ends, the blocks the resting slots may start from move to the queue's young end.

Which places can be a start, READ in V41SlotTable: from ``processed - ring_reach`` on (the
slot's record), or the end of the slot's last prompt (its snapshot).

Only the order of free blocks changes. No block that is held is touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.core.sched.v41_multi_seq import V41SlotTable
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
    from vllm.v1.request import Request

KNOB = "VLLM_V41_RESTING_CHAT"


@dataclass
class _Rest:
    """One slot: the hashes of the blocks before each place its next turn may start from."""

    record: list[BlockHash] = field(default_factory=list)
    snapshot: list[BlockHash] = field(default_factory=list)


class RestingChats:
    def __init__(self, managers: list[SingleTypeKVCacheManager], pool: BlockPool, ring_reach: int) -> None:
        windows = [m for m in managers if m.reuse_window is not None]
        if not windows:
            raise ValueError(f"{KNOB}=1 needs a sliding window group")
        for m in windows:
            # A start at H >= processed - ring_reach reads its window from ring_reach rows
            # before the live one at the earliest: so many blocks, and no more, lie between.
            m.keep_behind = cdiv(ring_reach, m.block_size)
        self.windows = windows
        self.pool = pool
        self.rests: dict[tuple[int, int], _Rest] = {}

    def ending(self, slots: V41SlotTable, request: Request) -> None:
        """Before the request's blocks and its slot are released."""
        slot = slots.slot_of(request.request_id)
        if slot is None:
            return
        for n, m in enumerate(self.windows):
            rest = self.rests.setdefault((slot, n), _Rest())
            hashes, size = request.block_hashes, m.block_size
            held = m.req_to_blocks.get(request.request_id, [])
            rest.record = [
                h for h, b in zip(hashes, held, strict=False) if not b.is_null and b.block_hash is not None
            ]
            # A request that ends inside its prompt has left the slot's snapshot alone.
            prompt = request.num_prompt_tokens
            hold = m._cached_window_at_last_boundary(prompt)
            if slots.rings[slot].snap_end == prompt <= request.num_computed_tokens:
                rest.snapshot = list(hashes[hold[0] if hold else 0 : prompt // size + 1])

    def keep_young(self, slots: V41SlotTable) -> None:
        """After a release: what the resting slots may start from goes to the young end, the longest rested first."""
        for slot in sorted(slots.free_slots(), key=lambda k: slots.freed_at[k]):
            for n, m in enumerate(self.windows):
                rest = self.rests.get((slot, n))
                if rest is None:
                    continue
                found = (
                    self.pool.get_cached_block(h, [m.kv_cache_group_id])
                    for h in dict.fromkeys([*rest.snapshot, *rest.record])
                )
                self.pool.renew([b for one in found if one for b in one])
