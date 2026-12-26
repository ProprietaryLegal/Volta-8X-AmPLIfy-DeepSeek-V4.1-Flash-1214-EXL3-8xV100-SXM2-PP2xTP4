# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_TWICE: the decode round that thinks twice, on the stage that holds its layers.

A round that does not think twice never comes here: it is today's, in its own graph. One
that does runs, in this order, on the state as it enters the stage:

    the layers before the core                      as today
    the core, no correction, today's windows        pass 0, today's round to the bit
    the core again, corrected, windows of its own   pass 1 (and 2)
    the coda, corrected in the rows that think      once, then the last norm

Between two of these pieces the residual is expanded and entered again in the form that
rounds as inside a stage (VLLM_V41_PP_ROUND_AS), so that a row which takes pass 0 gets the
bytes of today's round.

WINDOWS. A layer of the core keeps the last rows' keys of the plain model in its window
ring; a further pass has keys of its own. A round that does not think twice (a prompt, an
answer) writes only the first ring. Before the next round that does, the rows the second
ring lacks are copied from the first; ``Held`` says which.

PROMPTS are read once. With VLLM_V41_TWICE_READS=<rows> the last so many rows of a prompt that
ends inside a thought are read through every pass, behind the chunk's plain forward (``Reading``):
that one leaves the states at the core's two edges, and the core and the coda run again on them,
every row corrected. A chunk no longer than that goes on from the windows as they stood before
it. Of a longer one the rows read again see no window row before their first.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.core.sched.v41_multi_seq import RING_ROWS, RING_WINDOW
from vllm.v1.core.sched.v41_twice import ROUND, reads

from . import last_rows, six_rows
from .think_twice import THINKING_ENDS, AddOn, Chosen, How, LayerCorrections, Mixer, Site, choose, enter, inside, joined, read

if TYPE_CHECKING:
    from .model import DeepseekV41Model, _PrefillRows

logger = init_logger(__name__)

PART = 128  # rows of a prompt that go from pass to pass at a time: six states of 80 KB a row


@dataclass
class Held:
    """The rows [lo, end) whose keys a slot's second rings hold. Pure."""

    lo: int = 0
    end: int = 0

    def starts(self, live: bool) -> None:
        """A request starts in the slot. ``live``: it goes on from what the rings hold now;
        otherwise the first ring was emptied or filled from host memory."""
        if not live:
            self.lo = self.end = 0

    def forward(self, at: int) -> None:
        """Any forward from ``at`` on: later rows were guesses that did not stay."""
        self.end = min(self.end, at)

    def think(self, at: int, rows: int) -> range:
        """A round of ``rows`` rows from ``at`` thinks twice: the rows to copy before it."""
        self.forward(at)
        first = max(0, at - RING_WINDOW)
        if not self.lo <= first <= self.end:
            self.lo = self.end = first
        missing = range(self.end, at)
        self.end = at + rows
        self.lo = max(self.lo, self.end - RING_ROWS)
        return missing


@dataclass
class Reading:
    """One prompt chunk whose last rows are read again: what its plain forward leaves for that."""

    core: range
    most: int  # rows to read again, where the layers still have so many
    floor: int  # window rows at positions below it are not read; 0: the windows go on
    windows: list[Tensor]  # the coda's, as they stood before the chunk; none with a floor
    edges: dict[int, tuple[Tensor, Tensor]] = field(default_factory=dict)  # layer: residual, collapse weights

    def passes(self, layer: int, hidden: Tensor, pre: Tensor, rows: _PrefillRows | None) -> None:
        """The plain forward, before each layer. ``rows``: how the cards divide the chunk."""
        if layer not in (self.core.start, self.core.stop):
            return
        from .model import _settled

        _settled()  # VLLM_V41_WIRES: a half's coefficients may still wait for a sum
        tokens = len(pre) if rows is None else rows.tokens
        keep = min(self.most, tokens)
        if rows is None:
            self.edges[layer] = hidden[tokens - keep :].clone(), pre[tokens - keep :].clone()
            return
        if len(pre) == tokens:
            pre = pre[rows.part]
        whole = hidden.new_empty((keep, *hidden.shape[1:])), pre.new_empty((keep, pre.shape[1]))
        for mine, to in zip((rows.own(hidden), pre.contiguous()), whole, strict=True):
            rows._carry(mine, to, keep, False)
        self.edges[layer] = whole


def enter_all(anchor: Tensor, before: Tensor, mixer: Mixer) -> Tensor:
    return torch.cat([enter(a, b, mixer) for a, b in zip(anchor.split(PART), before.split(PART), strict=True)])


def choose_all(states: list[Tensor], pres: list[Tensor], addon: AddOn) -> Chosen:
    """``choose`` for a prompt's rows, all of which think."""
    parts = [
        choose([s[a : a + PART] for s in states], [p[a : a + PART] for p in pres], torch.ones_like(pres[0][a : a + PART, 0], dtype=torch.bool), addon)
        for a in range(0, len(pres[0]), PART)
    ]
    return Chosen(*map(torch.cat, zip(*parts, strict=True)))


def places(rows: range) -> list[slice]:
    """Where these rows lie in a ring: one stretch, or two around its end."""
    if not rows:
        return []
    first, stop = rows.start % RING_ROWS, (rows.stop - 1) % RING_ROWS + 1
    if len(rows) > RING_ROWS:
        raise ValueError(f"{rows} in a ring of {RING_ROWS}")
    if first < stop:
        return [slice(first, stop)]
    return [slice(first, RING_ROWS), slice(0, stop)]


class Corrected:
    """What a layer's projections ask during a further pass (model.py, ``twice``)."""

    __slots__ = ("of", "on", "waiting")

    def __init__(self, of: LayerCorrections, on: Tensor | None) -> None:
        self.of, self.on = of, on
        self.waiting = set(of)  # a launch that takes a projection's place must ask as it did

    def low(self, query: Tensor, window: Tensor, x: Tensor) -> tuple[Tensor, ...]:
        return self._add(x, (Site.QUERY_LOW, query), (Site.WINDOW, window))

    def high(self, query: Tensor, low: Tensor) -> Tensor:
        return self._add(low, (Site.QUERY_HIGH, query))[0]

    def out(self, projection: Any, x: Tensor, local: bool) -> Tensor:
        """wo_b: this card's part and its correction, then the sum over the cards, which
        with ``local`` the launch behind it makes."""
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.model_executor.layers.linear import _maybe_sm70_dense_forward

        part = _maybe_sm70_dense_forward(projection, x, None)
        if part is None:
            part = projection.quant_method.apply(projection, x, None)
        (part,) = self._add(x, (Site.OUT, part))
        return part if local else tensor_model_parallel_all_reduce(part)

    def gates(self, gate: Tensor, up: Tensor, x: Tensor) -> tuple[Tensor, ...]:
        return self._add(x, (Site.SHARED_GATE, gate), (Site.SHARED_UP, up))

    def down(self, y: Tensor, activated: Tensor) -> Tensor:
        return self._add(activated, (Site.SHARED_DOWN, y))[0]

    def _add(self, x: Tensor, *places: tuple[Site, Tensor]) -> tuple[Tensor, ...]:
        """The projections of one input, corrected. VLLM_V41_TWICE6 writes them in place: each
        is the fresh output of its projection."""
        self.waiting.difference_update(site for site, _ in places)
        if not envs.VLLM_V41_TWICE6 or len(x) > ROUND:
            return tuple(self.of[site].add_to(y, x, self.on) for site, y in places)
        from vllm.model_executor.kernels import v41twice6_bind

        outs = tuple(y for _, y in places)
        v41twice6_bind.add(x, joined([self.of[site].a for site, _ in places]), [self.of[site].b for site, _ in places], outs, self.on)
        return outs


class ThinkTwiceRounds:
    """One worker's part: the add-on on its card, the slots' second rings, the round."""

    def __init__(self, model: DeepseekV41Model, addon: AddOn, slots: int, tokens: Tensor) -> None:
        own = range(model.start_layer, model.end_layer)
        if addon.core.start <= own.start or addon.coda.stop != own.stop:
            raise ValueError(f"VLLM_V41_TWICE: layers {addon.core.start}-{addon.coda[-1]} must lie inside the last stage, not {own}")
        if tapped := sorted(set(model.aux_hidden_state_layers) & {*addon.core, addon.coda.start}):
            raise ValueError(f"VLLM_V41_TWICE: the drafter reads layers {tapped}, which run more than once")
        rings = [model.layers[i].attn._buffers.get("window_ring") for i in addon.core]
        if any(ring is None for ring in rings):
            raise ValueError("VLLM_V41_TWICE needs VLLM_V41_WINDOW_RING=1")
        self.model, self.addon, self.tokens = model, addon.to(rings[0].device, own), tokens[:ROUND]
        # [slot][further pass][layer of the core]
        self.rings = [
            [[torch.zeros_like(ring) for ring in rings] for _ in addon.mixers] for _ in range(slots)
        ]
        self.held = [Held() for _ in range(slots)]
        self.armed = False  # around one forward: this round thinks twice
        self.reads = reads(envs.VLLM_V41_TWICE_READS)
        if self.reads and last_rows.rule() is not None:
            # read_again takes the step's masks and rotations as the last layer left them: with all of the chunk's rows.
            raise ValueError(f"VLLM_V41_TWICE_READS={self.reads}: not together with {last_rows.KNOB}")
        self.reading: Reading | None = None  # around one forward: a prompt chunk whose last rows are read again
        ring_bytes = sum(r.nbytes for slot in self.rings for one in slot for r in one)
        logger.info(
            "VLLM_V41_TWICE active: %s, %s, layers %d-%d again, %.1f MiB of corrections and %.1f MiB of windows on this card",
            addon.folder.name, addon.how, addon.core.start, addon.core[-1], self.addon.nbytes() / 2**20, ring_bytes / 2**20,
        )

    @classmethod
    def load(cls, model: DeepseekV41Model, slots: int, tokens: Tensor) -> ThinkTwiceRounds:
        """Once per worker of the last stage, after the weights and before any graph.
        ``tokens``: the buffer from which every graph reads its round's ids."""
        from vllm.distributed import get_tensor_model_parallel_rank

        if envs.VLLM_V41_TWICE6:
            from vllm.model_executor.kernels import v41twice6_bind

            v41twice6_bind.library()  # a missing or wrong library ends the start, not the first chat
        how = How.parse(envs.VLLM_V41_TWICE_HOW)
        if envs.VLLM_V41_TWICE_MIX:
            from vllm.model_executor.kernels import v41twicemix_bind

            v41twicemix_bind.library()
            if how.stop:
                raise ValueError("VLLM_V41_TWICE_MIX has no stop rule: one of the two only")
        model.twice = cls(model, read(envs.VLLM_V41_TWICE, how, get_tensor_model_parallel_rank()), slots, tokens)
        return model.twice

    def starts(self, live: bool) -> None:
        """A request starts in the bound slot; ``live``: it goes on from its rings as they stand."""
        self.held[self.model.v41_slots.current].starts(live)

    # -- around a forward, by the runner -------------------------------------
    @contextmanager
    def forward(self, at: int, rows: int, twice: bool) -> Iterator[None]:
        """Around every forward of the bound slot, from position ``at`` on."""
        slot = self.model.v41_slots.current
        if not twice:
            self.held[slot].forward(at)
            yield
            return
        if rows > ROUND and self.reads:
            self.reading = self._opens(slot, at, rows)
            try:
                yield
            finally:
                self.reading = None
            return
        if not 0 < rows <= ROUND:
            raise RuntimeError(f"VLLM_V41_TWICE: a round of {rows} rows")
        self._copy(slot, self.held[slot].think(at, rows))
        with self.arm():
            yield

    @contextmanager
    def arm(self) -> Iterator[None]:
        self.armed = True
        try:
            yield
        finally:
            self.armed = False

    def _opens(self, slot: int, at: int, rows: int) -> Reading:
        """Before a prompt chunk, whose plain forward writes over the windows before it."""
        held, again = self.held[slot], min(rows, self.reads)
        if again < rows:
            held.lo, held.end = at + rows - min(again, RING_ROWS), at + rows
            return Reading(self.addon.core, again, at + rows - again, [])
        self._copy(slot, held.think(at, rows))
        return Reading(self.addon.core, again, 0, [self._ring(i).clone() for i in self.addon.coda])

    def _ring(self, layer: int) -> Tensor:
        return self.model.layers[layer].attn._buffers["window_ring"]

    def _copy(self, slot: int, rows: range) -> None:
        for second in self.rings[slot]:
            for i, ring in zip(self.addon.core, second, strict=True):
                for place in places(rows):
                    ring[place].copy_(self._ring(i)[place])

    # -- the forward -----------------------------------------------------------
    def round(self, hidden: Tensor, positions: Tensor, pre: Tensor, auxiliary: list[Tensor]) -> Tensor:
        """From the stage's entry to the last norm: FP16 [rows, 5120]."""
        model, addon = self.model, self.addon
        rings = self.rings[model.v41_slots.current]
        run = partial(self._run, positions=positions, auxiliary=auxiliary)
        hidden, pre = run(range(model.start_layer, addon.core.start), hidden, pre)
        anchor, anchor_pre = hidden.clone(), pre
        hidden, pre = run(addon.core, hidden, pre)
        states, pres = [hidden], [pre]
        for mixer, second in zip(addon.mixers, rings, strict=True):
            with self._corrected(addon.core, None, second):
                hidden, pre = run(addon.core, self._enter(anchor, states[-1], mixer), anchor_pre)
            states.append(hidden)
            pres.append(pre)
        chosen = self._choose(states, pres, self.tokens[: len(positions)])
        with self._corrected(addon.coda, chosen.on, None):
            return run(addon.coda, chosen.hidden, chosen.pre)

    def read_again(self, reading: Reading, result: Tensor, positions: Tensor, auxiliary: list[Any]) -> None:
        """Behind a prompt chunk's plain forward: its last rows through the further passes and the
        corrected coda, into their places in ``result`` and in the drafter's taps."""
        from .draft_context import LastRows

        addon, edges = self.addon, reading.edges
        if set(edges) != {addon.core.start, addon.coda.start} or len(result) != len(positions):
            raise RuntimeError(f"VLLM_V41_TWICE_READS: a chunk of {len(positions)} rows left {len(result)} and the states of layers {sorted(edges)}")
        rows = len(edges[addon.coda.start][1])  # a layer farther up never runs more of them
        if rows != reading.most:
            raise RuntimeError(f"VLLM_V41_TWICE_READS: the last layers ran {rows} rows of the {reading.most} to read again")
        lead = len(positions) - rows
        anchor, anchor_pre = (t[-rows:] for t in edges[addon.core.start])
        states, pres = ([t] for t in edges[addon.coda.start])
        shared = self.model.layers[addon.core.start].attn.shared
        if lead:
            shared.keep_last(lead)
        taps: list[Tensor] = []
        # The text's first row takes experts that are closed to every other (VLLM_V41_NON_BOS_GUARD).
        run = partial(self._run, positions=positions[lead:], auxiliary=taps, opens=self.model._v41_opens_text and not lead)
        shared.floor = reading.floor
        try:
            for mixer, second in zip(addon.mixers, self.rings[self.model.v41_slots.current], strict=True):
                with self._corrected(addon.core, None, second):
                    hidden, pre = run(addon.core, enter_all(anchor, states[-1], mixer), anchor_pre)
                states.append(hidden)
                pres.append(pre)
            chosen = choose_all(states, pres, addon)
            for i, ring in zip(addon.coda, reading.windows, strict=False):
                self._ring(i).copy_(ring)
            with self._corrected(addon.coda, chosen.on, None):
                result[lead:] = run(addon.coda, chosen.hidden, chosen.pre)
        finally:
            shared.floor = 0
        for tap, again in zip(auxiliary, taps, strict=True):
            kept = tap.kept if isinstance(tap, LastRows) else tap
            keep = min(len(kept), rows)
            kept[len(kept) - keep :] = again[rows - keep :]

    def _enter(self, anchor: Tensor, before: Tensor, mixer: Mixer) -> Tensor:
        if not envs.VLLM_V41_TWICE_MIX:
            return enter(anchor, before, mixer)
        from vllm.model_executor.kernels import v41twicemix_bind

        return v41twicemix_bind.enter(anchor, before, mixer)

    def _choose(self, states: list[Tensor], pres: list[Tensor], tokens: Tensor) -> Chosen:
        if not envs.VLLM_V41_TWICE_MIX:
            return choose(states, pres, inside(tokens), self.addon)
        from vllm.model_executor.kernels import v41twicemix_bind

        return Chosen(*v41twicemix_bind.choose(states, pres, tokens, THINKING_ENDS, self.addon.how.push))

    @contextmanager
    def _corrected(self, layers: range, on: Tensor | None, rings: list[Tensor] | None) -> Iterator[None]:
        blocks = [self.model.layers[i] for i in layers]
        first = [block.attn._buffers["window_ring"] for block in blocks]
        try:
            for n, (i, block) in enumerate(zip(layers, blocks, strict=True)):
                block.attn.twice = block.ffn.shared_experts.twice = Corrected(self.addon.corrections[i], on)
                if rings is not None:
                    block.attn._buffers["window_ring"] = rings[n]
            yield
            if missed := {i: block.attn.twice.waiting for i, block in zip(layers, blocks, strict=True) if block.attn.twice.waiting}:
                raise RuntimeError(f"VLLM_V41_TWICE: a pass left out corrections: {missed}")
        finally:
            for block, ring in zip(blocks, first, strict=True):
                block.attn.twice = block.ffn.shared_experts.twice = None
                block.attn._buffers["window_ring"] = ring

    def _run(
        self, layers: range, hidden: Tensor, pre: Tensor, *, positions: Tensor, auxiliary: list[Tensor], opens: bool = False
    ) -> Any:
        """These layers on an expanded residual, which is changed in place. Returns the expanded
        residual and the next layer's collapse weights; behind the model's last layer its
        normed rows. The launches are those of model.py's own loop for a round."""
        from . import model as m

        model, transition, push = self.model, m.hc_transition, None
        if m._PUSH_HC6 and len(positions) == ROUND and torch.cuda.is_current_stream_capturing():
            from vllm.model_executor.kernels.v41_push_hc6 import owner

            push = owner()
            transition = partial(six_rows.settle, push) if envs.VLLM_V41_SETTLE6 else push.transition
        state = None
        for i in layers:
            layer = model.layers[i]
            mixes = layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
            if i in model.aux_hidden_state_layers:
                auxiliary.append(hidden.mean(1).mul_(2.0**-6).half())
            if state is not None:
                inputs, mix = state
            elif i == model.start_layer and not model._v41_enters_inside:
                mix = m.hc_mixes(hidden, *mixes)
                inputs = m.collapse_hc(hidden, pre, layer.attn_norm.weight)
            else:
                inputs, mix = m._mix_as_inside(hidden, pre, layer.attn_norm.weight, *mixes)
            table = model.compressed_rope if layer.attn.ratio else model.window_rope
            y = layer.attn(inputs, positions, table, **({} if push is None else {"local_wo": True}))
            inputs, mix = transition(
                hidden, y, mix[1], mix[2], mix[0], layer.ffn_norm.weight,
                layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base,
            )
            last = i == layers[-1]
            if opens:
                y = layer.ffn(inputs, opens=True)
            elif push is None or last:
                y = layer.ffn(inputs)
            elif envs.VLLM_V41_SETTLE6:
                y = six_rows.partials(layer.ffn, inputs)
            else:
                y = layer.ffn.experts.forward_partials(inputs, layer.ffn.gate(inputs))
            if push is not None:
                six_rows.nothing_left("a layer's end")
            pre, state = mix[0], None
            if not last:
                after = model.layers[i + 1]
                into = transition
                if push is not None and envs.VLLM_V41_LATE6:
                    into = partial(into, turns=six_rows.turns(after.attn, ROUND))
                state = into(
                    hidden, y, mix[1], mix[2], pre, after.attn_norm.weight,
                    after.hc_attn_fn, after.hc_attn_scale, after.hc_attn_base,
                )
            elif i + 1 == len(model.layers):
                return m.hc_transition(hidden, y, mix[1], mix[2], pre, model.norm.weight)[0]
            elif i + 1 == model.end_layer and not model._v41_leaves_inside:  # a board that ends inside the model
                hidden = m.expand_hc(y, hidden, mix[1], mix[2], inplace=True)
            else:
                m._expand_as_inside(y, hidden, mix, layer.ffn_norm.weight)
        return hidden, pre
