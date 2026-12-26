# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two launches of a target layer in a six-row round (v41dk23 settle6.cu and attend6.cu).

VLLM_V41_SETTLE6=1: from the experts to the next half of a layer. After the experts there are otherwise four launches: the sum
of a row's six routes, its cast to FP16, the four-card sum with the first part of the
hyper-connection mix (PUSH_HC6), and hc6_finish, which reads the residual and the sum again.
settle6 forms the routes' sum in the warps that send it to the other cards, and finishes the
mix with what is still in its registers. Every output has the same bits.

The attention half of a layer keeps PUSH_HC6 and hc6_finish: there settle6 has nothing to sum
first and gains nothing. Both use PUSH_HC6's mailboxes and count their turns there.
VLLM_V41_SLIM_SETTLE6=1 gives both halves to v41slims.so instead: one program of 24 KB for the
three of 80, so that more of a layer stays in the 128 KB of program a compute unit keeps.

VLLM_V41_ATTEND6=1: a layer's attention from the rotated queries to the rounded output that
wo_a reads. Otherwise there are five launches: the row's 640 keys gathered as FP16, the scores, the
softmax, the weighted sum, and the turn back with the FP8 rounding and the ring insert. Here
the packed keys are read where they lie. Same bits. It takes the layers with a window ring and
512 chosen keys; the others keep their launches. VLLM_V41_SLIM_ATTEND6=1 takes the same launch
from v41slima.so, in half the program code.

VLLM_V41_TURN_ATTEND6=1: attend6 from what wq_b and wkv wrote (v41turn6.so): it turns the queries and
makes the rows' own window keys, for which attn_prep had a launch before it. VLLM_V41_TURN2=1: each of its two products in
two sums, for which all of its warps multiply (v41turn2.so). Not the same last bits.

VLLM_V41_NEAR6=1: the same for the layers that pick no keys, 0 and 1, where a row sees its window alone: one launch for
seven (v41near6.so), the rows' own keys put into the ring or the KV manager's pages by it.

VLLM_V41_SPLIT_QKV6=1: the query projection and its norm. All four cards of a stage make the same
1,792 columns; here each makes a quarter and writes it to the other three (v41split.so).

VLLM_V41_ASK6=1: what an index search asks, the eight heads' rounded queries and their weights: one
launch for seven (v41ask6.so). In a layer that owns keys it runs on the projections' stream.

VLLM_V41_KEYS6=1: a layer that owns keys stores its six compressed rows and index keys, and keeps
the pair a round leaves unfinished, in two launches for eighteen (v41keys6.so).

VLLM_V41_CHOOSE6=1: an expert layer's router, the 384 scores of a row and its six experts, in one
launch for two (v41choose6.so). The block of the gate that finishes last chooses.

VLLM_V41_LATE6=1: settle6 ends when the next half's input is written. Its coefficients, forty divisions one after
another that nothing reads before the next settle, are made by a block of the launch behind it: choose6 after the
attention, turn6 after the experts (v41late6.so, the three kernels; the settle in 10 KB). Where neither follows, the
settle is v41slims.so's as before.

VLLM_V41_UNIT6=1: that library's choose6 with one block a unit, a fifth of the six rows and 25 or 26 experts each, and one
block more that waits for their sums and chooses (v41unit6.so).

VLLM_V41_ROUTE4=1: from an expert layer's input to its experts' work plan: the router's scores, a
quarter of the experts on each card, each row's six, and the 36 routes in their experts' order
(v41route4.so). One launch for three, and everything after it waits for it.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from ctypes import CDLL
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41_push_hc6 import Mix, Projection, PushHC6
    from vllm.model_executor.kernels.v41choose6_bind import Choice
    from vllm.model_executor.kernels.v41late6_bind import Late
    from vllm.model_executor.kernels.v41route4_bind import Routes
    from vllm.model_executor.kernels.v41turn6_bind import Work as TurnWork
    from vllm.model_executor.layers.fused_moe.experts.exl3_8r.send6 import Unsent
    from vllm.model_executor.layers.fused_moe.experts.nvfp4_8r_native import NativeV41Moe
    from vllm.models.deepseek_v41.cache import V41CacheMetadata
    from vllm.models.deepseek_v41.dense_tm import SmallM
    from vllm.models.deepseek_v41.kv_store import V41PackedKV
    from vllm.models.deepseek_v41.model import V41Attention, V41Indexer, V41MoE, V41SharedMLP

logger = init_logger(__name__)

ROWS, TOP, HIDDEN, HEADS = 6, 6, 5120, 16
# The launches that settle6 stands for: their settings decide the bytes.
_NEEDS = ("VLLM_V41_PUSH_HC6", "VLLM_V41_HC6_PARTS", "VLLM_V41_HC6_FINISH")
_ROUTE_NEEDS = ("VLLM_V41_SETTLE6", "VLLM_V41_GATE6", "VLLM_V41_ROUTE6", "VLLM_V41_GROUP6")
_CHOOSE_NEEDS = ("VLLM_V41_GATE6", "VLLM_V41_ROUTE6")
_LATE_NEEDS = ("VLLM_V41_SLIM_SETTLE6", "VLLM_V41_CHOOSE6", "VLLM_V41_TURN_ATTEND6")
_NEAR_NEEDS = ("VLLM_V41_ATTN_PREP_DECODE", "VLLM_V41_ATTN_POST_DECODE", "VLLM_V41_STEP_ROPE")
_ATTEND_NEEDS = ("VLLM_V41_TILE_KV6", "VLLM_V41_ATTN_POST_DECODE", "VLLM_V41_STEP_ROPE")


class RoutedRows(NamedTuple):
    """The expert half before any sum."""

    routed: Tensor  # FP16 [36, 5120]
    weights: Tensor  # FP32 [6, 6]
    shared: Tensor  # FP16 [6, 5120], the shared expert


class SummedRows(NamedTuple):
    """The expert half of EXL3's experts, which add a row's routes before they round."""

    routed: Tensor  # FP16 [6, 5120]
    shared: Tensor  # FP16 [6, 5120], the shared expert


class UnsentRows(NamedTuple):
    """The expert half with VLLM_V41_EXL3_SEND6: its routes multiplied, their sum left to one launch that also sends it."""

    routes: Unsent
    shared: Tensor  # FP16 [6, 5120], the shared expert


# settle6's partial sums, and per pair of rows how many blocks have written theirs.
_work: tuple[Tensor, Tensor] | None = None
# The four cards' mailboxes of the split projection, and this card's place among them.
_boxes: tuple[tuple[int, ...], int] | None = None
# The four cards' mailboxes of the router, this card's place among them, and the launch's own work space.
_router: tuple[tuple[int, ...], int, tuple[Tensor, Tensor]] | None = None
# choose6's work space.
_choosing: Tensor | None = None
# attend6's scores, and per row how many blocks have written theirs.
_scores: tuple[Tensor, Tensor] | None = None
# turn6's work space, with the rows' own window keys of the last launch.
_turning: TurnWork | None = None
# A settle's coefficients that the next launch of choose6 or turn6 has to make.
_late: Late | None = None


def prepare(device: torch.device, attentions: Iterable[V41Attention] = (), shared: Mapping[int, V41SharedMLP] = MappingProxyType({})) -> None:
    """After the weights, before any capture: a graph does not run while it is captured, so
    counters made there would hold anything until that one graph's first replay."""
    global _work, _scores, _boxes, _router, _choosing, _turning
    for name, on, needs in (
        ("VLLM_V41_SETTLE6", envs.VLLM_V41_SETTLE6, _NEEDS),
        ("VLLM_V41_ATTEND6", envs.VLLM_V41_ATTEND6, _ATTEND_NEEDS),
        ("VLLM_V41_SLIM_ATTEND6", envs.VLLM_V41_SLIM_ATTEND6, ("VLLM_V41_ATTEND6",)),
        ("VLLM_V41_TURN_ATTEND6", envs.VLLM_V41_TURN_ATTEND6, ("VLLM_V41_ATTEND6", "VLLM_V41_ATTN_PREP_DECODE")),
        ("VLLM_V41_TURN2", envs.VLLM_V41_TURN2, ("VLLM_V41_TURN_ATTEND6",)),
        ("VLLM_V41_NEAR6", envs.VLLM_V41_NEAR6, _NEAR_NEEDS),
        ("VLLM_V41_SLIM_SETTLE6", envs.VLLM_V41_SLIM_SETTLE6, ("VLLM_V41_SETTLE6",)),
        ("VLLM_V41_SPLIT_QKV6", envs.VLLM_V41_SPLIT_QKV6, ("VLLM_V41_QKV6",)),
        ("VLLM_V41_PAIR6", envs.VLLM_V41_PAIR6, ("VLLM_V41_SPLIT_QKV6",)),
        ("VLLM_V41_WIDE6", envs.VLLM_V41_WIDE6, ("VLLM_V41_SPLIT_QKV6",)),
        ("VLLM_V41_LEAN6", envs.VLLM_V41_LEAN6, ("VLLM_V41_SLIM6",)),
        ("VLLM_V41_DOWN6", envs.VLLM_V41_DOWN6, ()),
        ("VLLM_V41_DOWN_Q5", envs.VLLM_V41_DOWN_Q5, ()),
        ("VLLM_V41_DOWN_WIDE", envs.VLLM_V41_DOWN_WIDE, ("VLLM_V41_DOWN_Q5",)),
        ("VLLM_V41_ASK6", envs.VLLM_V41_ASK6, ("VLLM_V41_STEP_ROPE",)),
        ("VLLM_V41_HIGH_BESIDE", envs.VLLM_V41_HIGH_BESIDE, ("VLLM_V41_PREP_SIDE6", "VLLM_V41_ASK6", "VLLM_V41_SEEK6")),
        ("VLLM_V41_KEYS6", envs.VLLM_V41_KEYS6, ("VLLM_V41_STEP_ROPE",)),
        ("VLLM_V41_CHOOSE6", envs.VLLM_V41_CHOOSE6, _CHOOSE_NEEDS),
        ("VLLM_V41_LATE6", envs.VLLM_V41_LATE6, _LATE_NEEDS),
        ("VLLM_V41_UNIT6", envs.VLLM_V41_UNIT6, ("VLLM_V41_LATE6",)),
        ("VLLM_V41_ROUTE4", envs.VLLM_V41_ROUTE4, _ROUTE_NEEDS),
    ):
        missing = [n for n in needs if on and not getattr(envs, n)]
        if missing:
            raise ValueError(f"{name} needs {', '.join(missing)}")
        if on:
            logger.info("%s=1 active", name)
    if torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError("V4.1's six-row launches need SM70")
    from .draft_chain import ops

    ops()  # loads the library; a missing or altered one fails the boot
    if envs.VLLM_V41_SETTLE6:
        _work = (
            torch.empty(ROWS, 20, 26, dtype=torch.float32, device=device),
            torch.zeros(ROWS // 2, dtype=torch.int32, device=device),
        )
    if envs.VLLM_V41_SLIM_ATTEND6:
        from vllm.model_executor.kernels import v41slima_bind

        v41slima_bind._library()  # a missing or changed library stops the boot
    if envs.VLLM_V41_SLIM_SETTLE6:
        from vllm.model_executor.kernels import v41slims_bind

        v41slims_bind._library()
    if envs.VLLM_V41_DOWN_Q5:
        if envs.VLLM_V41_DOWN6:
            raise ValueError("VLLM_V41_DOWN_Q5 and VLLM_V41_DOWN6 are two forms of one multiply: choose one")
        _prepare_down(device, shared)
    if envs.VLLM_V41_DOWN6:
        from vllm.model_executor.kernels import v41down6_bind

        v41down6_bind.library()
        for expert in shared.values():
            expert.down6 = v41down6_bind.checked(expert.down_proj.weight.data)
    if envs.VLLM_V41_ASK6:
        from vllm.model_executor.kernels import v41ask6_bind

        v41ask6_bind.library()
    if envs.VLLM_V41_KEYS6:
        _prepare_keys(device, attentions)
    if envs.VLLM_V41_SPLIT_QKV6:
        from vllm.distributed import get_tp_group

        group = get_tp_group().device_communicator.ca_comm
        if group is None or group.disabled or group.split_qkv6 is None:
            raise RuntimeError("VLLM_V41_SPLIT_QKV6 needs the four-card push and its mailboxes")
        _boxes = group.split_qkv6, group.rank
    if envs.VLLM_V41_CHOOSE6:
        from vllm.model_executor.kernels import v41choose6_bind

        if envs.VLLM_V41_ROUTE4:
            raise ValueError("VLLM_V41_CHOOSE6 and VLLM_V41_ROUTE4 are two routers: choose one")
        _keeps_its_scores("VLLM_V41_CHOOSE6")
        _choosing = v41choose6_bind.new_work(_host() or v41choose6_bind.library(), device)
    if envs.VLLM_V41_ROUTE4:
        from vllm.distributed import get_tp_group
        from vllm.model_executor.kernels.v41route4_bind import new_work

        _keeps_its_scores("VLLM_V41_ROUTE4")
        group = get_tp_group().device_communicator.ca_comm
        if group is None or group.disabled or group.route4 is None:
            raise RuntimeError("VLLM_V41_ROUTE4 needs the four-card push and its mailboxes")
        _router = group.route4, group.rank, new_work(device)
    if envs.VLLM_V41_TURN_ATTEND6:
        from vllm.model_executor.kernels import v41turn6_bind

        if _turner() is None:
            v41turn6_bind.library()
        _turning = v41turn6_bind.new_work(device)
    if envs.VLLM_V41_NEAR6:
        from vllm.model_executor.kernels import v41near6_bind
        from vllm.models.deepseek_v41 import attention_ops

        if not attention_ops._ATTN_FUSED:
            raise ValueError("VLLM_V41_NEAR6 has the sums of VLLM_V41_ATTN_FUSED=1")
        v41near6_bind.library()
    if envs.VLLM_V41_ATTEND6:
        _scores = (
            torch.empty(ROWS, HEADS, 640, dtype=torch.float32, device=device),
            torch.zeros(ROWS, dtype=torch.int32, device=device),
        )


def _host() -> CDLL | None:
    """With VLLM_V41_LATE6 choose6 and turn6 come from its library, where they can take a settle's rest; else from their own."""
    if not envs.VLLM_V41_LATE6:
        return None
    from vllm.model_executor.kernels import v41late6_bind

    return v41late6_bind.library()


def _turner() -> CDLL | None:
    """turn6 with its products in two sums has a library of its own, which can take a settle's rest too."""
    if not envs.VLLM_V41_TURN2:
        return _host()
    from vllm.model_executor.kernels import v41turn6_bind

    return v41turn6_bind.library(two=True)


def _take() -> Late | None:
    """What the settle before this launch has left to it."""
    global _late
    late, _late = _late, None
    return late


def nothing_left(where: str) -> None:
    """Whoever reads a settle's coefficients, or hands the rows on, comes after the launch that makes them."""
    if _late is not None:
        raise RuntimeError(f"VLLM_V41_LATE6: no launch has made the last settle's coefficients before {where}")


def _keeps_its_scores(name: str) -> None:
    """What route_topk reads for itself, and what looks at the scores, which no longer leave the launch."""
    from vllm.models.deepseek_v41 import model

    wrong = [f"{n} not {v}" for n, v in (("VLLM_V41_ROUTE_FAST", "1"), ("VLLM_V41_ROUTE_WARPS", "4")) if os.getenv(n) != v]
    wrong += [n for n, on in (("VLLM_V41_PRED_STATS", model._PRED_STATS), ("VLLM_V41_SKIP_SUBST", model._SKIP_SUBST)) if on]
    if wrong:
        raise ValueError(f"{name} cannot run with {', '.join(wrong)}")


def _prepare_keys(device: torch.device, attentions: Iterable[V41Attention]) -> None:
    """Each source layer's two projections a second time, in the order its launch reads them."""
    from vllm.model_executor.kernels.v41keys6_bind import Keys6, library, new_work

    lib, sources = library(), [a for a in attentions if hasattr(a, "compressor")]
    work = new_work(lib, device)
    for a in sources:
        c, i = a.compressor, a.indexer
        gate = c.wgate.weight if c.ratio == 2 else None
        a.keys6 = Keys6(lib, c.wkv.weight, gate, c.norm.weight, i.wk.weight, i.k_norm.weight, work)
    packs = [a.keys6.pack.numel() * 2 for a in sources if a.keys6.pack is not None]
    logger.info("VLLM_V41_KEYS6: source layers %s, %.0f MiB on this card", [a.layer for a in sources], sum(packs) / 2**20)


def _prepare_down(device: torch.device, shared: Mapping[int, V41SharedMLP]) -> None:
    """The shared experts' second matrices as codes, each checked against the FP16 matrix the loader made, which then goes."""
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.kernels.v41downq_bind import HIDDEN, WIDTH, WORDS, Matrix, library, pack, sources, whole, wide

    library()
    if envs.VLLM_V41_DOWN_WIDE:
        wide()  # a missing or changed library stops the boot
    card = get_tensor_model_parallel_rank()
    words = torch.empty(len(shared), WORDS, dtype=torch.int32, device=device)
    room = torch.empty(HIDDEN, WIDTH, dtype=torch.float16, device=device)
    for place, (layer, expert) in zip(words, shared.items(), strict=True):
        if layer not in sources:
            raise RuntimeError(f"VLLM_V41_DOWN_Q5: the loader has left no codes for layer {layer}")
        planes = pack(sources[layer], card).within(place)
        if not torch.equal(whole(planes, room).view(torch.int16).cpu(), expert.down_proj.weight.data.view(torch.int16).cpu()):
            raise RuntimeError(f"VLLM_V41_DOWN_Q5: layer {layer}'s codes do not give the loader's weights")
        expert.matrix = Matrix(planes, room)
        del expert.down_proj.weight  # nothing else multiplies by it: whoever tries finds no weight
        expert.down_proj._modules.pop("_sm70_dense_state", None)  # the dense provider's own hold on the same matrix
    sources.clear()
    held = words.numel() * 4 + room.numel() * 2
    logger.info("VLLM_V41_DOWN_Q5: %d layers, %.0f MiB on this card for %.0f", len(shared), held / 2**20, len(shared) * room.numel() * 2 / 2**20)


def ask(indexer: V41Indexer, low: Tensor, x: Tensor, angles: Tensor | None) -> tuple[Tensor, Tensor] | None:
    """The index search's queries and weights for the six rows of a target's graph; None: the indexer's own launches."""
    if not envs.VLLM_V41_ASK6 or x.shape != (ROWS, HIDDEN) or not torch.cuda.is_current_stream_capturing():
        return None
    if angles is None:
        raise RuntimeError("VLLM_V41_ASK6 needs the step's angles")
    from vllm.model_executor.kernels.v41ask6_bind import ask6

    return ask6(low, indexer.wq_b.weight, angles[:ROWS], x, indexer.weights_proj.weight)


def own_rows(attention: V41Attention, x: Tensor, positions: Tensor, valid: Tensor, store: V41PackedKV) -> tuple[Tensor, Tensor] | None:
    """A source layer's rows and keys into the store; returns both as FP16, turned. None: the caller's own launches."""
    keys6 = attention.keys6
    if keys6 is None or x.shape != (ROWS, HIDDEN) or not torch.cuda.is_current_stream_capturing():
        return None
    from vllm.model_executor.kernels.v41keys6_bind import Unfinished

    angles, layer = attention.shared.step_angles(True), attention.layer
    if angles is None:
        raise RuntimeError("VLLM_V41_KEYS6 needs the step's angles")
    pair = None
    if attention.ratio == 2:  # the slot in use has its own
        state = attention.compressor.state
        pair = Unfinished(state.partial, state.candidates, state.metadata, state.position)
    host = store.host[layer] if store.rank == 0 else None
    return keys6(x, positions, valid, angles[: ROWS + 1], pair, store.index[layer], store.hot[layer], host)


def project(runner: SmallM, x: Tensor, norm: Tensor, eps: float) -> tuple[Tensor, Tensor] | None:
    """wq_a with its norm, and wkv, for the six rows of a target's graph; None: the caller's own launches.

    The mailbox holds one launch at a time: the four-card sum after every layer's attention keeps
    two of them apart. Only a captured graph runs on all four cards alike."""
    if x.shape != (ROWS, HIDDEN) or not torch.cuda.is_current_stream_capturing():
        return None
    if _boxes is None or runner.role != "qkv" or not runner.dense6:
        raise RuntimeError("VLLM_V41_SPLIT_QKV6 runs after prepare, on Q8 wq_a and wkv in four chains")
    from vllm.model_executor.kernels.v41split_bind import qkv6

    out = tuple(torch.empty(ROWS, width, dtype=torch.float16, device=x.device) for width in runner.widths)
    qkv6(*_boxes, x.contiguous(), runner.codes, runner.scale, norm, eps, out)
    return out


def choose(ffn: V41MoE, x: Tensor) -> Choice:
    """Each row's six experts and their weights."""
    from vllm.model_executor.kernels.v41choose6_bind import Live, choose6
    from vllm.models.deepseek_v41.expert_topp import active_rule

    if _choosing is None:
        raise RuntimeError("VLLM_V41_CHOOSE6 runs after prepare")
    if ffn.scale != 1.5 or ffn.gate.temperature != 1.0 or active_rule(ffn, ROWS) is not None:
        raise ValueError("VLLM_V41_CHOOSE6: weights times 1.5, no temperature, no pruned routes")
    live = None if ffn.live is None else Live(ffn.live.input_ids, ffn.live.drafts, ffn.live.dead)
    return choose6(x.contiguous(), ffn.gate.weight, ffn.gate.bias, live, _choosing, _host(), late=_take())


@contextmanager
def scores(ffn: V41MoE, x: Tensor) -> Iterator[Tensor]:
    """What an expert layer gives its runner as the router's scores. With VLLM_V41_CHOOSE6 and the six rows of a target's
    graph the launch has chosen already: _route returns its choice, and what the runner carries there is only the weights."""
    chooses = envs.VLLM_V41_CHOOSE6 and ffn.routed is None and ffn.experts.top_k == TOP and x.shape == (ROWS, HIDDEN)
    if not chooses or not torch.cuda.is_current_stream_capturing():
        yield ffn.gate(x)
        return
    ffn.routed = choice = choose(ffn, x)
    try:
        yield choice.weights
    finally:
        ffn.routed = None


def route(ffn: V41MoE, native: NativeV41Moe, x: Tensor) -> Routes:
    """Each row's six experts, their weights and the plan of the experts' launches.

    The mailbox holds one launch at a time: the four-card sum after every layer's experts keeps two
    of them apart. Only a captured graph runs on all four cards alike."""
    from vllm.model_executor.kernels.v41route4_bind import Live, empty_routes, route6
    from vllm.models.deepseek_v41.expert_topp import active_rule

    if _router is None or not torch.cuda.is_current_stream_capturing():
        raise RuntimeError("VLLM_V41_ROUTE4 runs in the target's graphs, after prepare")
    if ffn.scale != 1.5 or ffn.gate.temperature != 1.0 or ffn.experts.top_k != TOP or active_rule(ffn, ROWS) is not None or native.cold is not None:
        raise ValueError("VLLM_V41_ROUTE4: six experts, weights times 1.5, no temperature, no pruned routes, every expert on the card")
    boxes, rank, work = _router
    live = None if ffn.live is None else Live(ffn.live.input_ids, ffn.live.drafts, ffn.live.dead)
    out = empty_routes(x.device)
    route6(boxes, rank, x.contiguous(), ffn.gate.weight, ffn.gate.bias, live, native.slot_of_expert, work, out)
    return out


def partials(ffn: V41MoE, x: Tensor) -> RoutedRows | SummedRows | UnsentRows:
    """forward_partials with the routes' sum left to settle; EXL3 has made it, or leaves it to its own launch there."""
    method = ffn.experts.quant_method
    if method.exl3_moe is not None:
        from vllm.model_executor.layers.fused_moe.experts.exl3_8r import decode, send6

        if x.shape != (ROWS, HIDDEN) or not envs.VLLM_V41_SLIM_SETTLE6:
            raise ValueError("VLLM_V41_SETTLE6 with EXL3 experts needs six rows and VLLM_V41_SLIM_SETTLE6")
        send = send6.takes(method.exl3_moe)
        method.exl3_hold = send
        try:
            with scores(ffn, x) as given:
                routed, shared = ffn.experts.forward_partials(x, given)
        finally:
            method.exl3_hold = False
        if shared is None:
            raise RuntimeError("VLLM_V41_SETTLE6: the experts gave no shared part")
        if not send:
            return SummedRows(routed, shared)
        unsent, method.exl3_unsent = method.exl3_unsent, None
        if unsent is None:
            raise RuntimeError(f"{decode.SEND}: the experts kept no routes back")
        return UnsentRows(unsent, shared)
    native = ffn.experts.quant_method.native_moe
    if x.shape != (ROWS, HIDDEN) or native is None or native.warm is not None:
        raise ValueError("VLLM_V41_SETTLE6 needs six rows and every expert on the card")
    ffn.routed = native.planned = route(ffn, native, x) if envs.VLLM_V41_ROUTE4 else None
    native.keep_routes = True
    try:
        # With its own router the scores never leave the launch; the runner only hands them on to _route.
        with scores(ffn, x) if ffn.routed is None else nullcontext(ffn.routed.weights) as given:
            routed, shared = ffn.experts.forward_partials(x, given)
    finally:
        native.keep_routes = False
        ffn.routed = native.planned = None
    weights, native.kept = native.kept, None
    if weights is None or shared is None:
        raise RuntimeError("VLLM_V41_SETTLE6: the experts gave no routes or no shared part")
    return RoutedRows(routed, weights, shared)


def settle(
    push: PushHC6, residual: Tensor, projection: Projection | RoutedRows | SummedRows | UnsentRows, post: Tensor, comb: Tensor,
    collapse: Tensor, norm: Tensor, fn: Tensor, scale: Tensor, base: Tensor, *, turns: bool = False,
) -> tuple[Tensor, Mix]:
    """PushHC6.transition; after the experts, and with SLIM_SETTLE6 after the attention too, in one launch. `turns`: turn6 makes the
    attention that follows the experts; choose6, with its switch on, follows every attention."""
    global _late
    routed = isinstance(projection, RoutedRows | SummedRows | UnsentRows)
    if not routed and not envs.VLLM_V41_SLIM_SETTLE6:
        return push.transition(residual, projection, post, comb, collapse, norm, fn, scale, base)
    if not routed and not isinstance(projection, Tensor):
        raise ValueError("VLLM_V41_SLIM_SETTLE6: after the attention one projection, not a pair")
    if _work is None or not torch.cuda.is_current_stream_capturing():
        raise RuntimeError("VLLM_V41_SETTLE6 runs in the target's graphs, after prepare")
    nothing_left("the next settle")
    if envs.VLLM_V41_LATE6 and (turns or not routed) and not isinstance(projection, RoutedRows):
        from vllm.model_executor.kernels.v41late6_bind import Half
        from vllm.model_executor.kernels.v41late6_bind import settle6 as settle_only

        x, summed = projection, None
        if isinstance(projection, SummedRows):
            x, summed = projection.shared, projection.routed
        elif isinstance(projection, UnsentRows):
            projection.routes.send(push.peers, push.rank, projection.shared)
            x = None
        out, _late = settle_only(push.peers, push.rank, x, summed, residual, post, comb, Half(collapse, norm, fn, scale, base), *_work)
        return out, tuple(_late.mix)
    out = torch.empty(ROWS, HIDDEN, dtype=torch.float16, device=push.device)
    mix = torch.empty_like(collapse), torch.empty_like(post), torch.empty_like(comb)
    if envs.VLLM_V41_SLIM_SETTLE6:
        from vllm.model_executor.kernels.v41slims_bind import settle6

        x, routes = projection, None
        if isinstance(projection, RoutedRows):
            x, routes = projection.shared, (projection.routed, projection.weights)
        elif isinstance(projection, SummedRows):
            x, routes = projection.shared, projection.routed
        elif isinstance(projection, UnsentRows):
            projection.routes.send(push.peers, push.rank, projection.shared)
            x = None
        settle6(push.peers, push.rank, x, routes, residual, post, comb, fn, collapse, norm, scale, base, out, *mix, *_work)
        return out, mix
    if not isinstance(projection, RoutedRows):
        raise ValueError("v41dk23's settle6 takes a row's six routes, not their sum")
    torch.ops.v41dk23.settle6(
        push.peers, push.rank, projection.shared, projection.routed, projection.weights, residual,
        post, comb, fn, collapse, norm, scale, base, out, *mix, *_work,
    )
    return out, mix


def attend(
    query: Tensor, positions: Tensor, valid: Tensor, sink: Tensor, angles: Tensor | None,
    arguments: dict[str, Any],
) -> Tensor | None:
    """attend_paged_latents' arguments -> FP16 [6, 16, 512] as attn_post leaves it, the rows' own
    keys in the ring. None: not six rows, no ring, or no chosen keys; the caller goes on."""
    if query.shape != (ROWS, HEADS, 512) or not {"packed", "window_ring"} <= arguments.keys():
        return None
    store, source = arguments["packed"]
    if _scores is None or angles is None or not store.direct_decode:
        raise RuntimeError("VLLM_V41_ATTEND6 needs prepare, the step's angles and every key on the card")
    out = torch.empty_like(query)
    if envs.VLLM_V41_SLIM_ATTEND6:
        from vllm.model_executor.kernels.v41slima_bind import attend6
    else:
        attend6 = torch.ops.v41dk23.attend6
    attend6(
        query, arguments["window_ring"], arguments["window_values"], positions, valid,
        arguments["topk"], store.hot[source], sink, angles, arguments["ratio"], True, *_scores, out,
    )
    return out


def turns(attention: V41Attention, tokens: int) -> bool:
    """Whether this step's attention starts from wq_b's queries and wkv's rows as they are: what attend takes, known before the projections."""
    ring = attention.ring_window or attention.anchor_ring
    if not envs.VLLM_V41_TURN_ATTEND6 or tokens != ROWS or not ring or not attention.ratio or attention.shared.store is None:
        return False
    return torch.cuda.is_current_stream_capturing()


def turn_and_attend(attention: V41Attention, high: Tensor, low: Tensor, positions: Tensor, valid: Tensor, angles: Tensor | None, arguments: dict[str, Any]) -> tuple[Tensor, Tensor]:
    """attend from what wq_b and wkv wrote; with it the rows' own window keys, good until the next launch."""
    from vllm.model_executor.kernels.v41turn6_bind import EPS, Keys, turn6

    store, source = arguments["packed"]
    if _turning is None or angles is None or not store.direct_decode or attention.kv_norm.eps != EPS:
        raise RuntimeError("VLLM_V41_TURN_ATTEND6 needs prepare, the step's angles, every key on the card and the norm's 1e-20")
    keys = Keys(arguments["window_ring"], store.hot[source], arguments["topk"], arguments["ratio"])
    out = turn6(
        high, low, attention.kv_norm.weight, positions, valid, angles[:ROWS], keys, attention.attn_sink, _turning, _turner(), late=_take(),
    )  # fmt: skip
    return out, _turning.made[:ROWS]


def near(attention: V41Attention, tokens: int) -> bool:
    """Whether NEAR6 makes this step's attention: a layer that picks no keys, the six rows of a target's graph."""
    if not envs.VLLM_V41_NEAR6 or tokens != ROWS or attention.ratio or attention.shared.floor:
        return False
    return torch.cuda.is_current_stream_capturing()


def attend_near(attention: V41Attention, high: Tensor, low: Tensor, positions: Tensor, valid: Tensor, metadata: V41CacheMetadata) -> Tensor:
    """From what wq_b and wkv wrote to what wo_a reads; the rows' own keys lie in the ring or in their pages after it."""
    from vllm.model_executor.kernels.v41near6_bind import EPS, Pages, near6

    angles = attention.shared.step_angles(False)
    if angles is None or attention.kv_norm.eps != EPS:
        raise RuntimeError("VLLM_V41_NEAR6 needs the step's angles and the norm's 1e-20")
    if attention.ring_window:
        before = attention.window_ring
    else:
        before = Pages(attention.window_cache.kv_cache, metadata.block_table)
        if before.cache.shape[1] != metadata.block_size:
            raise RuntimeError(f"VLLM_V41_NEAR6: pages of {before.cache.shape[1]} rows for blocks of {metadata.block_size} positions")
    return near6(high, low, attention.kv_norm.weight, positions, valid, angles[:ROWS], before, attention.attn_sink)
