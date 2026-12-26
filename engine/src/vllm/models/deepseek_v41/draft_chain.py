# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_DRAFT_CHAIN=1: the drafter's three layers on their own SM70 kernels.

The drafter guesses five tokens; the target checks every one. So its rounding decides how
many guesses are kept and never which token is written. The chain keeps the model's
arithmetic (FP16 operands, FP32 sums, FP32 residual, the same QDQ and rotation) and changes
how it is launched:

* block-FP8 matrices on tensor cores from their own bytes (dense8), several a launch;
* one window attention over the 128 + 5 keys that all rows and heads share;
* the target's expert kernels at fifteen routes, the router beside the shared expert;
* one launch for the four-card sum and the hyper-connection mix (mailboxes in shared
  memory, after PUSH_HC6), one for the next half's input.

Five rows, TP4, SM70. Prompt rows and context keys keep the code they had.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from torch import Tensor, nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41 import draft_gemv
from vllm.models.deepseek_v41.draft_pack import pack_dense8, pack_experts

logger = init_logger(__name__)

ROWS = 5
ROUTES = 3 * ROWS
HIDDEN = 5120
INNER = 576
CHUNKS = 80
MAILBOX_BYTES = CHUNKS * 4 + 2 * 4 * ROWS * HIDDEN * 4
Packed = tuple[Tensor, Tensor]
Experts = tuple[Tensor, Tensor, Tensor]


@cache
def ops():
    """Load the library once. A missing or altered file fails the boot."""
    import vllm.model_executor.kernels as kernels

    path = Path(kernels.__file__).with_name("v41dk23_ops.so")
    expected = path.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"V4.1 draft chain: library digest mismatch at {path}")
    torch.ops.load_library(str(path))
    return torch.ops.v41dk23


def pack_layer_experts(layer: nn.Module) -> None:
    """Before the generic conversion: this layer's experts in the chain's order."""
    layer.v41_draft_up = pack_experts(layer.w13_weight.data, layer.w13_weight_scale.data)
    layer.v41_draft_down = pack_experts(layer.w2_weight.data, layer.w2_weight_scale.data)


def is_draft_layer(layer: nn.Module) -> bool:
    return (int(layer.global_num_experts), int(layer.top_k)) == (128, 3)


def _linear(module: nn.Module, others_read_it: bool = False) -> Packed:
    packed = pack_dense8(module.weight.data, module.weight_scale_inv.data)
    if others_read_it or not envs.VLLM_V41_DRAFT_ONE_FORM:
        return packed
    # The chain answers every call of the model, so nothing else multiplies by this
    # matrix. Whoever tries finds no weight. The copies lie where it lay: no hole.
    draft_gemv.drop_counters(module.weight)
    del module.weight, module.weight_scale_inv
    codes, scales = packed
    return codes.clone(), scales.clone()


@dataclass(frozen=True)
class Mix:
    """One half's hyper-connection coefficients and the norm of its input."""

    fn: Tensor
    scale: Tensor
    base: Tensor
    norm: Tensor

    @classmethod
    def of(cls, block: nn.Module, half: str) -> Mix:
        fn, scale, base = (getattr(block, f"hc_{half}_{k}").data for k in ("fn", "scale", "base"))
        return cls(fn, scale, base, getattr(block, f"{half}_norm").weight.data)


@dataclass(frozen=True)
class Layer:
    attn: Mix
    ffn: Mix
    wq_a: Packed
    wkv: Packed
    wq_b: Packed
    wo_a: tuple[Packed, Packed]
    wo_b: Packed
    q_norm: Tensor
    kv_norm: Tensor
    sink: Tensor
    gate: Tensor
    bias: Tensor
    shared_up: tuple[Packed, Packed]
    shared_down: Packed
    up: Experts
    down: Experts
    window: nn.Module

    @classmethod
    def of(cls, block: nn.Module) -> Layer:
        a, f = block.attn, block.ffn
        if a.heads != 16 or a.groups != 2:
            raise ValueError(f"V4.1 draft chain: {a.heads} heads in {a.groups} groups")
        if f.scale != 1.5 or f.gate.temperature != 1.0:
            raise ValueError(f"V4.1 draft chain: router scale {f.scale}, {f.gate.temperature}")
        codes, scales = _linear(a.wo_a)
        half = len(codes) // 2
        (experts,) = (m for m in f.modules() if hasattr(m, "v41_draft_up"))
        shared = f.shared_experts
        return cls(
            Mix.of(block, "attn"),
            Mix.of(block, "ffn"),
            _linear(a.wq_a),
            _linear(a.wkv, others_read_it=True),  # the keys of the prompt and of kept tokens
            _linear(a.wq_b),
            ((codes[:half], scales[:half]), (codes[half:], scales[half:])),
            _linear(a.wo_b),
            a.q_norm.weight.data,
            a.kv_norm.weight.data,
            a.attn_sink.data.contiguous(),
            f.gate.weight.data.float().contiguous(),
            f.gate.bias.data.float().contiguous(),
            (_linear(shared.gate_proj), _linear(shared.up_proj)),
            _linear(shared.down_proj),
            experts.v41_draft_up,
            experts.v41_draft_down,
            a.window_cache,
        )


@dataclass(frozen=True)
class Balance:
    """What one mix leaves for the next two steps."""

    pre: Tensor
    post: Tensor
    comb: Tensor


class Settle5:
    """VLLM_V41_DRAFT_SETTLE5=1: ``DraftChain._step`` in one launch (kernels/v41settle5/settle5.cu), in the chain's own mailboxes."""

    def __init__(self, rank: int, boxes: list[int], device: torch.device, library=None) -> None:
        from vllm.model_executor.kernels import v41settle5_bind as s5

        if s5.MAILBOX_BYTES != MAILBOX_BYTES:
            raise ValueError("VLLM_V41_DRAFT_SETTLE5: another mailbox")
        self.s5, self.rank, self.boxes, self.device = s5, rank, boxes, device
        self.library = s5.library() if library is None else library
        self.sums = torch.zeros(s5.CHUNKS, s5.KINDS, dtype=torch.float32, device=device)
        self.arrived = torch.zeros(1, dtype=torch.int32, device=device)

    def __call__(self, kind: int, x: Tensor, shared: Tensor | None, residual: Tensor, ended: Balance, mix: Mix | None,
                 norm: Tensor) -> tuple[Tensor | None, Tensor | None, Balance | None]:
        """The next input (None after the last step), the collapsed rows (the last step's only), the next weights."""
        rows, wide = (ROUTES if kind == 2 else ROWS), (ROWS, HIDDEN)
        if (kind == 2) != (shared is not None) or tuple(x.shape) != (rows, HIDDEN) or tuple(residual.shape) != (ROWS, 4, HIDDEN):
            raise ValueError(f"VLLM_V41_DRAFT_SETTLE5: step {kind} of {tuple(x.shape)} into {tuple(residual.shape)}")
        f32 = torch.float32
        given = [("x", x, torch.float16, 16), ("shared", shared, torch.float16, 16), ("residual", residual, f32, 16), ("norm", norm, f32, 16)]
        given += [(name, t, f32, 4) for name, t in vars(ended).items()]
        given += [] if mix is None else [("fn", mix.fn, f32, 16), ("scale", mix.scale, f32, 4), ("base", mix.base, f32, 4)]
        for name, t, dtype, place in given:
            if t is not None and (t.dtype != dtype or not t.is_contiguous() or t.data_ptr() % place):
                raise ValueError(f"VLLM_V41_DRAFT_SETTLE5: {name} {tuple(t.shape)} {t.dtype} is not aligned and contiguous")
        new = lambda *shape, dtype=f32: torch.empty(shape, dtype=dtype, device=self.device)  # noqa: E731
        at = lambda t: None if t is None else t.data_ptr()  # noqa: E731
        out, hidden, after = None, None, None
        if mix is None:
            hidden = new(*wide)
        else:
            out, after = new(*wide, dtype=torch.float16), Balance(new(ROWS, 4), new(ROWS, 4), new(ROWS, 4, 4))
        a = self.s5.Args(
            box=(self.s5._P * 4)(*(self.boxes if kind else (None,) * 4)), rank=self.rank, x=at(x), shared=at(shared), residual=at(residual),
            post=at(ended.post), comb=at(ended.comb), pre=at(ended.pre), norm=at(norm), hidden=at(hidden), out=at(out), sums=at(self.sums), arrived=at(self.arrived),
        )  # fmt: skip
        if mix is not None and after is not None:
            a.fn, a.scale, a.base = at(mix.fn), at(mix.scale), at(mix.base)
            a.pre_next, a.post_next, a.comb_next = at(after.pre), at(after.post), at(after.comb)
        stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None
        if code := self.library.settle5(a, stream):
            raise RuntimeError(f"VLLM_V41_DRAFT_SETTLE5: CUDA error {code}")
        return out, hidden, after


class Attend5:
    """VLLM_V41_DRAFT_ATTEND5=1: ``DraftChain._attention`` in one launch (kernels/v41attend5/attend5.cu)."""

    def __init__(self, rope: Tensor, library=None) -> None:
        from vllm.model_executor.kernels import v41attend5_bind as a5

        self.a5, self.device = a5, rope.device
        self.library = a5.library() if library is None else library
        if rope.dtype != torch.float32 or rope.dim() != 2 or rope.shape[1] != 64 or not rope.is_contiguous():
            raise ValueError(f"VLLM_V41_DRAFT_ATTEND5: a rotation table of {tuple(rope.shape)} {rope.dtype}")
        self.rope = rope  # its last row holds the frequencies
        wide = {"qa": 1280, "kv": 512, "keys": 512, "q": 8192, "seen": 8192, "low": 2048}
        self.rooms = {name: torch.empty(ROWS, wide[name], dtype=torch.float16, device=self.device) for name in a5.ROOMS}
        self.turn = torch.empty(ROWS, 64, dtype=torch.float32, device=self.device)
        self.scores = torch.empty(ROWS, 16, 4, 160, dtype=torch.float32, device=self.device)
        self.arrived = torch.zeros(1, dtype=torch.int32, device=self.device)

    def __call__(self, layer: Layer, x: Tensor, positions: Tensor, metadata) -> Tensor:
        cache, table, slots, block = layer.window.kv_cache, metadata.block_table, metadata.slot_mapping[:ROWS], int(metadata.block_size)
        f16, f32, i64 = torch.float16, torch.float32, torch.int64
        out = torch.empty(ROWS, HIDDEN, dtype=f16, device=self.device)
        given = {
            "x": (x, f16, (ROWS, HIDDEN)), "q_norm": (layer.q_norm, f32, (1280,)), "k_norm": (layer.kv_norm, f32, (512,)), "sink": (layer.sink, f32, (16,)),
            "positions": (positions, i64, (ROWS,)), "slots": (slots, i64, (ROWS,)), "table": (table, torch.int32, tuple(table.shape)),
        }  # fmt: skip
        for name, (t, dtype, shape) in given.items():
            if t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous() or t.device != self.device:
                raise ValueError(f"VLLM_V41_DRAFT_ATTEND5: {name} {tuple(t.shape)} {t.dtype} on {t.device}")
        if cache.dtype != f16 or cache.dim() < 2 or cache.stride(0) % 8 or cache.stride(0) < block * 512 or cache.data_ptr() % 16 or x.data_ptr() % 16:
            raise ValueError(f"VLLM_V41_DRAFT_ATTEND5: a cache of {tuple(cache.shape)} {cache.dtype} in pages of {block}")
        a = self.a5.Args(stride=cache.stride(0), length=self.rope.shape[0] - 1, block=block)
        matrices = (layer.wq_a, layer.wkv, layer.wq_b, *layer.wo_a, layer.wo_b)
        for name, (codes, scales) in zip(self.a5.MATRICES, matrices, strict=True):
            setattr(a, f"{name}_codes", codes.data_ptr())
            setattr(a, f"{name}_scales", scales.data_ptr())
        rest = {"rope": self.rope, "cache": cache, "out": out, "turn": self.turn, "scores": self.scores, "arrived": self.arrived, **self.rooms}
        for name, t in ({n: t for n, (t, _, _) in given.items()} | rest).items():
            setattr(a, name, t.data_ptr())
        stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None
        if code := self.library.attend5(a, stream):
            raise RuntimeError(f"VLLM_V41_DRAFT_ATTEND5: CUDA error {code}")
        return out


class Down5:
    """VLLM_V41_DRAFT_DOWN5=1: the last three launches of ``DraftChain._experts`` in one (kernels/v41down5/down5.cu)."""

    def __init__(self, device: torch.device, library=None) -> None:
        from vllm.model_executor.kernels import v41down5_bind as d5

        self.d5, self.device = d5, device
        self.library = d5.library() if library is None else library

    def __call__(self, layer: Layer, both: Tensor, probs: Tensor, perm: Tensor, groups: Tensor, off: Tensor) -> Tensor:
        """[20, 1152] gates and ups, routes first, to the experts' [20, 5120]."""
        i32, f16, f32 = torch.int32, torch.float16, torch.float32
        out = torch.empty(ROUTES + ROWS, HIDDEN, dtype=f16, device=self.device)
        (code, scale, factor), (shared, shared_scale) = layer.down, layer.shared_down
        given = {
            "both": (both, f16, (ROUTES + ROWS) * 2 * INNER), "weight": (probs, f32, ROUTES), "perm": (perm, i32, ROUTES), "ids": (groups, i32, ROUTES),
            "off": (off, i32, ROUTES + 1), "code": (code, torch.uint8, len(factor) * HIDDEN * INNER // 2), "scale": (scale, torch.uint8, len(factor) * HIDDEN * INNER // 32),
            "factor": (factor, f32, len(factor)), "shared": (shared, torch.uint8, HIDDEN * INNER), "shared_scale": (shared_scale, torch.uint8, HIDDEN * INNER // 1024),
            "out": (out, f16, (ROUTES + ROWS) * HIDDEN),
        }  # fmt: skip
        for name, (t, dtype, count) in given.items():
            if t.dtype != dtype or t.numel() != count or not t.is_contiguous() or t.device != self.device or t.data_ptr() % 16 and name in ("shared", "out", "both"):
                raise ValueError(f"VLLM_V41_DRAFT_DOWN5: {name} {tuple(t.shape)} {t.dtype} on {t.device}")
        stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None
        if code_ := self.library.down5(self.d5.Args(**{name: t.data_ptr() for name, (t, _, _) in given.items()}), stream):
            raise RuntimeError(f"VLLM_V41_DRAFT_DOWN5: CUDA error {code_}")
        return out


class DraftChain:
    """V41DraftModel.forward for one request's five rows."""

    def __init__(self, model: nn.Module, rank: int, boxes: list[int]) -> None:
        if len(boxes) != 4 or len(set(boxes)) != 4 or any(b % 16 or not b for b in boxes):
            raise ValueError("V4.1 draft chain needs four aligned shared buffers")
        self.op = ops()
        if envs.VLLM_V41_DRAFT_SLIM5:
            from vllm.model_executor.kernels import v41draft5_bind

            self.op = v41draft5_bind.small(self.op)
        self.rank, self.boxes = rank, boxes
        self.layers = [Layer.of(block) for block in model.layers]
        self.norm, self.rope = model.norm.weight.data, model.rope
        device = self.norm.device
        self.device = device
        self.first = torch.zeros(ROWS, 4, dtype=torch.float32, device=device)
        self.first[:, 0] = 1
        self.count = torch.zeros(1, dtype=torch.int32, device=device)
        self.op.mailbox_reset(boxes[rank], MAILBOX_BYTES)
        self.one: Settle5 | None = Settle5(rank, boxes, device) if envs.VLLM_V41_DRAFT_SETTLE5 else None
        self.whole: Attend5 | None = Attend5(self.rope) if envs.VLLM_V41_DRAFT_ATTEND5 else None
        self.end: Down5 | None = Down5(device) if envs.VLLM_V41_DRAFT_DOWN5 else None
        self.ask_once = False  # VLLM_V41_TAIL6: layers with one slot map share its answer
        self._resident: dict[int, Tensor] = {}

    def _new(self, *shape: int, dtype: torch.dtype = torch.float16) -> Tensor:
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _dense(self, outs: list[Tensor], xs: list[Tensor], weights: list[Packed]) -> None:
        self.op.dense8(outs, xs, [w[0] for w in weights], [w[1] for w in weights])

    def _step(self, kind: int, x: Tensor, shared: Tensor | None, residual: Tensor,
              ended: Balance, mix: Mix | None, norm: Tensor) -> tuple[Tensor, Tensor, Balance | None]:
        """Sum, mix, and the next input. mix None: the drafter's last step."""
        if self.one is not None:
            return self.one(kind, x, shared, residual, ended, mix, norm)
        f32 = torch.float32
        collapsed, sums = self._new(ROWS, HIDDEN, dtype=f32), self._new(ROWS, 26, CHUNKS, dtype=f32)
        out = self._new(ROWS, HIDDEN)
        after = None if mix is None else Balance(
            self._new(ROWS, 4, dtype=f32), self._new(ROWS, 4, dtype=f32), self._new(ROWS, 4, 4, dtype=f32)
        )
        self.op.transition(
            kind, self.boxes if kind else [], self.rank, x, shared, residual,
            ended.post, ended.comb, ended.pre,
            *((None,) * 3 if mix is None else (mix.fn, mix.scale, mix.base)),
            norm, collapsed, sums, out,
            *((None,) * 3 if after is None else (after.pre, after.post, after.comb)),
        )
        return out, collapsed, after

    def _writable(self, slots: Tensor) -> Tensor:
        """Which draft rows have a slot."""
        if not self.ask_once:
            return slots >= 0
        if slots.data_ptr() not in self._resident:
            self._resident[slots.data_ptr()] = slots >= 0
        return self._resident[slots.data_ptr()]

    def _attention(self, layer: Layer, x: Tensor, positions: Tensor) -> Tensor:
        if self.whole is not None and (metadata := layer.window.metadata()) is not None:
            return self.whole(layer, x, positions, metadata)
        qa, kv = self._new(ROWS, 1280), self._new(ROWS, 512)
        self._dense([qa, kv], [x, x], [layer.wq_a, layer.wkv])
        qn, keys = torch.empty_like(qa), torch.empty_like(kv)
        turn = self._new(ROWS, 64, dtype=torch.float32)
        self.op.prepare(qa, kv, layer.q_norm, layer.kv_norm, positions, self.rope, qn, keys, turn)
        q, seen = self._new(ROWS, 8192), self._new(ROWS, 8192)
        self._dense([q], [qn], [layer.wq_b])
        metadata = layer.window.metadata()
        if metadata is None:  # the allocation dry run has no cache: no key, no output
            seen.zero_()
        else:
            self.op.attend(q, keys, turn, positions, self._writable(metadata.slot_mapping[:ROWS]),
                           layer.window.kv_cache, metadata.block_table, layer.sink,
                           metadata.block_size, seen)
        low, out = self._new(ROWS, 2048), self._new(ROWS, HIDDEN)
        self._dense([low[:, :1024], low[:, 1024:]], [seen[:, :4096], seen[:, 4096:]], list(layer.wo_a))
        self._dense([out], [low], [layer.wo_b])
        return out

    def _experts(self, layer: Layer, x: Tensor) -> tuple[Tensor, Tensor]:
        """Rows 0..14 are routes, 15..19 the shared expert, in every buffer."""
        i32 = torch.int32
        both = self._new(ROUTES + ROWS, 2 * INNER)
        logits, probs = self._new(ROWS, 128, dtype=torch.float32), self._new(ROWS, 3, dtype=torch.float32)
        perm, groups, off = (self._new(n, dtype=i32) for n in (ROUTES, ROUTES, ROUTES + 1))
        gate, up = layer.shared_up
        tail = both[ROUTES:]
        self.op.open(x, layer.gate, layer.bias, [tail[:, :INNER], tail[:, INNER:]],
                     [gate[0], up[0]], [gate[1], up[1]], logits, probs, perm, groups, off, self.count)
        self.op.expert(False, x, *layer.up, perm, groups, off, both[:ROUTES])
        if self.end is not None:
            out = self.end(layer, both, probs, perm, groups, off)
            return out[:ROUTES], out[ROUTES:]
        mid, out = self._new(ROUTES + ROWS, INNER), self._new(ROUTES + ROWS, HIDDEN)
        self.op.swiglu(both, probs.view(-1), mid)
        self.op.expert(True, mid[:ROUTES], *layer.down, perm, groups, off, out[:ROUTES])
        self._dense([out[ROUTES:]], [mid[ROUTES:]], [layer.shared_down])
        return out[:ROUTES], out[ROUTES:]

    def __call__(self, embeddings: Tensor, positions: Tensor) -> Tensor:
        """[5, 5120] embeddings to the collapsed FP32 hidden rows, before the last norm."""
        if embeddings.shape != (ROWS, HIDDEN) or positions.shape != (ROWS,):
            raise ValueError(f"V4.1 draft chain takes {ROWS} rows, got {tuple(embeddings.shape)}")
        self._resident.clear()
        residual = self._new(ROWS, 4, HIDDEN, dtype=torch.float32)
        layers = self.layers
        start = Balance(self.first, self.first, self.first[:, :, None].expand(-1, -1, 4).contiguous())
        x, _, mix = self._step(0, embeddings.half().contiguous(), None, residual, start,
                               layers[0].attn, layers[0].attn.norm)
        for i, layer in enumerate(layers):
            x, _, mix = self._step(1, self._attention(layer, x, positions), None, residual, mix,
                                   layer.ffn, layer.ffn.norm)
            routed, shared = self._experts(layer, x)
            after = layers[i + 1].attn if i + 1 < len(layers) else None
            x, hidden, mix = self._step(2, routed, shared, residual, mix, after,
                                        self.norm if after is None else after.norm)
        self._resident.clear()  # in a graph their memory belongs to it
        return hidden


def build(model: nn.Module) -> DraftChain:
    """Once per last-stage worker, after the weights are in place."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    group = get_tp_group()
    if group.world_size != 4 or torch.cuda.get_device_capability() != (7, 0):
        raise ValueError("V4.1 draft chain needs four SM70 cards in one tensor-parallel group")
    if group.device_communicator.ca_comm is None or group.device_communicator.ca_comm.disabled:
        raise ValueError("V4.1 draft chain needs direct access between the four cards")
    boxes = CustomAllreduce.create_shared_buffer(MAILBOX_BYTES, group=group.cpu_group)
    chain = DraftChain(model, group.rank_in_group, boxes)
    group.barrier()  # nobody may write into a mailbox before its owner has emptied it
    logger.info("V4.1 draft chain active: three draft layers on v41dk23, rank %d", chain.rank)
    if chain.one is not None:
        logger.info("VLLM_V41_DRAFT_SETTLE5=1 active (rank %d)", chain.rank)
    if chain.whole is not None:
        logger.info("VLLM_V41_DRAFT_ATTEND5=1 active (rank %d)", chain.rank)
    if chain.end is not None:
        logger.info("VLLM_V41_DRAFT_DOWN5=1 active (rank %d)", chain.rank)
    if envs.VLLM_V41_DRAFT_ONE_FORM:
        logger.info("VLLM_V41_DRAFT_ONE_FORM=1 active (rank %d)", chain.rank)
    return chain
