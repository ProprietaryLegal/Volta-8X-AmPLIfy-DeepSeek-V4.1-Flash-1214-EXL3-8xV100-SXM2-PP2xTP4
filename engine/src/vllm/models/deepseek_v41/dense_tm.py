# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 dense projections on the TurboMind route.

Selected Q5_K/Q8_0 linears move from original GGUF blocks to the TurboMind
segment planes after loading (the original bytes are released, so there is
one resident copy). Prefill keeps the prepared projection (canonical restore
plus GEMM); M<=8 decode runs the dmv13 small-M kernel on the same planes,
with same-input projections merged into one launch.
"""

from __future__ import annotations

import os
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41 import multi_rows

logger = init_logger(__name__)

ENABLED = envs.VLLM_V41_DENSE_TM == "1"
MAX_M = 8
_PREFILL_WOA_BATCHED = envs.VLLM_V41_PREFILL_WOA_BATCHED == "1"
WO_A_BATCHED_4K_KNOB = "VLLM_V41_WO_A_BATCHED_4K"
WO_A_BATCHED_4K_ROWS = frozenset((4092, 4096))
_wo_a_4k_value = os.environ.get(WO_A_BATCHED_4K_KNOB, "0")
if _wo_a_4k_value not in ("0", "1"):
    raise ValueError(f"{WO_A_BATCHED_4K_KNOB} must be 0 or 1, got {_wo_a_4k_value!r}")
WO_A_BATCHED_4K_ENABLED = _wo_a_4k_value == "1"
_WO_A_OWN = envs.VLLM_V41_WO_A_OWN
# wo_a of a prompt step at every row count above 64 as full chunks multiply it.
WO_A_BLAS = envs.VLLM_V41_WO_A_BLAS
WO_A_PLACE = envs.VLLM_V41_WO_A_PLACE
if WO_A_PLACE and not WO_A_BLAS:
    raise ValueError("VLLM_V41_WO_A_PLACE=1 requires VLLM_V41_WO_A_BLAS=1")
_TYPES = {8, 13}  # Q8_0, Q5_K
# Chunks of 8 rows per launch inside a multi-request step
# (multi_rows.MAX_ROWS = 24 rows); split-K partials/counters are per chunk.
_CHUNKS = (multi_rows.MAX_ROWS + 7) // 8 if multi_rows.ENABLED else 1


def _segment_shapes(model, extra=()):
    shapes = set()
    for layer in _targets(model, extra):
        for module in layer:
            q = getattr(module, "qweight", None)
            t = getattr(getattr(module, "qweight_type", None), "weight_type", None)
            if q is None or t not in _TYPES or q.ndim != 2:
                continue
            from vllm.transformers_utils.gguf_tensor_reader import quant_size

            block, size = quant_size(t)
            shapes.add((q.shape[1] // size * block, q.shape[0]))
    return shapes


def _blocks(model):
    """This pipeline stage's decoder layers (the others are PPMissingLayer)."""
    first = getattr(model, "replica_start", model.start_layer)
    return [model.layers[i] for i in range(first, model.end_layer)]


def _roles(model, extra=()):
    """(role, group) per decoder layer; each group of linears shares one input.

    The role names key VLLM_V41_DMV_X_CONFIG overrides.
    """
    for group in extra:
        yield "extra", group
    for block in _blocks(model):
        attn = block.attn
        yield "qkv", (attn.wq_a, attn.wkv)
        yield "q_b", (attn.wq_b,)
        yield "wo_a", (attn.wo_a,)
        yield "wo_b", (attn.wo_b,)
        shared = block.ffn.shared_experts
        yield "shared", (shared.gate_proj, shared.up_proj)
        engram = getattr(block, "engram", None)
        if engram is not None and hasattr(engram, "wkv"):
            yield "engram", (engram.wkv,)
    # The next stage's first-layer Engram, applied at the end of this stage
    # (contract.StagePlan.tail_engram): the same projection, the same role.
    tail = getattr(model, "tail_engram", None)
    if tail is not None:
        yield "engram", (tail.wkv,)


def _targets(model, extra=()):
    """Groups of linears per decoder layer; each group shares one input."""
    for _, group in _roles(model, extra):
        yield group


def _convert(module) -> bool:
    """Original GGUF storage -> one prepared TurboMind segment projection."""
    method = module.quant_method
    q = module.qweight
    t = module.qweight_type.weight_type
    if (
        t not in _TYPES
        or q.ndim != 2
        or q.dtype != torch.uint8
        or getattr(method, "canonical_projections", ())
        or getattr(method, "layout", None) is not None
        or q.shard_id
    ):
        return False
    from vllm.model_executor.layers.quantization.gguf_turbomind import (
        prepare_gguf_projections,
    )

    projections = prepare_gguf_projections(
        [(q.data, t)], torch.float16, True, method.prefill_min_m
    )
    if len(projections) != 1 or not hasattr(projections[0], "segment_format"):
        return False
    module.gguf_tm_projections = torch.nn.ModuleList(projections)
    method.canonical_projections = module.gguf_tm_projections
    method.v41_q5_hmma = False
    method.max_dequant_bytes = 0
    from vllm.model_executor.utils import set_weight_attrs

    empty = torch.nn.Parameter(
        torch.empty(0, dtype=torch.uint8, device=q.device), False
    )
    set_weight_attrs(empty, vars(q))
    module.register_parameter("qweight", empty)
    return True


def _planes(projection, tile0, tile1):
    from vllm.model_executor.layers.quantization import gguf_dmv13_dense as dense

    k = projection.kernel.config.partition_weight_shape[0]
    fmt = projection.segment_format
    groups = (k + 127) // 128
    strides = (
        groups * 2048 * (2 if fmt == dense.Q8 else 1),
        groups * 512 * (2 if fmt == dense.Q6K else 1)
        if fmt in (dense.Q5K, dense.Q6K)
        else 0,
        groups * 512,
    )
    tensors = (projection.codes, projection.segment_high, projection.stats)
    return [t[tile0 * s : tile1 * s] for t, s in zip(tensors, strides)]


_TARGET_CTAS = int(envs.VLLM_V41_DMV_CTAS)
# (k, widths) -> (warps, tp, split) overrides from the dmv13 sweep.
_SMALL_M_CONFIG: Any = {}
_GROUP_VIEWS = envs.VLLM_V41_WOA_VIEWS == "1"

# VLLM_V41_DMV_X: run the runners on the v41k dmv13_x kernel. With
# no VLLM_V41_DMV_X_CONFIG override the warps/split are dmv13's, so outputs
# are bit-identical; an override (warps, split, acc) changes the FP32
# summation order and needs the near-tie gate.
_DMV_X = envs.VLLM_V41_DMV_X == "1"
_X_ROLES = ("qkv", "q_b", "wo_a", "wo_b", "shared", "head", "engram", "extra")
_X_FORMATS = (1, 4)  # gguf_dmv13_dense Q5K, Q8
_X_READY: dict = {}


def parse_x_config(text):
    """'role=warps,split,acc;...' -> {role: (warps, split, acc)}."""
    config = {}
    for item in filter(None, (part.strip() for part in text.split(";"))):
        role, _, values = item.partition("=")
        role = role.strip()
        try:
            warps, split, acc = (int(v) for v in values.split(","))
        except ValueError:
            raise ValueError(f"VLLM_V41_DMV_X_CONFIG: bad entry {item!r}") from None
        if role not in _X_ROLES or warps not in (2, 4, 8):
            raise ValueError(f"VLLM_V41_DMV_X_CONFIG: bad entry {item!r}")
        if not 1 <= split <= 8 or acc not in (1, 2):
            raise ValueError(f"VLLM_V41_DMV_X_CONFIG: bad entry {item!r}")
        config[role] = (warps, split, acc)
    return config


_X_CONFIG = parse_x_config(envs.VLLM_V41_DMV_X_CONFIG)


def _x_ready():
    if "ok" not in _X_READY:
        from vllm.model_executor.layers.quantization.gguf_v41_moe import (
            _expert_major_ready,
        )

        _X_READY["ok"] = bool(
            _expert_major_ready() and hasattr(torch.ops.v41k, "dmv13_x")
        )
        if not _X_READY["ok"]:
            logger.warning(
                "VLLM_V41_DMV_X=1 but the loaded v41k library has no dmv13_x "
                "(rebuild v41k); dense projections stay on dmv13"
            )
    return _X_READY["ok"]


def default_config(k, widths):
    """dmv13's (warps, tp, split) for one launch over `widths` rows at K=k."""
    tiles = sum((w + 31) // 32 for w in widths)
    groups = (k // 32 + 3) // 4
    # Small outputs leave most SMs idle at split 1: split K so the launch
    # covers about two CTAs per SM, keeping at least 4 K-groups per split.
    split = max(1, min(8, round(_TARGET_CTAS / tiles), groups // 4))
    split = max(c for c in (1, 2, 3, 4, 6, 8) if c <= split)
    config = (8, 1, split) if split > 1 else (4, 1, 1)
    return _SMALL_M_CONFIG.get((k, tuple(widths)), config)


class SmallM:
    """dmv13 over segment planes: one launch for 1..4 same-input outputs.

    x_offsets (DMV_X only): first input column of each segment, for
    block-diagonal launches (wo_a). config_widths: the widths whose dmv13
    config this launch keeps (the per-group widths for a merged wo_a, so its
    reduction order is the per-group launches').
    """

    def __init__(self, segments, k, role=None, config_widths=None, x_offsets=None):
        # segments: [(planes, format, width)]
        self.codes = [p[0] for p, _, _ in segments]
        self.high = [p[1] for p, _, _ in segments]
        self.scale = [p[2] for p, _, _ in segments]
        self.formats = [f for _, f, _ in segments]
        self.widths = [w for _, _, w in segments]
        self.k = k
        self.role = role
        self.x_offsets = list(x_offsets) if x_offsets else [0] * len(segments)
        self.acc = 1
        self.use_x = False
        self.configure(*default_config(k, config_widths or self.widths))
        if _DMV_X:
            self._enable_x()
        self.woa6 = (
            envs.VLLM_V41_WOA6 and role == "wo_a" and self.use_x
            and self.k == 4096 and self.widths == [1024, 1024]
            and self.formats == [1, 1] and self.x_offsets == [0, 4096]
            and (self.warps, self.split, self.acc) == (8, 2, 1)
        )
        self.dense6 = (
            self.use_x and (self.warps, self.split, self.acc) == (4, 1, 1)
            and not any(self.x_offsets) and (
                (envs.VLLM_V41_QKV6 and role == "qkv" and self.k == 5120
                 and self.widths == [1280, 512] and self.formats == [4, 4])
                or (envs.VLLM_V41_QB6 and role == "q_b" and self.k == 1280
                    and self.widths == [8192] and self.formats == [1])
                or (envs.VLLM_V41_WOB6 and role == "wo_b" and self.k == 2048
                    and self.widths == [5120] and self.formats == [1])
            )
        )
        self.shared6 = (
            envs.VLLM_V41_SHARED6 and role == "shared" and self.use_x
            and self.k == 5120 and self.widths == [576, 576]
            and self.formats == [1, 1] and self.x_offsets == [0, 0]
            and (self.warps, self.split, self.acc) == (8, 2, 1)
        )
        self.dense6_xor = self.dense6 and (
            (role == "q_b" and envs.VLLM_V41_QB6_XOR)
            or (role == "wo_b" and envs.VLLM_V41_WOB6_XOR)
        )
        self.slim6 = envs.VLLM_V41_SLIM6 and (self.woa6 or self.dense6)
        self.slim_shared6 = envs.VLLM_V41_SLIM_EXPERTS6 and self.shared6
        if self.slim6 or self.slim_shared6:
            from vllm.model_executor.kernels import v41slim_bind

            v41slim_bind._library()  # a missing or changed library stops the boot
        if envs.VLLM_V41_LEAN6 and role != "qkv" and (self.slim6 or self.slim_shared6):
            from vllm.model_executor.kernels import v41lean6_bind

            v41lean6_bind.library()
            v41lean6_bind.check(role, self.scale)
        if self.woa6 or self.dense6 or self.shared6:
            from vllm.model_executor.layers.fused_moe.experts.nvfp4_8r_native import (
                _load_tiles,
            )

            _load_tiles()
            if self.shared6 and not hasattr(torch.ops.v41tiles, "shared6"):
                raise RuntimeError("v41tiles did not register shared6")
            if self.dense6_xor and not hasattr(torch.ops.v41tiles, "dense6_xor"):
                raise RuntimeError("v41tiles did not register dense6_xor")
            if self.dense6 and not hasattr(torch.ops.v41tiles, "dense6"):
                raise RuntimeError("v41tiles did not register dense6")
            if self.woa6 and not hasattr(torch.ops.v41tiles, "woa6"):
                raise RuntimeError("v41tiles did not register woa6")

    def _enable_x(self):
        if (
            self.tp != 1
            or len(self.widths) > 4
            or len(set(self.formats)) != 1
            or self.formats[0] not in _X_FORMATS
            or not _x_ready()
        ):
            return
        override = _X_CONFIG.get(self.role)
        if override is not None:
            warps, split, acc = override
            self.configure(warps, 1, split)
            self.acc = acc
        self.use_x = True

    def configure(self, warps, tp, split):
        device = self.codes[0].device
        self.warps, self.tp, self.split = warps, tp, split
        tiles = sum((w + 32 * tp - 1) // (32 * tp) for w in self.widths)
        self.workspace = torch.zeros(
            _CHUNKS * tiles * split * tp * 256, device=device, dtype=torch.float32
        )
        self.counters = torch.zeros(_CHUNKS * tiles, device=device, dtype=torch.int32)

    def __call__(self, x, out=None):
        # Separate contiguous outputs (callers feed them to contiguous ops).
        views = (
            out
            if out is not None
            else [x.new_empty((x.shape[0], width)) for width in self.widths]
        )
        if x.shape[0] > MAX_M:
            return self._rows_xb(x, views)
        if self.shared6 and x.shape[0] == 6 and out is None:
            if self.slim_shared6:
                from vllm.model_executor.kernels import v41slim_bind

                v41slim_bind.shared6(
                    x.contiguous(), self.codes, self.high, self.scale, views
                )
                return views
            torch.ops.v41tiles.shared6(
                x.contiguous(), self.codes, self.high, self.scale, views,
                self.workspace, self.counters,
            )
            return views
        if self.dense6 and x.shape[0] == 6 and out is None:
            if self.slim6:
                from vllm.model_executor.kernels import v41slim_bind

                if self.role == "qkv":
                    v41slim_bind.qkv6(x.contiguous(), self.codes, self.scale, views)
                else:
                    v41slim_bind.dense6(
                        x.contiguous(), self.codes, self.high, self.scale, views
                    )
                return views
            if self.role == "qkv" and envs.VLLM_V41_RETRY_QKV6:
                from vllm.model_executor.kernels.v41retry_bind import qkv6

                qkv6(x.contiguous(), self.codes, self.scale, views)
                return views
            op = (
                torch.ops.v41tiles.dense6_xor
                if self.dense6_xor
                else torch.ops.v41tiles.dense6
            )
            op(
                x.contiguous(), self.codes, self.high, self.scale, views,
            )
            return views
        if self.use_x:
            torch.ops.v41k.dmv13_x(
                x if x.stride(-1) == 1 else x.contiguous(),
                self.codes,
                self.high,
                self.scale,
                views,
                self.x_offsets,
                self.formats[0],
                self.k,
                self.split,
                self.warps,
                self.acc,
                self.workspace,
                self.counters,
                0,
            )
            return views
        torch.ops._C.sm70_dmv13_out(
            x if x.stride(-1) == 1 else x.contiguous(),
            self.codes,
            self.high,
            self.scale,
            views,
            self.formats,
            self.widths,
            self.k,
            self.split,
            self.warps,
            self.workspace,
            self.counters,
            self.tp,
            None,
            None,
        )
        return views

    def _rows_xb(self, x, views):
        """9..24 rows of a multi-request step on dmv13_xb.

        Each 8-row chunk runs dmv13_x's accumulator chain, K-slot sum and
        split sum with this runner's (warps, split), so every request's rows
        get the bytes its own <= 8-row dmv13_x call gives. Only the DMV_X
        configuration with ACC 1 (the deployed one) has that kernel.
        """
        multi_rows.segments_of(x.shape[0])  # inside a step, rows match it
        if not (self.use_x and self.acc == 1 and self.tp == 1):
            raise RuntimeError(
                "V4.1 multi-request dense rows need VLLM_V41_DMV_X=1 with ACC 1 "
                f"(role {self.role}: use_x={self.use_x}, acc={self.acc}, "
                f"tp={self.tp})"
            )
        if not hasattr(torch.ops.v41k, "dmv13_xbz"):  # this build schedules xb/xbz
            raise RuntimeError("the loaded v41k library has no dmv13_xbz")
        torch.ops.v41k.dmv13_xb(
            x if x.stride(-1) == 1 else x.contiguous(),
            self.codes,
            self.high,
            self.scale,
            views,
            self.x_offsets,
            self.formats[0],
            self.k,
            self.split,
            self.warps,
            self.workspace,
            self.counters,
        )
        return views


def attach_lm_head(lm_head) -> bool:
    """dmv13 small-M logits from CPU-packed planes (no device packing peak).

    The original GGUF head stays for any M>8 call; dmv13 serves verify/draft.
    """
    if not ENABLED or getattr(lm_head, "v41_small_m", None) is not None:
        return False
    from vllm.model_executor.layers.quantization import sm70_dmv13_projection as d13

    projection = d13.Dmv13Projection(lm_head)
    if not projection.ready or len(projection.codes) != 1:
        return False
    lm_head.v41_small_m = SmallM(
        [
            (
                (projection.codes[0], projection.high[0], projection.scale[0]),
                projection.formats[0],
                projection.widths[0],
            )
        ],
        projection.k,
        role="head",
    )
    lm_head._v41_dmv13_projection = projection  # keep plane storage alive
    # Logits are only ever requested for a few rows; larger M runs in 8-row
    # dmv13 chunks, so the original head bytes can be released.
    lm_head.v41_small_m_chunked = True
    q = lm_head.qweight
    from vllm.model_executor.utils import set_weight_attrs

    empty = torch.nn.Parameter(
        torch.empty(0, dtype=torch.uint8, device=q.device), False
    )
    set_weight_attrs(empty, vars(q))
    lm_head.register_parameter("qweight", empty)
    torch.accelerator.empty_cache()
    return True


def prepare(model, extra_groups=()) -> dict:
    """Convert and attach small-M runners; returns a short admission report."""
    report = dict(enabled=ENABLED, converted=0, fused_groups=0, skipped=[])
    if not ENABLED:
        return report
    from vllm.model_executor.layers.quantization import gguf_dense_hmma

    extra = tuple(tuple(g) for g in extra_groups)
    try:  # diagnostics: where the shared expert down weights live
        d = _blocks(model)[0].ffn.shared_experts.down_proj
        names = {
            n: (tuple(t.shape), str(t.dtype))
            for n, t in list(d.named_parameters()) + list(d.named_buffers())
        }
        attrs = [a for a in vars(d) if "gguf" in a or "weight" in a or "v41" in a]
        print(
            "V41 shared down:", type(d.quant_method).__name__, names, attrs, flush=True
        )
    except Exception as error:  # noqa: BLE001
        print("V41 shared down diag failed", error)
    gguf_dense_hmma.EXTRA_SEGMENT_SHAPES.update(_segment_shapes(model, extra))
    for role, group in _roles(model, extra):
        if not all(
            _convert(m) or getattr(m, "gguf_tm_projections", None) for m in group
        ):
            report["skipped"].append(getattr(group[0], "prefix", "?"))  # type: ignore[attr-defined]
            continue
        report["converted"] += len(group)  # type: ignore[operator]
        projections = [m.gguf_tm_projections[0] for m in group]
        k = projections[0].kernel.config.partition_weight_shape[0]
        if k % 128 or any(
            p.kernel.config.partition_weight_shape[0] != k
            or p.logical_output_size % 32
            or p.output_padding
            for p in projections
        ):
            report["skipped"].append(getattr(group[0], "prefix", "?") + ":shape")  # type: ignore[attr-defined]
            continue
        segments = [
            (
                _planes(p, 0, p.logical_output_size // 32),
                p.segment_format,
                p.logical_output_size,
            )
            for p in projections
        ]
        group[0].v41_small_m = SmallM(segments, k, role=role)
        if len(group) > 1:
            report["fused_groups"] += 1  # type: ignore[operator]
            for m in group[1:]:
                m.v41_small_m_peer = group[0]
    # Block-diagonal wo_a: one runner per O group over its own 1024 rows.
    for block in _blocks(model):
        wo_a = block.attn.wo_a
        if getattr(wo_a, "gguf_tm_projections", None):
            p = wo_a.gguf_tm_projections[0]
            k = p.kernel.config.partition_weight_shape[0]
            groups = p.logical_output_size // 1024
            wo_a.v41_group_runners = [
                SmallM(
                    [(_planes(p, g * 32, (g + 1) * 32), p.segment_format, 1024)],
                    k,
                    role="wo_a",
                )
                for g in range(groups)
            ]
            if _DMV_X and 1 < groups <= 4:
                # One block-diagonal launch: group g reads input columns
                # [g * k, (g + 1) * k) and writes its own 1024 rows, with the
                # per-group launch config (same reduction order).
                merged = SmallM(
                    [
                        (_planes(p, g * 32, (g + 1) * 32), p.segment_format, 1024)
                        for g in range(groups)
                    ],
                    k,
                    role="wo_a",
                    config_widths=[1024],
                    x_offsets=[g * k for g in range(groups)],
                )
                if merged.use_x:
                    wo_a.v41_group_merged = merged
    # Prefill restores a whole projection into the shared workspace; size it
    # for the largest converted V4.1 shape (e.g. Engram wkv K6144/N6400).
    need_w = need_s = 0
    # The LM head only ever sees a few sampled rows (never the M>64 restore).
    for group in _targets(model):
        for m in group:
            projs = getattr(m, "gguf_tm_projections", None)
            if not projs or not hasattr(projs[0], "segment_format"):
                continue
            p = projs[0]
            k, n = p.kernel.config.partition_weight_shape
            fmt = p.segment_format
            need_w = max(need_w, k * n // (4 if fmt == 4 else 8) * 4)
            group_size = 16 if fmt == 2 else 32
            width = 2 if fmt == 3 else 8 if fmt in (1, 2) else 4
            need_s = max(need_s, k // group_size * n * width)
    gguf_dense_hmma.MIN_WORKSPACE_BYTES.update(weight=need_w, stats=need_s)
    gguf_dense_hmma._workspaces.clear()
    report["restore_workspace_mb"] = round((need_w + need_s) / 2**20, 1)
    torch.accelerator.empty_cache()
    logger.info("V4.1 TurboMind dense: %s", report)
    return report


def small_m(module, x):
    """Output of `module` for M<=8 (M<=24 in a multi-request step) via its
    dmv13 runner, or None."""
    if not 1 <= x.shape[0] <= multi_rows.row_cap(MAX_M):
        return None
    runner = getattr(module, "v41_small_m", None)
    if runner is not None:
        return runner(x)[0]
    return None


def fused(first, x):
    """All same-input outputs of a fused group (e.g. wq_a+wkv), or None."""
    runner = getattr(first, "v41_small_m", None)
    if (
        runner is None
        or not 1 <= x.shape[0] <= multi_rows.row_cap(MAX_M)
        or len(runner.widths) < 2
    ):
        return None
    return runner(x)


WO_A_BLAS_MOST = 4096


def takes_wo_a_blas(output: torch.Tensor) -> bool:
    """VLLM_V41_WO_A_BLAS: both FP16 ways give the packed bytes at every count
    from 65 to 4,096."""
    return (
        WO_A_BLAS
        and output.ndim == 3
        and 64 < output.shape[0] <= WO_A_BLAS_MOST
        and output.shape[1:] == (2, 4096)
        and output.dtype == torch.float16
    )


def wo_a_way(output: torch.Tensor) -> int:
    """k3s4.project's mode: 1 is a call for each group, 2 both groups in one.
    With cuBLAS's own program apart is exact from 513 rows on and faster for
    long chunks, together is exact at every count."""
    return 1 if takes_wo_a_blas(output) and output.shape[0] >= 1024 else 2


def takes_wo_a_place(output: torch.Tensor) -> bool:
    """VLLM_V41_WO_A_PLACE: where today's way is a call for each group, with its copies.
    For fewer rows one call for both groups is the faster (about 900 rows)."""
    return WO_A_PLACE and takes_wo_a_blas(output) and wo_a_way(output) == 1


def validate_wo_a_4k_geometry(output: torch.Tensor) -> None:
    if (
        output.ndim != 3
        or output.shape[0] not in WO_A_BATCHED_4K_ROWS
        or output.shape[1:] != (2, 4096)
        or output.dtype != torch.float16
        or not output.is_contiguous()
    ):
        raise ValueError(
            f"{WO_A_BATCHED_4K_KNOB}=1 requires contiguous FP16 "
            "[4092 or 4096, 2, 4096] TP4-rank geometry"
        )


def own_columns(projection, output: torch.Tensor) -> torch.Tensor:
    """wo_a of a prompt step, [rows, groups, k] -> [rows, groups * 1024]: each O
    group's rows times that group's own 1,024 columns. The resident planes lie
    in tiles of 32 columns, so a group's part of them is one slice. Same packed
    multiply as for the whole matrix, of which half the columns were thrown away."""
    from vllm.model_executor.layers.quantization.gguf_dense_hmma import restore_and_apply

    rows, groups, k = output.shape
    width = projection.logical_output_size // groups
    if (
        width != 1024
        or projection.output_padding
        or tuple(projection.kernel.config.partition_weight_shape) != (k, groups * width)
    ):
        raise ValueError("VLLM_V41_WO_A_OWN needs wo_a's groups of 1,024 columns")
    result = output.new_empty((rows, groups * width))
    for g in range(groups):
        codes, high, scale = _planes(projection, g * width // 32, (g + 1) * width // 32)
        restore_and_apply(
            output[:, g], codes, scale, high, projection.segment_format, width,
            result[:, g * width : (g + 1) * width],
            projection.gguf_tm_k_ld,  # of a tile of 32 columns: the same for any width
            width,
        )
    return result


def grouped_wo_a(wo_a, output: torch.Tensor, *, target_prefill: bool = False):
    rows = output.shape[0]
    four_k = (
        target_prefill and WO_A_BATCHED_4K_ENABLED and rows in WO_A_BATCHED_4K_ROWS
    )
    if four_k or (_PREFILL_WOA_BATCHED and rows == 8188):
        if four_k:
            validate_wo_a_4k_geometry(output)
        projections = getattr(wo_a, "gguf_tm_projections", None)
        if projections is None or len(projections) != 1:
            raise ValueError("S4 requires the prepared single Q5_K wo_a projection")
        from .prefill_dense_blas import batched_wo_a

        return batched_wo_a(projections[0], output)
    if WO_A_BLAS and target_prefill and 64 < rows <= WO_A_BLAS_MOST:
        (projection,) = wo_a.gguf_tm_projections
        from .prefill_dense_blas import batched_wo_a

        return batched_wo_a(projection, output)
    if _WO_A_OWN and target_prefill and rows > 64:
        (projection,) = wo_a.gguf_tm_projections
        return own_columns(projection, output)
    runners = getattr(wo_a, "v41_group_runners", None)
    if runners is None or not 1 <= output.shape[0] <= multi_rows.row_cap(MAX_M):
        return None
    merged = getattr(wo_a, "v41_group_merged", None)
    if merged is not None and output.shape[1] == len(merged.widths):
        # DMV_X: every group in one launch over the [tokens, groups * k] rows.
        width = merged.widths[0]
        result = output.new_empty((output.shape[0], width * len(merged.widths)))
        if merged.woa6 and rows == 6:
            woa6 = torch.ops.v41tiles.woa6
            if merged.slim6:
                from vllm.model_executor.kernels.v41slim_bind import woa6
            woa6(
                output.reshape(6, 8192).contiguous(),
                merged.codes, merged.high, merged.scale, result,
            )
            return result
        merged(
            output.reshape(output.shape[0], -1),
            out=[
                result[:, g * width : (g + 1) * width]
                for g in range(len(merged.widths))
            ],
        )
        return result
    if not _GROUP_VIEWS:
        return torch.cat(
            [r(output[:, g].contiguous())[0] for g, r in enumerate(runners)], dim=-1
        )
    # dmv13 reads rows at x.stride(0) and writes rows at out.stride(0): feed
    # each group's strided slice and write into its columns of one buffer.
    width = runners[0].widths[0]
    result = output.new_empty((output.shape[0], width * len(runners)))
    for g, r in enumerate(runners):
        r(output[:, g], out=[result[:, g * width : (g + 1) * width]])
    return result
