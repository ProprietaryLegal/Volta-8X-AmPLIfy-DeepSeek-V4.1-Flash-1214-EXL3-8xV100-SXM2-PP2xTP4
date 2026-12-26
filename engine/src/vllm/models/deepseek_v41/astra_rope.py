# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V100 kernels for the 1214 inverse RoPE and E4M3FN round trip.

Derived from vllm/models/deepseek_v41/{attn_fuse,quant_rope}.py. Keep
the rotary operation order, the FP16 checkpoint and the deferred ring
insert. Replace the materialized intermediate and FP8 pack/unpack.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _e4m3_nearest(x, min_exponent):
    # The scale is an exact power of two. In the input's units one QDQ
    # step is 2**(max(ilogb(abs(x)), ilogb(scale)-6) - 3). Adding a power
    # of two with that FP32 ULP rounds to the step, ties to even. Subtract
    # it exactly. The lowest normal exponent is also the subnormal step.
    a = tl.abs(x)
    exponent = a.to(tl.int32, bitcast=True) & 0x7F800000
    bias_bits = tl.maximum(exponent, min_exponent) + (20 << 23)
    bias = bias_bits.to(tl.float32, bitcast=True)
    near = tl.inline_asm_elementwise(
        asm="{ .reg .f32 tmp; add.rn.f32 tmp, $1, $2; sub.rn.f32 $0, tmp, $2; }",
        constraints="=f,f,f",
        args=[a, bias],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    sign = x.to(tl.int32, bitcast=True) & -2147483648
    return (near.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _qdq_groups(value):
    amax = tl.maximum(tl.max(tl.abs(value), 1), 1.0e-4)
    # ceil(log2(amax/448)) from the FP32 exponent and nonzero mantissa.
    # Thus all finite half values have abs(x) <= 448*scale. No clip.
    raw = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    scale_bits = (raw + 0x7FFFFF) & 0x7F800000
    rounded = _e4m3_nearest(value, (scale_bits - (6 << 23))[:, None])
    return rounded


@triton.jit
def _astra_inverse_qdq(
    x,
    positions,
    table,
    out,
    values,
    valid_tokens,
    ring,
    LENGTH,
    DO_RING: tl.constexpr,
    STEP: tl.constexpr,
):
    # Four complete 128-value groups per head. Pairs never cross a program
    # boundary, so the input can alias the result throughout prefill.
    tile, token = tl.program_id(0), tl.program_id(1)
    if tile < 16:
        offsets = token * 8192 + tile * 512 + tl.arange(0, 512)
        row = tl.load(x + offsets)
        a, b = tl.split(tl.reshape(row.to(tl.float32), (256, 2)))
        index = tl.arange(0, 256)
        i = index % 32
        if STEP:  # step_rope: row t of the table belongs to token t
            c = tl.load(table + token * 64 + i)
            s = tl.load(table + token * 64 + 32 + i)
        else:
            position = tl.load(positions + token).to(tl.int64)
            if position < LENGTH:
                c = tl.load(table + position * 64 + i)
                s = tl.load(table + position * 64 + 32 + i)
            else:
                angle = position.to(tl.float32) * tl.load(table + LENGTH * 64 + i)
                c, s = tl.cos(angle), tl.sin(angle)
        s = -s
        rotary = index >= 224
        even = tl.where(rotary, a * c - b * s, a)
        odd = tl.where(rotary, a * s + b * c, b)
        row = tl.reshape(tl.join(even, odd), (512,)).to(tl.float16)
        value = tl.reshape(row, (4, 128)).to(tl.float32)
        rounded = _qdq_groups(value)
        tl.store(out + offsets, tl.reshape(rounded, (512,)))
    elif DO_RING:
        position = tl.load(positions + token).to(tl.int64)
        valid = tl.load(valid_tokens + token) & (position >= 0)
        col = tl.arange(0, 512)
        data = tl.load(values + token * 512 + col, valid, 0)
        tl.store(ring + (position % 256) * 512 + col, data, valid)


def inverse_qdq(
    output: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    groups: int,
    ring: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    *,
    inplace: bool = False,
    angles: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the target post-attention transform. Prefill owns its scratch.

    ``angles``: the step's rotation rows (step_rope), read instead of ``table``.
    """
    tokens = output.shape[0]
    if angles is not None:
        if angles.shape[0] < tokens:
            raise ValueError("V4.1 step rope has fewer rows than the step")
        table = angles
    do_ring = ring is not None
    if not (
        groups == 2
        and output.shape == (tokens, 16, 512)
        and output.is_cuda
        and output.dtype == torch.float16
        and output.is_contiguous()
        and positions.shape == (tokens,)
        and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
        and positions.device == output.device
        and table.ndim == 2
        and table.shape[1] == 64
        and table.dtype == torch.float32
        and table.is_contiguous()
        and table.device == output.device
        and (
            (inplace and tokens >= 1 and not do_ring)
            or (not inplace and 1 <= tokens <= 6)
        )
    ):
        raise ValueError("Unsupported 1214 post-attention input")
    if ring is not None:
        if not (
            values is not None
            and valid is not None
            and ring.shape == (256, 512)
            and values.shape == (tokens, 512)
            and valid.shape == (tokens,)
            and ring.dtype == values.dtype == torch.float16
            and valid.dtype == torch.bool
            and ring.device == values.device == valid.device == output.device
            and ring.is_contiguous()
            and values.is_contiguous()
            and valid.is_contiguous()
        ):
            raise ValueError("Invalid 1214 deferred ring insertion")
    elif values is not None or valid is not None:
        raise ValueError("Missing destination ring")
    result = output if inplace else torch.empty_like(output)
    _astra_inverse_qdq[(16 + int(do_ring), tokens)](
        output,
        positions,
        table,
        result,
        values if do_ring else output,
        valid if do_ring else positions,
        ring if do_ring else output,
        table.shape[0] - 1,
        DO_RING=do_ring,
        STEP=angles is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result.view(tokens, groups, 4096)


@triton.jit
def _forward_pairs(
    a, b, positions, table, token, index, LENGTH, STEP: tl.constexpr
):
    i = index % 32
    if STEP:
        c = tl.load(table + token * 64 + i)
        s = tl.load(table + token * 64 + 32 + i)
    else:
        position = tl.load(positions + token).to(tl.int64)
        if position < LENGTH:
            c = tl.load(table + position * 64 + i)
            s = tl.load(table + position * 64 + 32 + i)
        else:
            angle = position.to(tl.float32) * tl.load(table + LENGTH * 64 + i)
            c, s = tl.cos(angle), tl.sin(angle)
    return a * c - b * s, a * s + b * c


@triton.jit
def _astra_prepare(
    q, kv, kv_weight, positions, table, q_out, window, LENGTH, EPS: tl.constexpr,
    STEP: tl.constexpr,
):
    token, job = tl.program_id(0), tl.program_id(1)
    if job == 0:
        at = tl.arange(0, 512)
        # Keep the 512-wide, four-warp RMS reduction from _attn_prep.
        value = tl.load(kv + token * 512 + at, at < 512, 0).to(tl.float32)
        variance = tl.sum(value * value, 0) / 512
        result = value * tl.rsqrt(variance + EPS) * tl.load(kv_weight + at, at < 512, 0)
        normed = result.to(tl.float16).to(tl.float32)
        a, b = tl.split(tl.reshape(normed, (256, 2)))
        index = tl.arange(0, 256)
        u, v = _forward_pairs(a, b, positions, table, token, index, LENGTH, STEP)
        even = tl.where(index >= 224, u, a)
        odd = tl.where(index >= 224, v, b)
        roped = tl.reshape(tl.join(even, odd), (4, 128)).to(tl.float16).to(tl.float32)
        rounded = _qdq_groups(roped)
        tl.store(window + token * 512 + at, tl.reshape(rounded, (512,)))
    else:
        base = (token * 16 + (job - 1)) * 512
        col = tl.arange(0, 512)
        nonrotary = col < 448
        tail = 448 + tl.arange(0, 64)
        raw_pairs = tl.load(q + base + tail).to(tl.float32)
        row = tl.load(q + base + col, nonrotary, 0)
        qa, qb = tl.split(tl.reshape(raw_pairs, (32, 2)))
        qu, qv = _forward_pairs(
            qa, qb, positions, table, token, tl.arange(0, 32), LENGTH, STEP
        )
        tl.store(q_out + base + col, row, nonrotary)
        tl.store(q_out + base + tail, tl.reshape(tl.join(qu, qv), (64,)))


def prepare_q_window(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    table: torch.Tensor,
    angles: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = q.shape[0]
    if angles is not None:
        if angles.shape[0] < tokens:
            raise ValueError("V4.1 step rope has fewer rows than the step")
        table = angles
    if not (
        1 <= tokens <= 6
        and q.shape == (tokens, 16, 512)
        and kv.shape == (tokens, 512)
        and kv_weight.shape == (512,)
        and q.is_cuda
        and positions.shape == (tokens,)
        and positions.dtype in (torch.int32, torch.int64)
        and table.ndim == 2
        and table.shape[1] == 64
        and q.dtype == kv.dtype == torch.float16
        and kv_weight.dtype == table.dtype == torch.float32
        and q.device
        == kv.device
        == kv_weight.device
        == positions.device
        == table.device
        and q.is_contiguous()
        and kv.is_contiguous()
        and kv_weight.is_contiguous()
        and table.is_contiguous()
        and positions.is_contiguous()
    ):
        raise ValueError("Unsupported 1214 attention preparation")
    q_out, window = torch.empty_like(q), torch.empty_like(kv)
    _astra_prepare[(tokens, 17)](
        q,
        kv,
        kv_weight,
        positions,
        table,
        q_out,
        window,
        table.shape[0] - 1,
        EPS=eps,
        STEP=angles is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q_out, window
