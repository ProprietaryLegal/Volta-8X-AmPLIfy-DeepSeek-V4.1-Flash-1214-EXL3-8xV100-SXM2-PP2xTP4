# SPDX-License-Identifier: Apache-2.0
"""Packed weight layouts of the v41dk23 drafter kernels. Pure permutations of the bytes."""

from __future__ import annotations

import torch

# Codes 0..15 of one lane, in memory order, as K offsets inside a 16-wide group: bytes 0
# and 2 of each word are one adjacent-K pair, bytes 1 and 3 the next (dense8.cu, pairs()).
DENSE_K = (0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15)
# A block scale moves the FP32 sums by 2^(old - new) and, at the end, by 2^(s + 8 - 127).
SCALE_MIN, SCALE_MAX = 1, 246


def lane_columns(device: torch.device) -> torch.Tensor:
    lane = torch.arange(32, device=device)
    return (lane & 3) + 4 * (lane >> 4) + 8 * ((lane >> 2) & 3)


def pack_dense8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] E4M3 bytes and [N/32, K/32] UE8M0 bytes to the dense8 operands."""
    w, s = weight.view(torch.uint8), scale.view(torch.uint8)
    n, k = w.shape
    if n % 32 or k % 32 or s.shape != (n // 32, k // 32):
        raise ValueError(f"dense8 needs whole 32 x 32 blocks, got {n} x {k}, {s.shape}")
    if bool(((w & 0x7F) == 0x7F).any()):
        raise ValueError("dense8: NaN code in an FP8 weight")
    low, high = int(s.min()), int(s.max())
    if low < SCALE_MIN or high > SCALE_MAX:
        raise ValueError(f"dense8: block scale outside 2^-126..2^119 ({low}..{high})")
    order = torch.tensor(DENSE_K, device=w.device)
    tiles = w.view(n // 32, 32, k // 16, 16)
    codes = tiles[:, lane_columns(w.device)][..., order].transpose(1, 2).contiguous()
    return codes, s.contiguous().clone()


def unpack_dense8(codes: torch.Tensor) -> torch.Tensor:
    """The inverse of pack_dense8 for the codes."""
    tiles, groups = codes.shape[:2]
    out = codes.new_empty(tiles, 32, groups, 16)
    order = torch.tensor(DENSE_K, device=codes.device)
    lane, k = lane_columns(codes.device), order
    out[:, lane[:, None], :, k[None, :]] = codes.permute(2, 3, 0, 1)
    return out.reshape(tiles * 32, groups * 16)


def pack_experts(
    codes: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[E, N, K/2] MXFP4 bytes and [E, N, K/32] UE8M0 bytes to the expert operands.

    The order is the target's (skinny_sm70_moe.qpn_prepack). Each expert's scales are
    shifted into FP16's range by a power of two that its global factor undoes exactly.
    """
    from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
        QpnFragmentOrder,
        qpn_prepack,
        rebase_e8m0_for_fp16,
    )

    shifted = scales.contiguous().clone()
    factor = rebase_e8m0_for_fp16(shifted)
    n = codes.shape[1]
    packed = [
        qpn_prepack(codes[e], shifted[e].view(n, -1), 32, QpnFragmentOrder.M8N8K4)
        for e in range(len(codes))
    ]
    return (
        torch.cat([p[0].flatten() for p in packed]),
        torch.cat([p[1].flatten() for p in packed]),
        factor.to(codes.device).contiguous(),
    )
