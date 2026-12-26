# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused V4.1 router epilogue: sqrt(softplus) scores, biased top-k, renormalize.

With PRUNE, the lossy decode expert top-p rule of
vllm/models/deepseek_v41/expert_topp.py runs on the K weights in registers
(no extra launch): dropped slots get weight 0 and id -1. It is bit-equal to
expert_topp.prune(unpruned weights, ids, rule, SCALE).
"""

import os

import torch

from vllm import envs
from vllm.triton_utils import tl, triton

# Router floor (default off): int32 ids (no int64 -> int32 cast launch), one
# packed max per pick, ROUTE_WARPS warps. Routes and weights stay bit-equal.
_FAST = os.getenv("VLLM_V41_ROUTE_FAST", "0") == "1"
_ROUTE6 = envs.VLLM_V41_ROUTE6
_FAST_WARPS = int(os.getenv("VLLM_V41_ROUTE_WARPS", "1"))


@triton.jit
def _pick(x, k, j):
    """Lane j of an 8-lane vector as a scalar (exact: one non-zero term)."""
    return tl.sum(tl.where(k == j, x, 0.0), 0)


@triton.jit
def _prune(
    w,
    chosen,
    k,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    TOPP: tl.constexpr,
    MIN_W: tl.constexpr,
    MIN_K: tl.constexpr,
    ORIG: tl.constexpr,
):
    live = k < K
    w = tl.where(live, w, 0.0)
    total = _pick(w, k, 0)
    for j in tl.static_range(1, K):
        total = total + _pick(w, k, j)
    f = w / total
    # rank: f descending, ties to the lower slot.
    rank = tl.zeros((8,), tl.int32)
    for j in tl.static_range(K):
        fj = _pick(f, k, j)
        ahead = (fj > f) | ((fj == f) & (j < k))
        rank += ahead.to(tl.int32)
    # Exclusive prefix of f in rank order, accumulated sequentially.
    excl = tl.zeros((8,), tl.float32)
    acc = _pick(f, k, -1)
    for r in tl.static_range(K):
        at = live & (rank == r)
        excl = tl.where(at, acc, excl)
        acc = acc + tl.sum(tl.where(at, f, 0.0), 0)
    mass = f >= MIN_W
    if TOPP > 0.0:
        mass = mass & (excl < TOPP)
    keep = live & ((rank < MIN_K) | mass)
    ks = tl.sum(tl.where((k == 0) & keep, w, 0.0), 0)
    for i in tl.static_range(1, K):
        ks = ks + tl.sum(tl.where((k == i) & keep, w, 0.0), 0)
    kept = w if ORIG else SCALE * (w / ks)
    all_kept = tl.sum((live & ~keep).to(tl.int32), 0) == 0
    out = tl.where(all_kept, w, tl.where(keep, kept, 0.0))
    ids = tl.where(all_kept | keep, chosen, -1)
    return out, ids


@triton.jit
def _route(
    logits,
    bias,
    probs,
    ids,
    E: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    PRUNE: tl.constexpr = False,
    TOPP: tl.constexpr = 0.0,
    MIN_W: tl.constexpr = 0.0,
    MIN_K: tl.constexpr = 3,
    ORIG: tl.constexpr = False,
):
    t = tl.program_id(0)
    e = tl.arange(0, BLOCK)
    valid = e < E
    g = tl.load(logits + t * E + e, valid, 0.0)
    # softplus as in torch (threshold 20), then sqrt.
    soft = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.minimum(g, 20.0))))
    score = tl.sqrt(soft)
    key = tl.where(valid, score + tl.load(bias + e, valid, 0.0), float("-inf"))
    k = tl.arange(0, 8)
    chosen = tl.zeros((8,), tl.int32)
    values = tl.zeros((8,), tl.float32)
    for j in tl.static_range(K):
        best = tl.max(key, 0)
        index = tl.min(tl.where(key == best, e, BLOCK), 0)
        value = tl.sum(tl.where(e == index, score, 0.0), 0)
        chosen = tl.where(k == j, index, chosen)
        values = tl.where(k == j, value, values)
        key = tl.where(e == index, float("-inf"), key)
    total = tl.sum(tl.where(k < K, values, 0.0), 0)
    out = values / (total + 1e-20) * SCALE
    if PRUNE:
        out, chosen = _prune(out, chosen, k, K, SCALE, TOPP, MIN_W, MIN_K, ORIG)
    tl.store(probs + t * K + k, out, k < K)
    tl.store(ids + t * K + k, chosen.to(tl.int64), k < K)


@triton.jit
def _route_fast(
    logits,
    bias,
    probs,
    ids,
    E: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    PRUNE: tl.constexpr = False,
    TOPP: tl.constexpr = 0.0,
    MIN_W: tl.constexpr = 0.0,
    MIN_K: tl.constexpr = 3,
    ORIG: tl.constexpr = False,
):
    # _route with each pick's (max key, lowest index on ties) taken by one
    # int64 max: high word = the key's order-preserving int32, low word =
    # BLOCK - 1 - e. Exact for every non-NaN key (+0 and -0 aside, which a
    # positive score plus a bias cannot produce as -0). Scores, the picked
    # values and the weight sum are the _route expressions, unchanged.
    t = tl.program_id(0)
    e = tl.arange(0, BLOCK)
    valid = e < E
    g = tl.load(logits + t * E + e, valid, 0.0)
    soft = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.minimum(g, 20.0))))
    score = tl.sqrt(soft)
    key = tl.where(valid, score + tl.load(bias + e, valid, 0.0), float("-inf"))
    bits = key.to(tl.int32, bitcast=True)
    ordered = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK - 1 - e).to(tl.int64)
    taken = tl.full((BLOCK,), -(2**63), tl.int64)
    k = tl.arange(0, 8)
    chosen = tl.zeros((8,), tl.int32)
    values = tl.zeros((8,), tl.float32)
    for j in tl.static_range(K):
        best = tl.max(packed, 0)
        index = (BLOCK - 1) - (best & 0xFFFFFFFF).to(tl.int32)
        value = tl.sum(tl.where(e == index, score, 0.0), 0)
        chosen = tl.where(k == j, index, chosen)
        values = tl.where(k == j, value, values)
        packed = tl.where(e == index, taken, packed)
    total = tl.sum(tl.where(k < K, values, 0.0), 0)
    out = values / (total + 1e-20) * SCALE
    if PRUNE:
        out, chosen = _prune(out, chosen, k, K, SCALE, TOPP, MIN_W, MIN_K, ORIG)
    tl.store(probs + t * K + k, out, k < K)
    tl.store(ids + t * K + k, chosen, k < K)


@triton.jit
def _astra_pick6(logits, bias, probs, ids):
    t = tl.program_id(0)
    e = tl.arange(0, 512)
    valid = e < 384
    g = tl.load(logits + t * 384 + e, valid, 0.0)
    soft = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.minimum(g, 20.0))))
    score = tl.sqrt(soft)
    key = tl.where(valid, score + tl.load(bias + e, valid, 0.0), float("-inf"))
    bits = key.to(tl.int32, bitcast=True)
    ordered = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    packed = (ordered.to(tl.int64) << 32) | (511 - e).to(tl.int64)
    k = tl.arange(0, 8)
    chosen = tl.zeros((8,), tl.int32)
    for j in tl.static_range(6):
        best = tl.max(packed, 0)
        idx = 511 - (best & 0xFFFFFFFF).to(tl.int32)
        packed = tl.where(e == idx, -(2**63), packed)
        chosen = tl.where(k == j, idx, chosen)
    # One gather avoids six 512-lane reductions. Keep the packed tie
    # break, the FP32 softplus expression and the eight-lane sum.
    raw = tl.load(logits + t * 384 + chosen)
    v = tl.where(raw > 20.0, raw, tl.log(1.0 + tl.exp(tl.minimum(raw, 20.0))))
    values = tl.where(k < 6, tl.sqrt(v), 0.0)
    total = tl.sum(values, 0)
    out = values / (total + 1e-20) * 1.5
    tl.store(probs + t * 6 + k, out, k < 6)
    tl.store(ids + t * 6 + k, chosen, k < 6)


@triton.jit
def _live_pick6(logits, bias, tokens, drafts, probs, ids, DEAD: tl.constexpr):
    """_astra_pick6, but a dead draft's row takes row 0's route (live_rows.py)."""
    t = tl.program_id(0)
    dead = (tl.load(tokens + t) == DEAD) & (tl.load(drafts) != 0) & (t > 0)
    r = tl.where(dead, 0, t)
    e = tl.arange(0, 512)
    valid = e < 384
    g = tl.load(logits + r * 384 + e, valid, 0.0)
    soft = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.minimum(g, 20.0))))
    score = tl.sqrt(soft)
    key = tl.where(valid, score + tl.load(bias + e, valid, 0.0), float("-inf"))
    bits = key.to(tl.int32, bitcast=True)
    ordered = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    packed = (ordered.to(tl.int64) << 32) | (511 - e).to(tl.int64)
    k = tl.arange(0, 8)
    chosen = tl.zeros((8,), tl.int32)
    for j in tl.static_range(6):
        best = tl.max(packed, 0)
        idx = 511 - (best & 0xFFFFFFFF).to(tl.int32)
        packed = tl.where(e == idx, -(2**63), packed)
        chosen = tl.where(k == j, idx, chosen)
    # One gather avoids six 512-lane reductions. Keep the packed tie
    # break, the FP32 softplus expression and the eight-lane sum.
    raw = tl.load(logits + r * 384 + chosen)
    v = tl.where(raw > 20.0, raw, tl.log(1.0 + tl.exp(tl.minimum(raw, 20.0))))
    values = tl.where(k < 6, tl.sqrt(v), 0.0)
    total = tl.sum(values, 0)
    out = values / (total + 1e-20) * 1.5
    tl.store(probs + t * 6 + k, out, k < 6)
    tl.store(ids + t * 6 + k, chosen, k < 6)


def route_topk(logits, bias, top_k=6, scale=1.5, prune=None, fast=None, live=None, into=None):
    """`prune`: an expert_topp.Rule applied to every row, or None.

    `fast` (default VLLM_V41_ROUTE_FAST) returns int32 ids from _route_fast.
    `live`: a live_rows.LiveRows, for the target's six-row steps, or None.
    `into`: contiguous FP32 weights and int32 ids [tokens, top_k] to write, or None for new ones.
    """
    tokens, experts = logits.shape
    if logits.dtype != torch.float32 or bias.dtype != torch.float32 or top_k > 8:
        raise ValueError("V4.1 fused routing requires FP32 logits/bias, top_k<=8")
    fast = _FAST if fast is None else fast
    id_type = torch.int32 if fast else torch.int64
    if into is None:
        probs = torch.empty(tokens, top_k, dtype=torch.float32, device=logits.device)
        ids = torch.empty(tokens, top_k, dtype=id_type, device=logits.device)
    else:
        probs, ids = into
        for given, dtype in ((probs, torch.float32), (ids, id_type)):
            if given.shape != (tokens, top_k) or given.dtype != dtype or not given.is_contiguous() or given.device != logits.device:
                raise ValueError(f"the routes' place must be contiguous {dtype} {[tokens, top_k]} on {logits.device}, got {given.dtype} {list(given.shape)}")
    if (
        _ROUTE6
        and fast
        and tokens == 6
        and experts == 384
        and top_k == 6
        and scale == 1.5
        and prune is None
        and _FAST_WARPS == 4
    ):
        if envs.VLLM_V41_SLIM_ROUTE6:
            from vllm.model_executor.kernels.v41slimr_bind import pick6

            rows = None if live is None else (live.input_ids, live.drafts, live.dead)
            pick6(logits.contiguous(), bias, rows, probs, ids)
        elif live is None:
            _astra_pick6[(tokens,)](logits.contiguous(), bias, probs, ids, num_warps=4)
        else:
            _live_pick6[(tokens,)](
                logits.contiguous(), bias, live.input_ids, live.drafts, probs, ids,
                DEAD=live.dead, num_warps=4,
            )
    elif live is not None and tokens == 6:
        raise ValueError("VLLM_V41_LIVE_ROWS needs VLLM_V41_ROUTE6 and ROUTE_FAST")
    elif tokens:
        kernel = _route_fast if fast else _route
        kernel[(tokens,)](
            logits.contiguous(),
            bias,
            probs,
            ids,
            E=experts,
            K=top_k,
            SCALE=scale,
            BLOCK=triton.next_power_of_2(experts),
            PRUNE=prune is not None and prune.min_k < top_k,
            TOPP=0.0 if prune is None else float(prune.topp),
            MIN_W=0.0 if prune is None else float(prune.min_w),
            MIN_K=3 if prune is None else int(prune.min_k),
            ORIG=prune is not None and prune.renorm == "orig",
            num_warps=_FAST_WARPS if fast else 4,
        )
    return probs, ids
