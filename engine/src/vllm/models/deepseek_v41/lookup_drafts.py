# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 prompt lookup drafts beside DSpark.

Idea borrowed from Project Maya's suffix drafter (MIT; strata/spec/
suffix_drafter.hpp and maya-ds4 --suffix-draft): where the answer repeats
earlier context (whole-file edits, quoted code, a list that comes back), the
tokens that followed the earlier occurrence are better drafts than the
drafter's, and a verify round accepts more of them.

Spec. hist = a request's tokens (prompt, then output); hist[L-1] is the token
this step feeds (the last sampled one); drafts d[0..K) predict hist[L..L+K).
For a candidate end p, lo <= p <= L-2 with lo = max(0, L-1-window), the match
length m(p) is the largest j <= min(max_match, p+1) with hist[p-i] ==
hist[L-1-i] for every i < j. The proposal comes from the candidate with the
largest m(p), the most recent (largest p) on ties, when that m(p) >=
min_match: the tokens hist[p+1 .. min(p+K, L-1)].
Substitution (Maya's rule beside DSpark): a decoding request's drafts become
the proposal, its tail past L-1 keeping the drafter's, when the proposal's
first token equals the drafter's first draft.

The verify window is unchanged (num_speculative_tokens), so are the graphs,
and so is verification: greedy argmax or keyed coupled draws decide every
output token from the target alone; only how many drafts a round accepts
changes.

Differences from Maya: Maya indexes trigrams (hash table, the 4 most recent
ends each) and picks the longest of those candidates; this scans every
candidate in the window on the GPU from the request's token row, so its match
is the longest (at least Maya's; equal where the current trigram occurred at
most 3 times before: Maya's 4 ways hold the current end too). Maya can also
run lookup windows past the drafter's block and weighs them with measured
round times (DraftPolicy); here the window is the drafter's and the rule is
the first-token gate alone.

Env: VLLM_V41_LOOKUP=<min_match> (2..64; unset or 0 = off),
VLLM_V41_LOOKUP_WINDOW=<tokens searched back> (default 65536).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

MAX_MATCH = 64
DEFAULT_WINDOW = 65536
BLOCK = 1024


@dataclass(frozen=True)
class LookupConfig:
    min_match: int
    window: int
    max_match: int = MAX_MATCH

    def __post_init__(self):
        if not 2 <= self.min_match <= self.max_match:
            raise ValueError(f"lookup min_match {self.min_match} not in 2..{self.max_match}")
        if self.window < 1:
            raise ValueError(f"lookup window {self.window} < 1")

    @staticmethod
    def from_env(env: Mapping[str, str] | None = None) -> LookupConfig | None:
        env = os.environ if env is None else env
        raw = env.get("VLLM_V41_LOOKUP")
        window_raw = env.get("VLLM_V41_LOOKUP_WINDOW")
        if raw is None or raw == "0":
            if window_raw is not None:
                raise ValueError("VLLM_V41_LOOKUP_WINDOW is set but VLLM_V41_LOOKUP is off")
            return None
        try:
            min_match = int(raw)
            window = DEFAULT_WINDOW if window_raw is None else int(window_raw)
        except ValueError as e:
            raise ValueError(f"VLLM_V41_LOOKUP={raw!r} / _WINDOW={window_raw!r}: {e}") from e
        return LookupConfig(min_match=min_match, window=window)


@dataclass(frozen=True)
class Proposal:
    match: int
    end: int  # p
    tokens: np.ndarray  # hist[p+1 .. min(p+K, L-1)]


def reference_proposal(hist: np.ndarray, k: int, cfg: LookupConfig) -> Proposal | None:
    """The spec above, on the host (numpy), for tests and replays."""
    n = len(hist)
    if n < 2:
        return None
    lo = max(0, n - 1 - cfg.window)
    p = np.arange(lo, n - 1)
    length = np.zeros(len(p), dtype=np.int64)
    alive = np.ones(len(p), dtype=bool)
    for j in range(cfg.max_match):
        ok = alive & (p - j >= 0)
        ok[ok] = hist[p[ok] - j] == hist[n - 1 - j]
        length += ok
        alive = ok
        if not alive.any():
            break
    best = int(length.max())
    if best < cfg.min_match:
        return None
    end = int(p[length == best].max())
    return Proposal(best, end, hist[end + 1 : min(end + k, n - 1) + 1].copy())


def reference_substitute(hist: np.ndarray, drafts: np.ndarray,
                         cfg: LookupConfig) -> tuple[np.ndarray, bool]:
    out = np.array(drafts, copy=True)
    prop = reference_proposal(hist, len(drafts), cfg)
    if prop is None or prop.tokens[0] != drafts[0]:
        return out, False
    out[: len(prop.tokens)] = prop.tokens
    return out, True


# ------------------------------------------------------------------- GPU path

_kernels = None


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def scan(hist_ptr, hist_stride, mirror_ptr, mirror_stride, mlen_ptr, total_len_ptr, idx_ptr,
             active_ptr, best_ptr, window, MAX_M: tl.constexpr, BLOCK_P: tl.constexpr):
        r = tl.program_id(0)
        b = tl.program_id(1)
        act = tl.load(active_ptr + r)
        req = tl.load(idx_ptr + r).to(tl.int64)
        n = tl.load(total_len_ptr + req).to(tl.int64)
        lo = tl.maximum(n - 1 - window, 0)
        start = lo + b * BLOCK_P
        if (act != 0) & (start <= n - 2):
            row = hist_ptr + req * hist_stride
            mrow = mirror_ptr + req * mirror_stride
            m = tl.load(mlen_ptr + req)  # positions < m: the device mirror
            # the suffix hist[n-1-j], j < MAX_M, loaded once (no serial loads
            # from the host-memory row inside the loop)
            jj = tl.arange(0, MAX_M).to(tl.int64)
            sp = n - 1 - jj
            sv = sp >= 0
            suffix = tl.where(sp < m, tl.load(mrow + sp, mask=sv & (sp < m), other=-2),
                              tl.load(row + sp, mask=sv & (sp >= m), other=-2))
            p = start + tl.arange(0, BLOCK_P).to(tl.int64)
            alive = p <= n - 2
            length = tl.zeros([BLOCK_P], dtype=tl.int64)
            j = 0
            left = tl.sum(alive.to(tl.int32), axis=0)
            while left > 0:
                ok = alive & (p - j >= 0)
                q = p - j
                tok = tl.where(q < m, tl.load(mrow + q, mask=ok & (q < m), other=-1),
                               tl.load(row + q, mask=ok & (q >= m), other=-1))
                want = tl.sum(tl.where(jj == j, suffix, 0), axis=0)
                ok = ok & (tok == want)
                length += ok.to(tl.int64)
                alive = ok & (j + 1 < MAX_M)
                j += 1
                left = tl.sum(alive.to(tl.int32), axis=0)
            key = tl.where(length > 0, (length << 32) | p, 0)
            best = tl.max(key, axis=0)
            if best > 0:
                tl.atomic_max(best_ptr + r, best)

    @triton.jit
    def apply(hist_ptr, hist_stride, mirror_ptr, mirror_stride, mlen_ptr, total_len_ptr, idx_ptr,
              active_ptr, best_ptr, draft_ptr, draft_stride, count_ptr, min_match,
              K: tl.constexpr, KP: tl.constexpr, BLOCK_C: tl.constexpr):
        r = tl.program_id(0)
        act = tl.load(active_ptr + r)
        key = tl.load(best_ptr + r)
        tl.store(best_ptr + r, 0)  # ready for the next step
        if act != 0:
            req = tl.load(idx_ptr + r).to(tl.int64)
            n = tl.load(total_len_ptr + req).to(tl.int64)
            row = hist_ptr + req * hist_stride
            mrow = mirror_ptr + req * mirror_stride
            # First extend the mirror to the whole history (the scan is done:
            # kernel order), then read the proposal from it. A mirror longer
            # than the history is a lifecycle error (a reused slot not reset):
            # counted, raised by check(); the row is left alone.
            m = tl.load(mlen_ptr + req)
            if m > n:
                tl.atomic_add(count_ptr + 4, 1)
            else:
                c = tl.arange(0, BLOCK_C)
                for s0 in range(m, n, BLOCK_C):
                    at = s0 + c
                    tl.store(mrow + at, tl.load(row + at, mask=at < n), mask=at < n)
                tl.store(mlen_ptr + req, n)
                tl.debug_barrier()  # this program's mirror stores before its loads
                tl.atomic_add(count_ptr + 0, 1)
                length = key >> 32
                if length >= min_match:
                    tl.atomic_add(count_ptr + 1, 1)
                    p = key & 0xFFFFFFFF
                    drow = draft_ptr + req * draft_stride
                    i = tl.arange(0, KP)
                    inside = i < K
                    have = inside & (p + 1 + i <= n - 1)
                    lk = tl.load(mrow + p + 1 + i, mask=have, other=0).to(tl.int64)
                    d = tl.load(drow + i, mask=inside, other=0)
                    if tl.load(mrow + p + 1).to(tl.int64) == tl.load(drow):
                        tl.store(drow + i, tl.where(have, lk, d), mask=inside)
                        tl.atomic_add(count_ptr + 2, 1)
                        tl.atomic_add(count_ptr + 3, tl.sum(have.to(tl.int64), axis=0))

    return scan, apply


class LookupDrafts:
    """Per-runner state: a device mirror of each request slot's tokens
    (mirror[slot, :mlen[slot]] == the token row's prefix; appended by apply,
    reset by reset_row when a slot takes a new request), the per-row best
    keys (zero between steps) and cumulative counters [decode rows seen,
    proposals, swaps, lookup tokens, lifecycle errors]."""

    def __init__(self, cfg: LookupConfig, max_rows: int, num_spec: int, max_len: int,
                 device: torch.device):
        global _kernels
        if _kernels is None:
            _kernels = _build()
        self.cfg = cfg
        self.num_spec = num_spec
        self.best = torch.zeros(max_rows, dtype=torch.int64, device=device)
        self.mirror = torch.zeros(max_rows, max_len, dtype=torch.int32, device=device)
        self.mlen = torch.zeros(max_rows, dtype=torch.int64, device=device)
        self.counts = torch.zeros(5, dtype=torch.int64, device=device)
        self.blocks = (cfg.window + BLOCK - 1) // BLOCK

    def reset_row(self, slot: int) -> None:
        """A request slot takes a new request: its mirror starts empty."""
        self.mlen[slot : slot + 1].zero_()

    def check(self) -> list[int]:
        """Counters to the host (a sync); raises on a lifecycle error."""
        counts = self.counts.tolist()
        if counts[4]:
            raise RuntimeError(
                f"lookup drafts: {counts[4]} rows had a mirror longer than their "
                "history (a slot reused without reset_row)")
        return counts[:4]

    def warmup(self, all_token_ids: torch.Tensor, total_len: torch.Tensor,
               draft_tokens: torch.Tensor) -> None:
        """Compile both kernels on the runner's own tensors (the same Triton
        specialization as a step) with one inactive row: writes nothing but
        the row's best key (zero)."""
        zero = torch.zeros(1, dtype=torch.int32, device=self.best.device)
        self.apply(all_token_ids, total_len, zero, zero.clone(), draft_tokens)
        torch.cuda.synchronize(self.best.device)

    def apply(self, all_token_ids: torch.Tensor, total_len: torch.Tensor,
              idx_mapping: torch.Tensor, active: torch.Tensor,
              draft_tokens: torch.Tensor) -> None:
        """Substitute in place the drafts of rows r with active[r] != 0
        (request idx_mapping[r]; draft_tokens[idx_mapping[r]])."""
        n = idx_mapping.shape[0]
        if not (all_token_ids.dtype == torch.int32 and all_token_ids.dim() == 2
                and all_token_ids.shape[1] <= self.mirror.shape[1]
                and all_token_ids.shape[0] <= self.mirror.shape[0]
                and draft_tokens.dtype == torch.int64
                and draft_tokens.shape[1] == self.num_spec
                and active.shape == (n,) and n <= self.best.shape[0]):
            raise ValueError(
                f"lookup drafts: tokens {all_token_ids.dtype}{tuple(all_token_ids.shape)} "
                f"(mirror {tuple(self.mirror.shape)}), drafts {draft_tokens.dtype}"
                f"{tuple(draft_tokens.shape)} (K {self.num_spec}), active "
                f"{tuple(active.shape)}, rows {n} (max {self.best.shape[0]})")
        if n == 0:
            return
        scan, apply = _kernels
        stride = all_token_ids.stride(0)
        common = (all_token_ids, stride, self.mirror, self.mirror.stride(0), self.mlen,
                  total_len, idx_mapping, active, self.best)
        scan[(n, self.blocks)](*common, self.cfg.window, MAX_M=self.cfg.max_match,
                               BLOCK_P=BLOCK)
        kp = 1 << max(0, (self.num_spec - 1).bit_length())
        apply[(n,)](*common, draft_tokens, draft_tokens.stride(0), self.counts,
                    self.cfg.min_match, K=self.num_spec, KP=kp, BLOCK_C=BLOCK)
