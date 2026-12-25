# SPDX-License-Identifier: Apache-2.0
"""DSpark confidence cut for Model Runner V2.

The drafter's confidence head scores each of the block's drafts; the cut is how
many leading drafts go to the target's verify. It is computed inside the
drafter's captured graph (no host read, no data-dependent shape) and written to
persistent per-request buffers.

``VLLM_DSPARK_CUT_MODE`` (parsed once at start-up):

- ``off`` (default): today's engine; this module is not imported.
- ``shadow``: the confidence logits and, for each rule of ``SHADOW_RULES``, the
  length the cut would choose are computed in the captured draft graph, but all
  drafts are still scheduled and verified. The lengths go to the scheduler one
  round late (no host wait), which counts rounds by (length the cut would have
  chosen, drafts actually accepted): the calibration tables on /metrics.
- ``on``: the cut of ``dspark_confidence_threshold`` (and/or the fixed cap
  ``dspark_max_verification_tokens``) sizes the verify: the runner reads the
  lengths after the draft and the scheduler schedules that many drafts. Fewer
  drafts proposed is lossless: the verify of the proposed drafts is the
  engine's unchanged acceptance.

The fork rule is the old runner's ``DSparkProposer._select_verification_lengths``
(``v1/spec_decode/dspark.py``), operation for operation, so the same logits give
the same lengths. The product rule is Baseten's (UPSTREAM:
``crates/kernels/cu/draft_markov.cu`` 107-148 and 252-260, ``model.rs``
3896-3905): the running product of sigmoids against a per-position threshold
whose last two positions are halved and quartered, at least one draft.
"""

from __future__ import annotations

import enum
import os
from dataclasses import dataclass

import torch

MODE_ENV = "VLLM_DSPARK_CUT_MODE"
PAUSE_ENV = "VLLM_DSPARK_CUT_PAUSE_FILE"


class CutMode(enum.Enum):
    OFF = "off"
    SHADOW = "shadow"
    ON = "on"


class Rule(enum.Enum):
    FORK = "fork"
    PRODUCT = "product"


SHADOW_THRESHOLDS = (0.2, 0.3, 0.4)
# Column order of the shadow lengths buffer and of the scheduler's tables.
SHADOW_RULES: tuple[tuple[Rule, float], ...] = tuple(
    (rule, t) for rule in (Rule.FORK, Rule.PRODUCT) for t in SHADOW_THRESHOLDS
)


class CutPhase(enum.Enum):
    """The cut's state for one proposal, decided once when the proposal starts
    and carried as this value to every part of it."""

    ACTIVE = "active"  # the cut runs as built
    PAUSED = "paused"  # none of the cut's code runs; the proposal reports no lengths

    @property
    def runs(self) -> bool:
        return self is CutPhase.ACTIVE


@dataclass(frozen=True)
class PauseSwitch:
    """The test switch of a running server (shadow only): a proposal
    that starts while ``path`` exists is paused. One existence check per real
    proposal; without ``VLLM_DSPARK_CUT_PAUSE_FILE`` there is no switch at all."""

    path: str

    def phase(self) -> CutPhase:
        return CutPhase.PAUSED if os.path.exists(self.path) else CutPhase.ACTIVE


def parse_pause(value: str | None, mode: CutMode) -> PauseSwitch | None:
    """The switch from ``VLLM_DSPARK_CUT_PAUSE_FILE``, parsed once: None when the
    variable is absent; refused with a mode other than shadow (on: not
    measured; off: nothing to pause) and for a path that is not absolute (the
    test and the server do not share a working directory)."""
    if value is None:
        return None
    if mode is not CutMode.SHADOW:
        raise ValueError(
            f"{PAUSE_ENV} is a test switch for {MODE_ENV}=shadow only; "
            f"the mode is {mode.value}"
        )
    if not os.path.isabs(value):
        raise ValueError(f"{PAUSE_ENV} must be an absolute path; got {value!r}")
    return PauseSwitch(value)


def parse_mode(value: str) -> CutMode:
    try:
        return CutMode(value)
    except ValueError:
        raise ValueError(
            f"{MODE_ENV} must be one of off, shadow, on; got {value!r}"
        ) from None


@dataclass(frozen=True)
class CutConfig:
    """A cut that is shadowed or on. Off is ``None`` (``parse_cut``)."""

    mode: CutMode
    block: int  # drafts per round (num_speculative_tokens)
    threshold: float  # on: 0 <= threshold < 1 (0 = fixed cap only); shadow: 0
    temperatures: tuple[float, ...]  # one positive temperature per position
    cap: int  # on: 0 <= cap <= block; shadow: block

    def __post_init__(self) -> None:
        if self.mode is CutMode.OFF:
            raise ValueError("the off state is None, never a CutConfig")
        if len(self.temperatures) != self.block or not all(
            t > 0.0 for t in self.temperatures
        ):
            raise ValueError(
                f"DSpark cut needs {self.block} positive temperatures; got {self.temperatures}"
            )
        if self.mode is CutMode.SHADOW:
            if self.threshold != 0.0 or self.cap != self.block:
                raise ValueError("a shadow cut schedules every draft: no threshold, no cap")
            return
        if not 0.0 <= self.threshold < 1.0:
            raise ValueError(f"DSpark cut threshold must be in [0, 1); got {self.threshold}")
        if not 0 <= self.cap <= self.block:
            raise ValueError(f"DSpark cut cap must be in [0, {self.block}]; got {self.cap}")
        if self.threshold == 0.0 and self.cap == self.block:
            raise ValueError("an on cut that cuts nothing: set a threshold or a cap")

    @property
    def uses_confidence(self) -> bool:
        return self.mode is CutMode.SHADOW or self.threshold > 0.0


def parse_cut(
    *,
    mode: CutMode,
    block: int,
    threshold: float,
    temperatures: list[float] | None,
    cap: int | None,
    async_scheduling: bool,
    multi_rows: bool,
    max_num_seqs: int,
    separate_decode_graphs: bool,
) -> CutConfig | None:
    """The cut from the speculative config and the mode, parsed once.

    Refuses what it cannot serve: a threshold or cap without mode ``on``; async
    scheduling (on: the next step is scheduled before the draft that decides
    its length; shadow: its one-round-late read would block a host that runs
    ahead). Mode ``on`` only, since shadow changes no verify: multi-row groups
    of more than one request (their per-round token count would change with
    every request's cut; not measured) and a cudagraph mode with a separate
    decode routine (its uniform-decode graphs exist only for the full block, so
    a cut verify would silently run the mixed, piecewise graphs). Shadow counts
    per request, so it works with any number of requests per step."""
    configured = threshold != 0.0 or (cap is not None and cap != block)
    if mode is CutMode.OFF:
        if configured:
            raise ValueError(
                "dspark_confidence_threshold / dspark_max_verification_tokens are "
                f"set but {MODE_ENV} is off; set it to 'on' to cut the verify."
            )
        return None
    if mode is CutMode.SHADOW and configured:
        raise ValueError(
            f"{MODE_ENV}=shadow schedules every draft; it takes no threshold or cap "
            "(its tables cover the thresholds of SHADOW_THRESHOLDS)."
        )
    if async_scheduling:
        raise ValueError(
            "DSpark confidence cut requires synchronous scheduling: the verify "
            "length (or, in shadow, its round) is known only after the draft."
        )
    if mode is CutMode.ON and multi_rows and max_num_seqs > 1:
        raise ValueError(
            "DSpark confidence cut is not supported with VLLM_V41_MULTI_ROWS "
            "groups of more than one request."
        )
    if mode is CutMode.ON and separate_decode_graphs:
        raise ValueError(
            "DSpark confidence cut needs cudagraph_mode FULL: with a separate "
            "decode routine the target has uniform-decode graphs only for the "
            "full block."
        )
    temps = tuple(float(t) for t in temperatures) if temperatures else (1.0,) * block
    return CutConfig(
        mode=mode,
        block=block,
        threshold=float(threshold),
        temperatures=temps,
        cap=block if cap is None else cap,
    )


def verification_lengths(
    confidence_logits: torch.Tensor,
    temperatures: torch.Tensor,
    threshold: float,
    cap: int,
    out: torch.Tensor,
) -> None:
    """Fork rule: write each request's verify length (int32, 0..cap) into ``out``.

    confidence_logits [R, block]; temperatures [1, block] fp32; out int32 [R].
    Same operations as ``DSparkProposer._select_verification_lengths``."""
    if threshold <= 0.0:
        out.fill_(cap)
        return
    conditional_probs = torch.sigmoid(confidence_logits.float() / temperatures)
    confident_prefix = (conditional_probs >= threshold).to(torch.int32).cumprod(dim=1)
    out.copy_(confident_prefix.sum(dim=1).clamp_max_(cap).to(torch.int32))


def product_theta(threshold: float, block: int) -> list[float]:
    theta = [threshold] * block
    if block >= 3:
        theta[block - 2] = threshold * 0.5
        theta[block - 1] = threshold * 0.25
    return theta


def product_lengths(
    confidence_logits: torch.Tensor, theta: torch.Tensor, out: torch.Tensor
) -> None:
    """Product rule: L = the first position whose running product of sigmoids is
    under its theta (the number of drafts before it), the block if none, at
    least 1. theta [1, block] fp32; out int32 [R]."""
    running = torch.cumprod(torch.sigmoid(confidence_logits.float()), dim=1)
    kept = (running >= theta).to(torch.int32).cumprod(dim=1).sum(dim=1)
    out.copy_(kept.clamp_min_(1).to(torch.int32))


@dataclass(frozen=True)
class ShadowGrid:
    """Constants of ``shadow_lengths``, built once (before any round).

    ``thresholds`` [1, 2, n, block] fp32: row 0 the fork rule's threshold at
    every position, row 1 the product rule's per-position theta, one column per
    threshold of ``SHADOW_THRESHOLDS``; ``floor`` [1, 2 * n] int64: the least
    length of each column of ``SHADOW_RULES`` (0 fork, 1 product)."""

    thresholds: torch.Tensor
    floor: torch.Tensor

    @staticmethod
    def build(block: int, device: torch.device) -> ShadowGrid:
        if [rule for rule, _ in SHADOW_RULES] != [Rule.FORK] * len(
            SHADOW_THRESHOLDS
        ) + [Rule.PRODUCT] * len(SHADOW_THRESHOLDS):
            raise ValueError("SHADOW_RULES must be the fork columns, then the product columns")
        fork = [[t] * block for t in SHADOW_THRESHOLDS]
        product = [product_theta(t, block) for t in SHADOW_THRESHOLDS]
        thresholds = torch.tensor([fork, product], dtype=torch.float32, device=device)
        floor = torch.tensor(
            [[0 if rule is Rule.FORK else 1 for rule, _ in SHADOW_RULES]],
            dtype=torch.int64,
            device=device,
        )
        return ShadowGrid(thresholds.unsqueeze(0), floor)


def shadow_lengths(
    confidence_logits: torch.Tensor,
    temperatures: torch.Tensor,
    grid: ShadowGrid,
    out: torch.Tensor,
) -> None:
    """The length each rule of ``SHADOW_RULES`` would choose: out int32 [R, 6].

    All six columns in one pass (about a dozen kernels, no host read), with the
    same element operations as ``verification_lengths`` (fork) and
    ``product_lengths`` (product), so each column equals that function's."""
    rows, block = confidence_logits.shape
    logits = confidence_logits.float()
    fork_probs = torch.sigmoid(logits / temperatures)
    running = torch.cumprod(torch.sigmoid(logits), dim=1)
    values = torch.stack((fork_probs, running), dim=1).unsqueeze(2)  # [R, 2, 1, block]
    kept = (values >= grid.thresholds).to(torch.int32).cumprod(dim=3).sum(dim=3)
    out.copy_(torch.maximum(kept.view(rows, -1), grid.floor))
