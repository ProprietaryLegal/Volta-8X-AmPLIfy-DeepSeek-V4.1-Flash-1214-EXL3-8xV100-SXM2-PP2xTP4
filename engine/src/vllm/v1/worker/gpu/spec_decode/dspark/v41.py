# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 DSpark under Model Runner V2.

The V4.1 drafter (models/deepseek_v41/dspark.py) owns its CUDA graphs: the M5
query graph, the context M1..6 graphs and the B=1 greedy and coupled draft
graphs, all checked against stable input storage. This speculator keeps the
MRV2 DSpark data path (#1221) and adds what the V1 proposer
(v1/spec_decode/dspark.py) and runner give that drafter:

* the runner-level draft graph is off (the model's graphs run instead, as in
  V1), and its manager does not round the shared capture sizes;
* the target embedding is bound on the drafter's stage and the Markov shard
  path is prepared after the head is shared;
* the draft attention metadata uses the draft query slots (persistent) and a
  False prefill flag, so the query graph sees one geometry;
* draft sampling follows V1's order: greedy graph, coupled shard graph, fused
  coupled kernels, keyed per-step loop, then the MRV2 per-step loop;
* VLLM_V41_COUPLED_DRAFTS verification: keyed target samples and token
  matching (exact), from the gathered logits through the MRV2 sampler's own
  processing, or from the vocabulary shards (VLLM_V41_COUPLED_LOCAL) when only
  a temperature applies.
"""

import enum
import math
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.models.deepseek_v41 import multi_rows
from vllm.models.deepseek_v41.draft_accept import ROWS as ACCEPT_ROWS
from vllm.models.deepseek_v41.draft_accept import ShardAccept
from vllm.models.deepseek_v41.draft_accept import build as build_shard_accept
from vllm.models.deepseek_v41.draft_context import MIN_SPLIT_ROWS, RANKS, ContextShare, LastRows, keep_rows, keep_taps
from vllm.models.deepseek_v41.live_rows import DEAD
from vllm.models.deepseek_v41.max_coupling import MaxCoupling
from vllm.models.deepseek_v41.tail6 import ROWS as TAIL_ROWS
from vllm.models.deepseek_v41.tail6 import Books, Books6
from vllm.v1 import v41_four_alike
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.spec_decode import coupled_draw
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.deepseek_v41 import (
    DeepseekV41ModelState,
    V41AttnMetadata,
)
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import _is_context_only_prefill
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.sm70_greedy_verify import greedy_verify
from vllm.v1.worker.utils import AttentionGroup

if TYPE_CHECKING:
    from vllm.models.deepseek_v41.group_step import StepPlan

logger = init_logger(__name__)


class DraftPath(enum.Enum):
    """Which of the engine's draft paths produced a request's drafts in a real
    round (``_select_drafts``); the values are the path names of its one-time
    log lines. The confidence cut counts them (VLLM_DSPARK_DRAFT line)."""

    GREEDY_GRAPH = "greedy_graph"  # the model's greedy B=1 draft graph
    COUPLED_SHARD = "coupled_shard"  # the coupled shard graph (keyed, B=1)
    COUPLED_FUSED = "coupled_fused"  # the fused keyed Markov kernels
    STEP_LOOP = "step_loop"  # the per-step loop (keyed or MRV2 sampling)


def _language_model(model: nn.Module) -> nn.Module:
    get_language_model = getattr(model, "get_language_model", None)
    return get_language_model() if callable(get_language_model) else model


@dataclass(frozen=True)
class Alone:
    """VLLM_V41_COPY_GUESSES: a request whose step was the only one, and what keeps the laws its guesses were drawn from (sampled only)."""

    slot: int
    coupling: MaxCoupling | None


class V41DSparkSpeculator(DSparkSpeculator):
    _speculator_name = "DSpark (DeepSeek-V4.1)"
    # VLLM_V41_DRAFT_WINDOW_FIRST; within a step: whether it ends a prompt, the share
    # that waits for the drafts, and what store_late_context computes.
    _window_first_on: bool = False
    _window_first: bool = False
    _late_share: ContextShare | None = None
    _late_context: tuple[list[torch.Tensor], torch.Tensor, dict[str, torch.Tensor], ContextShare] | None = None

    # VLLM_V41_BOOKS6: is it on; the step whose tokens _accept_from_shards chose; its count of
    # rejected tokens (from rejected_later until propose: the books are ours); the launch.
    _books_on = False
    _chosen: InputBatch | None = None
    _chosen_alone: InputBatch | None = None  # the same for VLLM_V41_COPY_GUESSES (until chosen_alone)
    _rejected: torch.Tensor | None = None
    _books: Books6 | None = None

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        if self.draft_block != self.num_speculative_steps:
            raise ValueError(
                "DeepSeek-V4.1 DSpark under Model Runner V2 needs the draft block "
                f"({self.draft_block}) to equal num_speculative_tokens "
                f"({self.num_speculative_steps})."
            )
        # Per-round draft inputs, set by propose() for a real round:
        # (all rows greedy, [num_reqs] request state indices).
        self._round: tuple[bool, torch.Tensor, np.ndarray] | None = None
        self._round_slots: np.ndarray | None = None  # the same requests' slots, on the host
        self._keyed_shard: Any = False  # False = not built yet
        self._shard_accept: ShardAccept | None = None  # VLLM_V41_ACCEPT_SHARD
        self._shard_round = False  # VLLM_V41_LIVE_ROWS: it checked this round's drafts
        self._local_check = [0, 0]
        self._paths_logged: set[str] = set()
        self._model_state: DeepseekV41ModelState | None = None
        # VLLM_V41_DRAFT_CONTEXT_ROWS: rows of a prompt chunk the drafter keeps
        # (None: off), and the chunk in hand between the two context hooks.
        self._context_keep: int | None = None
        self._prompt_rows: int | None = None
        self._prompt_context: tuple[ContextShare, list[torch.Tensor]] | None = None
        # VLLM_V41_TAIL6: a round's taps between the same two hooks.
        self._round_taps: list[torch.Tensor] | None = None
        if envs.VLLM_V41_DRAFT_FEW_ROWS:
            # Both were sized for a prompt chunk. The embeddings hold a round's
            # draft rows and nothing else; the target's rows need an address of
            # their own only where a captured graph reads them (six a request).
            queries = self.max_num_reqs * self.num_query_per_req
            staged = max(MIN_SPLIT_ROWS, self.max_num_reqs * (self.num_speculative_steps + 1))
            self.inputs_embeds = self.inputs_embeds[:queries].clone()
            self.hidden_states = self.hidden_states[:staged].clone()
            logger.info(
                "VLLM_V41_DRAFT_FEW_ROWS=1 active (%d draft rows, %d context rows)",
                queries, staged,
            )

    def _log_path(
        self, path: str, message: str, *args: Any, warn: bool = False
    ) -> None:
        """Log a draft or verify path once. ``warn``: a requested fast path
        did not engage (the step still runs, more slowly or on MRV2's
        sampler)."""
        if path not in self._paths_logged:
            self._paths_logged.add(path)
            (logger.warning if warn else logger.info)(message, *args)

    # ------------------------------------------------------------------ setup

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # The drafter captures its own M5 query, context and draft graphs
        # against stable storage (query_graph.py), as under the V1 runner. A
        # runner-level FULL graph around them would capture those graphs inside
        # another capture. Query length 1 keeps the manager from rounding the
        # shared capture sizes in place (cudagraph_utils, legacy MRV1 path).
        self.query_cudagraph_manager = DFlashCudaGraphManager(
            self.vllm_config,
            self.device,
            CUDAGraphMode.NONE,
            decode_query_len=1,
        )
        logger.info(
            "DeepSeek-V4.1 DSpark under Model Runner V2: runner draft graph off "
            "(requested %s); the drafter's own M5 query, context and draft "
            "graphs run as under the V1 runner.",
            cudagraph_mode.name,
        )

    def capture(self) -> None:
        manager = self.query_cudagraph_manager
        if manager is None or not manager.needs_capture():
            return
        super().capture()

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        # The legacy sharing contract skips the embedding under pipeline
        # parallelism; V4.1 builds embed_tokens on every stage, and the drafter
        # binds the target's copy on its own (last) stage, as the V1 proposer.
        bind = getattr(model, "bind_pipeline_embedding", None)
        if bind is None:
            raise ValueError(
                "DeepSeek-V4.1 DSpark expects the V4.1 drafter "
                "(bind_pipeline_embedding)."
            )
        bind(_language_model(target_model))
        return model

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        # VLLM_V41_MARKOV_SHARD: checked against the head shared above.
        prepare = getattr(self.model, "prepare_markov_shard", None)
        if prepare is not None:
            prepare()
        self.model.prepare_draft_tokens()
        self.model.prepare_max_coupling(self.vllm_config.scheduler_config.max_num_seqs)
        if self.model.max_coupling is not None and self._cut is not None:
            # The cut weighs all five drafts before it drops some (law.py, peeks_ahead).
            raise ValueError("VLLM_V41_MAX_COUPLING does not go with the confidence cut")
        self.model.prepare_guess6()
        self.model.prepare_draft_chain()
        if envs.VLLM_V41_ONE_CHOICE and not envs.VLLM_V41_ACCEPT_SHARD:
            raise ValueError("VLLM_V41_ONE_CHOICE needs VLLM_V41_ACCEPT_SHARD")
        if envs.VLLM_V41_ACCEPT_TEMP and not envs.VLLM_V41_ACCEPT_SHARD:
            raise ValueError("VLLM_V41_ACCEPT_TEMP needs VLLM_V41_ACCEPT_SHARD")
        if envs.VLLM_V41_ACCEPT_SHARD:
            layout = _language_model(target_model).local_vocab()
            self._shard_accept = build_shard_accept(layout, self.device)
        if envs.VLLM_V41_BOOKS6:
            if not (self.model.rounds_have_a_tail and envs.VLLM_V41_ACCEPT_SHARD and envs.VLLM_V41_ACCEPT_TEMP) or self._cut is not None:
                raise ValueError("VLLM_V41_BOOKS6 needs VLLM_V41_TAIL6, VLLM_V41_ACCEPT_SHARD, VLLM_V41_ACCEPT_TEMP and no confidence cut")
            if envs.VLLM_V41_FOUR_ALIKE:
                # The four cards compare the count of dropped guesses right behind the choice; here the books' launch writes it later.
                raise ValueError("VLLM_V41_BOOKS6 does not go with VLLM_V41_FOUR_ALIKE: a round's dropped guesses are not counted yet when the four cards compare them")
            self._books_on = True
        # The expert storage (and any planner) exists once the target loaded.
        _raise_if_verify_truncation(self.device)

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        if not isinstance(model_state, DeepseekV41ModelState):
            raise ValueError(
                "DeepSeek-V4.1 DSpark under Model Runner V2 needs the V4.1 model "
                f"state, got {type(model_state).__name__}."
            )
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        self._model_state = model_state
        self._window_first_on = envs.VLLM_V41_DRAFT_WINDOW_FIRST
        if envs.VLLM_V41_DRAFT_CONTEXT_ROWS:
            self._context_keep = self._context_rows_needed(kv_cache_config)
            keep_taps(self._context_keep)
        elif envs.VLLM_V41_TAP_ROWS:
            raise ValueError("VLLM_V41_TAP_ROWS=1 needs VLLM_V41_DRAFT_CONTEXT_ROWS=1")
        elif self._window_first_on:
            raise ValueError("VLLM_V41_DRAFT_WINDOW_FIRST=1 needs VLLM_V41_DRAFT_CONTEXT_ROWS=1")
        elif envs.VLLM_V41_PROMPT_KEYS:
            raise ValueError("VLLM_V41_PROMPT_KEYS=1 needs VLLM_V41_DRAFT_CONTEXT_ROWS=1")

    def _context_rows_needed(self, kv_cache_config: KVCacheConfig) -> int:
        """VLLM_V41_DRAFT_CONTEXT_ROWS=1: the drafter rows before a chunk's end
        that a request, a hit or the store can still read (draft_context.py)."""
        if get_tensor_model_parallel_world_size() != RANKS:
            raise ValueError(f"VLLM_V41_DRAFT_CONTEXT_ROWS needs TP{RANKS}")
        names = set(self.model.get_draft_kv_cache_layer_names())
        groups = kv_cache_config.kv_cache_groups
        specs = [g.kv_cache_spec for g in groups if names & set(g.layer_names)]
        windows = {(s.block_size, getattr(s, "sliding_window", None)) for s in specs}
        if len(windows) != 1 or None in next(iter(windows)):
            raise ValueError(
                "VLLM_V41_DRAFT_CONTEXT_ROWS needs the drafter's window caches with "
                f"one block size and one sliding window, got {sorted(windows, key=str)}"
            )
        ((block, window),) = windows
        reach = int(envs.VLLM_V41_RING_REACH)
        grain = math.lcm(*(g.kv_cache_spec.block_size for g in groups))
        keep = keep_rows(reach, window, grain, block)
        logger.info(
            "VLLM_V41_DRAFT_CONTEXT_ROWS=1 active: the drafter computes the last %d "
            "rows of a prompt chunk, a quarter on each rank (reach %d, window %d, "
            "grain %d, block %d).",
            keep,
            reach,
            window,
            grain,
            block,
        )
        return keep

    # ------------------------------------------------------- draft metadata

    def _build_draft_attn_metadata(
        self,
        num_reqs: int,
        num_reqs_padded: int,
        num_tokens_padded: int,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        num_query_per_req: int | None = None,
        causal: bool | Mapping[int, bool] = False,
        query_start_loc_np: np.ndarray | None = None,
        dcp_local_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """As DraftModelSpeculator's, with the draft query slots (the V1
        proposer's slot_mapping, a persistent buffer) instead of the target's
        and a False prefill flag (only the target reads it)."""
        if not self.draft_attn_layer_names:
            return None
        if query_start_loc_np is not None or self.block_tables.cp_size > 1:
            raise ValueError(
                "DeepSeek-V4.1 DSpark under Model Runner V2 supports uniform "
                "draft queries without context parallelism."
            )
        query_per_req = self.num_query_per_req
        query_start_loc_cpu = (
            torch.clamp(self.arange[: num_reqs_padded + 1], max=num_reqs)
            * query_per_req
        )
        block_tables = [
            x[:num_reqs_padded] for x in self.block_tables.input_block_tables
        ]
        slot_mappings = self._require_query_slot_mappings()[:, :num_tokens_padded]
        draft_seq_lens_cpu_upper_bound = torch.zeros(
            num_reqs_padded, dtype=torch.int32, device="cpu"
        )
        torch.add(
            seq_lens_cpu_upper_bound[:num_reqs],
            step,
            out=draft_seq_lens_cpu_upper_bound[:num_reqs],
        )
        draft_seq_lens_cpu_upper_bound[:num_reqs].clamp_(max=self.max_model_len)
        return build_attn_metadata(
            attn_groups=self.attn_groups,
            num_reqs=num_reqs_padded,
            num_tokens=num_tokens_padded,
            query_start_loc_gpu=self.input_buffers.query_start_loc[
                : num_reqs_padded + 1
            ],
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=query_per_req,
            seq_lens=self.input_buffers.seq_lens[:num_reqs_padded],
            max_seq_len=self.draft_max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=self.kv_cache_config,
            seq_lens_cpu_upper_bound=draft_seq_lens_cpu_upper_bound,
            model_specific_attn_metadata=V41AttnMetadata(
                torch.zeros(num_reqs_padded, dtype=torch.bool, device="cpu")
            ),
            causal=causal,
        )

    # ------------------------------------------------ the books of a round

    def rejected_later(self, input_batch: InputBatch) -> torch.Tensor | None:
        """VLLM_V41_BOOKS6: a round of one request whose tokens this class chose."""
        chosen, self._chosen = self._chosen, None
        if not self._books_on or chosen is not input_batch or self._require_model_state().group_plan is not None:
            return None
        if input_batch.is_prefilling_np[0]:
            raise RuntimeError("VLLM_V41_BOOKS6: guesses were checked inside a prompt")
        self._rejected = torch.empty(1, dtype=torch.int32, device=self.device)
        return self._rejected

    def chosen_alone(self, input_batch: InputBatch) -> Alone | None:
        """VLLM_V41_COPY_GUESSES, behind the drafts: the request whose step's tokens the one-launch choice chose, so that it checks the
        next guesses too. None: other steps, and steps under a grammar, whose mask is made for the drafter's guesses."""
        chosen, self._chosen_alone = self._chosen_alone, None
        if chosen is not input_batch or input_batch.has_structured_output_reqs:
            return None
        slot = int(input_batch.idx_mapping_np[0])
        sampled = self._require_model_state().temperature_np[slot] != 0.0
        return Alone(slot, self.model.max_coupling if sampled else None)

    def keep_books(self, input_batch, req_states, sampler, sampled_tokens, num_sampled, aux_hidden_states) -> bool:
        """In one launch: post_update, the drafter's inputs, its keys of the round's rows."""
        if self._rejected is None:
            return False
        if self._books is None:
            self._books = self._open_books(req_states, sampler.penalties_state.output_bin_counts)
        rows = input_batch.num_tokens
        self._books(
            [tap[:rows] for tap in aux_hidden_states],
            input_batch.positions[:rows],
            sampled_tokens,
            num_sampled,
            self._rejected,
            int(input_batch.idx_mapping_np[0]),
        )
        return True

    def _open_books(self, req_states: Any, bins: torch.Tensor) -> Books6:
        tables, queries, inputs = self.block_tables, self._require_query_slot_mappings(), self.input_buffers
        assert self._layer_group_idx is not None and self.model.model.tail is not None
        groups = [self.draft_kv_cache_group_ids[i] for i in self._layer_group_idx]
        caches = [layer.attn.window_cache.kv_cache for layer in self.model.model.layers]
        if tables.cp_size != 1 or self.num_query_per_req != 5 or any(
            c.shape[1] != tables.kernel_block_sizes[g] for c, g in zip(caches, groups, strict=True)
        ):
            raise ValueError("VLLM_V41_BOOKS6 needs five draft rows, no context parallelism, and pages of a block")
        books = Books(
            tables=[tables.input_block_tables[g] for g in groups],
            maps=[queries[g] for g in groups],
            last=req_states.last_sampled_tokens,
            total=req_states.total_len.gpu,
            all=req_states.all_token_ids.gpu,
            bins=bins,
            computed=req_states.num_computed_tokens.gpu,
            ids=inputs.input_ids,
            at=inputs.positions,
            predicted=self.sample_pos,
            ends=inputs.seq_lens,
            noise=self.parallel_drafting_token_id,
            most=self.max_model_len,
        )
        logger.info("VLLM_V41_BOOKS6=1 active: a round's books, the drafter's inputs and its keys in one launch")
        return Books6(self.model.model.tail, books, caches)

    # --------------------------------------------------------------- drafts

    def propose(self, input_batch: InputBatch, *args: Any, **kwargs: Any):
        self._round = None
        turned, self._rejected = self._rejected is not None, None
        if self._late_context is not None:
            raise RuntimeError("V4.1 draft context: the rows before the last prompt's window were never computed")
        if not kwargs.get("dummy_run", False) and not kwargs.get("is_profile", False):
            state = self._require_model_state()
            num_reqs = input_batch.num_reqs
            self._round_slots = input_batch.idx_mapping_np[:num_reqs]
            temperature = state.temperature_np[self._round_slots]
            self._round = (
                bool(np.all(temperature == 0.0)),
                input_batch.idx_mapping[:num_reqs],
                temperature == 0.0,
            )
            if self._context_keep is not None and num_reqs == 1:
                self._prompt_rows = input_batch.num_tokens
                if self._window_first_on and self._prompt_rows > TAIL_ROWS:  # not a round
                    self._window_first = not _is_context_only_prefill(input_batch)
        try:
            if turned:
                return self._draft_behind_the_books(input_batch)
            return super().propose(input_batch, *args, **kwargs)
        finally:
            self._round = None
            self._prompt_rows = None
            self._prompt_context = None
            self._window_first = False
            self._late_share = None
            self._round_taps = None

    def _draft_behind_the_books(self, input_batch: InputBatch) -> torch.Tensor:
        """VLLM_V41_BOOKS6: ``propose`` from the query on; what comes before it there is done."""
        steps = self.draft_block
        self.draft_max_seq_len = min(int(input_batch.seq_lens_cpu_upper_bound[0]) + steps, self.max_model_len)
        metadata: dict[str, Any] = {}
        if self.model.query_graph is None or self.model.query_graph.graph is None:
            metadata = self._build_draft_attn_metadata(
                num_reqs=1,
                num_reqs_padded=1,
                num_tokens_padded=steps,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                step=steps,
                causal=self._group_causal,
            )
        self._generate_draft(1, steps, metadata, None, None)
        return self.draft_tokens[:1]

    def _run_model(self, num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode=CUDAGraphMode.NONE):
        """VLLM_V41_BOOKS6: one request's draft rows go in as tokens: the kernel of
        tail6.py embeds them inside the graph. A round behind its books finds every
        input of the captured graph written in place and only replays it."""
        if not self._books_on or num_tokens != self.draft_block or self._group() is not None or attn_metadata is None:
            return super()._run_model(num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode)
        if not attn_metadata:
            return self.model.query_graph.again()
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        ):
            return self.model(
                input_ids=self.input_buffers.input_ids[:num_tokens],
                positions=self.input_buffers.positions[:num_tokens],
                inputs_embeds=None,
            )

    def _stage_target_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        if len(hidden) > len(self.hidden_states):
            # VLLM_V41_DRAFT_FEW_ROWS. A chunk's keys are made by eager work on
            # the rows themselves: no graph reads them, so no address matters.
            return hidden
        return super()._stage_target_hidden(hidden)

    def store_late_context(self) -> None:
        """VLLM_V41_DRAFT_WINDOW_FIRST: the prompt rows before the drafter's
        window. The runner calls it once the drafts are on their way and before
        anything copies the drafter's pages; without a late part it does nothing."""
        if self._late_context is None:
            return
        (taps, positions, by_layer, share), self._late_context = self._late_context, None
        self.model.store_prompt_context(taps, positions, by_layer, share)

    def _combine_aux_hidden_states(self, aux_hidden_states: list[torch.Tensor]):
        """A long prompt chunk with VLLM_V41_DRAFT_CONTEXT_ROWS: the projection
        waits for _precompute_context_kv, where the slots are known. The rows
        handed back are NaN: nothing else may read this chunk's projection.
        VLLM_V41_TAIL6: a round of at most six rows the same way."""
        rows = len(aux_hidden_states[0])
        if self.model.rounds_have_a_tail and rows <= TAIL_ROWS and self._group() is None:
            self._round_taps = aux_hidden_states
            return self.hidden_states.new_full((1, 1), math.nan).expand(rows, self.hidden_states.shape[1])
        if self._prompt_rows is None or self._group() is not None:
            return super()._combine_aux_hidden_states(self._whole_taps(aux_hidden_states))
        assert self._context_keep is not None
        rank = get_tensor_model_parallel_rank()
        share = ContextShare.plan(self._prompt_rows, self._context_keep, rank)
        if self.model.prompts_have_one_matrix:  # so quick that the window need not go first
            share = ContextShare.whole(self._prompt_rows, self._context_keep)
        elif self._window_first and (parts := ContextShare.window_first(self._prompt_rows, self._context_keep, rank)):
            share, self._late_share = parts
            self._log_path(
                "window first",
                "VLLM_V41_DRAFT_WINDOW_FIRST=1 active: a prompt's last %d rows, its drafts, then the %d rows before.",
                share.rows,
                self._late_share.rows,
            )
        if share is None:
            return super()._combine_aux_hidden_states(aux_hidden_states)
        if any(len(tap) != share.tokens for tap in aux_hidden_states):
            raise RuntimeError(
                f"V4.1 draft context: taps of {[len(t) for t in aux_hidden_states]} "
                f"rows for a chunk of {share.tokens}"
            )
        self._prompt_context = (share, aux_hidden_states)
        nan = self.hidden_states.new_full((1, 1), math.nan)
        return nan.expand(share.tokens, self.hidden_states.shape[1])

    def _whole_taps(self, taps: "list[torch.Tensor | LastRows]") -> list[torch.Tensor]:
        """VLLM_V41_TAP_ROWS: a trial run at start wants every row and reads none of the drafts."""
        if self._round is not None and any(isinstance(tap, LastRows) for tap in taps):
            raise RuntimeError("V4.1 draft context: a real step wants rows of the taps that were not kept")
        return [tap.for_a_trial() if isinstance(tap, LastRows) else tap for tap in taps]

    def _group(self) -> "StepPlan | None":
        """This round's multi-request plan (VLLM_V41_MULTI_ROWS), or None."""
        if self._round is None or self._model_state is None:
            return None
        return self._model_state.group_plan

    def _query_needs_eager(self) -> bool:
        # A group's drafter rows are several requests': the B=1 query
        # graphs do not hold them.
        return self._group() is not None

    def _precompute_context_kv(self, hidden_states, positions, slots) -> None:
        if self._round_taps is not None:
            by_layer = self._slots_by_layer(slots)
            if by_layer is not None:  # a dummy run has no slots and leaves no keys
                taps = [tap[: len(positions)] for tap in self._round_taps]
                self.model.store_round_context(taps, positions, by_layer)
            return
        if self._prompt_context is not None:
            share, taps = self._prompt_context
            by_layer = self._slots_by_layer(slots)
            if by_layer is None:
                raise RuntimeError("V4.1 draft context: a real chunk without slots")
            self.model.store_prompt_context(taps, positions, by_layer, share)
            if self._late_share is not None:
                self._late_context = (taps, positions, by_layer, self._late_share)
            return
        plan = self._group()
        if plan is None or slots is None:
            super()._precompute_context_kv(hidden_states, positions, slots)
            return
        bounds = plan.segments.bounds()
        if hidden_states.shape[0] != bounds[-1]:
            raise RuntimeError(
                f"V4.1 DSpark group context: {hidden_states.shape[0]} rows for "
                f"{plan.segments}"
            )
        # Each request's context rows alone (the B=1 M<=6 context graphs).
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            super()._precompute_context_kv(
                hidden_states[b0:b1],
                positions[b0:b1],
                [None if t is None else t[b0:b1] for t in slots]
                if isinstance(slots, list)
                else slots[b0:b1],
            )

    def _require_model_state(self) -> DeepseekV41ModelState:
        if self._model_state is None:
            raise RuntimeError("V4.1 DSpark attention state is not initialized.")
        return self._model_state

    def _coupled_drafts(self, all_greedy: bool) -> bool:
        return coupled_draw.ENABLED and not all_greedy and self.draft_logits is None

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        round_inputs = self._round
        if round_inputs is None or attn_metadata is None:
            # Dummy, profile and capture runs: the MRV2 DSpark path.
            super()._generate_draft(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            return
        all_greedy, idx_mapping, greedy = round_inputs
        plan = self._group()
        with (
            nullcontext()
            if plan is None
            else multi_rows.step(plan.segments.drafts())
        ):
            head_hidden = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
        steps = self.draft_block
        num_sample = num_reqs * steps
        # One request's rows are all of them, in order.
        sample_hidden = head_hidden if self._books_on and num_reqs == 1 else head_hidden[self.sample_indices[:num_sample]]
        # Anchors from the persistent query buffer (V1: self.input_ids[:1]).
        if num_reqs == 1:
            anchor = self.input_buffers.input_ids[:1]
        else:
            anchor = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        plan = self._group()
        if plan is None:
            path = self._select_drafts(
                sample_hidden, anchor, idx_mapping, all_greedy, 0, num_reqs
            )
            paths = (path,) * num_reqs
        else:
            # VLLM_V41_MULTI_ROWS: each request's drafts as when it runs alone
            # (its own greedy/sampled path, B=1 graphs).
            paths = tuple(
                self._select_drafts(
                    sample_hidden[i * steps : (i + 1) * steps],
                    anchor[i : i + 1],
                    idx_mapping[i : i + 1],
                    bool(greedy[i]),
                    i,
                    1,
                )
                for i in range(num_reqs)
            )
        if envs.VLLM_V41_LIVE_ROWS and not {*paths} <= {DraftPath.GREEDY_GRAPH, DraftPath.COUPLED_SHARD}:
            # Only the picks kernel keeps the dead id out of its guesses.
            drafts = self.draft_tokens[:num_reqs, :steps]
            drafts.masked_fill_(drafts == DEAD, 0)
        if self._cut is not None:
            # The confidence cut of every request of
            # the round, from the drafts its path selected. Eager, like this round; reads the drafts only.
            # The proposal's state was decided once when it started: a paused proposal runs none of it.
            phase = self._cut_phase
            if phase is None:
                raise RuntimeError(
                    "V4.1 DSpark real round outside a proposal of the cut"
                )
            if phase.runs:
                self._cut.write_round(
                    phase,
                    self.model,
                    num_reqs,
                    sample_hidden,
                    anchor,
                    self.draft_tokens[:num_reqs, :steps],
                    paths,
                )

    def _select_drafts(
        self,
        sample_hidden: torch.Tensor,
        anchor: torch.Tensor,
        idx_mapping: torch.Tensor,
        all_greedy: bool,
        first: int,
        num_reqs: int,
    ) -> DraftPath:
        """Draft tokens of requests first..first+num_reqs (their rows of the
        round's sample buffers); returns the path that produced them."""
        steps = self.draft_block
        rows = slice(first * steps, (first + num_reqs) * steps)
        # Coupled draws: per-row temperature, stream key and the predicted
        # token's output position P (V1: proposer positions + 1), the same
        # position the target verifies the token at.
        coupled: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if self._books_on and num_reqs == 1 and self._coupled_drafts(all_greedy):
            # VLLM_V41_BOOKS6: the same three without a launch each.
            state = self._require_model_state()
            slot = int(self._round_slots[first])
            coupled = (
                self._shard_accept.on_card(float(state.temperature_np[slot])),
                state.keys_gpu[slot : slot + 1],
                self.sample_pos[rows].view(1, steps),
            )
        elif self._coupled_drafts(all_greedy):
            coupled = (
                self.temperature[idx_mapping].to(torch.float32),
                self._require_model_state().keys_gpu[idx_mapping],
                self.sample_pos[rows].view(num_reqs, steps),
            )

        if envs.VLLM_V41_LIVE_ROWS:
            self.model.weigh_draft_rows(num_reqs == 1 and self._shard_round)
            self._shard_round = False
        if num_reqs == 1 and all_greedy and self.draft_logits is None:
            tokens = self.model.greedy_draft_tokens(sample_hidden, anchor)
            if tokens is not None:
                self._log_path(
                    "greedy_graph",
                    "DeepSeek-V4.1 DSpark (MRV2): greedy B=1 draft graph.",
                )
                self.draft_tokens[first : first + 1, :steps] = tokens.view(1, steps)
                return DraftPath.GREEDY_GRAPH
            self._log_path(
                "greedy_graph_missed",
                "DeepSeek-V4.1 DSpark MRV2 fallback: the greedy B=1 draft graph "
                "did not run (the drafter has none); greedy drafts take the "
                "eager per-step loop (slower).",
                warn=True,
            )
        if coupled is not None:
            if num_reqs == 1:
                temperature, keys, positions = coupled
                if self.model.max_coupling is not None:
                    assert self._round_slots is not None
                    slot = int(self._round_slots[first])
                    self.model.max_coupling.select(slot, int(self._require_model_state().keys_np[slot]))
                tokens = self.model.coupled_shard_draft_tokens(
                    sample_hidden, anchor, temperature, keys, positions[0]
                )
                if tokens is not None:
                    self._log_path(
                        "coupled_shard",
                        "VLLM_V41_COUPLED_DRAFTS (MRV2): keyed drafts from the "
                        "coupled shard graph (VLLM_V41_COUPLED_SHARD).",
                    )
                    self.draft_tokens[first : first + 1, :steps] = tokens.view(1, steps)
                    return DraftPath.COUPLED_SHARD
            if _coupled_shard_enabled():
                self._log_path(
                    "coupled_shard_missed",
                    "VLLM_V41_COUPLED_SHARD MRV2 fallback: the coupled shard "
                    "draft graph did not run (%s); keyed drafts take the fused "
                    "Markov kernels or the per-step loop (slower).",
                    f"{num_reqs} rows; the graph is B=1"
                    if num_reqs != 1
                    else "no Markov shard: check VLLM_V41_MARKOV_SHARD and its "
                    "self-check line",
                    warn=True,
                )

        base_logits = self.model.compute_logits(sample_hidden)
        base_logits = base_logits.view(num_reqs, steps, base_logits.shape[-1])
        prev = anchor.to(torch.long)
        if coupled is not None:
            fused = self.model.coupled_draft_tokens(
                base_logits, prev, *coupled, coupled_draw.DRAFT_TEMP_SCALE
            )
            if fused is not None:
                self._log_path(
                    "coupled_fused",
                    "VLLM_V41_COUPLED_DRAFTS (MRV2): keyed drafts from the "
                    "fused Markov kernels (scale %.3g).",
                    coupled_draw.DRAFT_TEMP_SCALE,
                )
                for step in range(steps):
                    self.draft_tokens[first : first + num_reqs, step] = (
                        self.model.map_draft_to_target(fused[:, step])
                    )
                return DraftPath.COUPLED_FUSED
            self._log_path(
                "coupled_loop",
                "VLLM_V41_COUPLED_DRAFTS MRV2 fallback: keyed drafts, per-step "
                "loop (scale %.3g, slower): the fused Markov kernels did not "
                "run (no Markov table for this vocabulary).",
                coupled_draw.DRAFT_TEMP_SCALE,
                warn=True,
            )
        sample_idx = self.sample_idx_mapping[rows].view(num_reqs, steps)
        sample_pos = self.sample_pos[rows].view(num_reqs, steps)
        for step in range(steps):
            markov_embed = self.model.markov_embed(prev)
            logits = base_logits[:, step] + self.model.markov_bias(markov_embed)
            if coupled is not None:
                temperature, keys, positions = coupled
                sampled = coupled_draw.keyed_argmax(
                    logits,
                    temperature,
                    keys,
                    positions[:, step],
                    coupled_draw.DRAFT_TEMP_SCALE,
                )
                prev = self.model.map_draft_to_target(sampled)
            else:
                prev = self._sample_step(
                    logits, sample_idx[:, step], sample_pos[:, step], step
                )
            self.draft_tokens[first : first + num_reqs, step] = prev
        return DraftPath.STEP_LOOP

    # -------------------------------------------------- keyed verification

    def try_sample_target(
        self,
        model: nn.Module,
        rejection_sampler: Any,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: Any,
        *,
        allow_graph: bool = True,
    ) -> SamplerOutput | None:
        """VLLM_V41_COUPLED_DRAFTS: every verify row takes the target's keyed
        sample argmax(processed + G(key, position)); the longest draft prefix
        equal to those samples is accepted and the sample at the first
        mismatch is emitted (token matching), so the output is the target's
        own keyed samples whatever the drafts were. None (the regular
        rejection sampler) for anything the keyed path does not reproduce."""
        del allow_graph
        if envs.VLLM_V41_ACCEPT_SHARD:
            output = self._accept_from_shards(
                model, rejection_sampler, hidden_states, input_batch, grammar_output
            )
            if output is not None:
                # The next check must take this path too: only it knows a dead draft.
                self._shard_round = not input_batch.has_structured_output_reqs
                self._chosen = self._chosen_alone = input_batch
                return output
        if self.model.max_coupling is not None and input_batch.num_reqs == 1:
            slot = int(input_batch.idx_mapping_np[0])
            self.model.max_coupling.checked_elsewhere(slot, int(self._require_model_state().keys_np[slot]))
        reason = self._keyed_verify_fallback(
            rejection_sampler, hidden_states, input_batch, grammar_output
        )
        if reason is not None:
            if reason not in _EXPECTED_UNKEYED:
                self._log_path(
                    f"verify_unkeyed_{reason}",
                    "VLLM_V41_COUPLED_DRAFTS MRV2 fallback: keyed verification "
                    "off for steps with %s; they take the MRV2 rejection "
                    "sampler, so their sampled outputs follow MRV2's sampler, "
                    "not the V1 runner's keyed streams.",
                    reason,
                    warn=True,
                )
            return None
        sampler = rejection_sampler.sampler
        state = self._require_model_state()
        expanded = input_batch.expanded_idx_mapping
        logits_indices = input_batch.logits_indices
        temperature = sampler.sampling_states.temperature.gpu[expanded]
        keys = state.keys_gpu[expanded]
        # Row i of the logits predicts the token after positions[i].
        positions = input_batch.positions[logits_indices] + 1
        draft_sampled = input_batch.input_ids[logits_indices]

        shard, local_reason = self._local_shard(model, sampler, input_batch)
        if local_reason is not None:
            self._log_path(
                f"verify_local_missed_{local_reason}",
                "VLLM_V41_COUPLED_LOCAL MRV2 fallback: keyed verification from "
                "the gathered logits for steps with %s (slower: full-vocabulary "
                "gather and the sampler's processing).",
                local_reason,
                warn=True,
            )
        if shard is not None:
            self._log_path(
                "verify_local",
                "VLLM_V41_COUPLED_DRAFTS (MRV2): keyed verification from the "
                "vocabulary shards (VLLM_V41_COUPLED_LOCAL).",
            )
            local = model.local_logits(hidden_states, shard.n).to(torch.float32)
            local.div_(temperature.unsqueeze(-1))
            sampled = shard(local, temperature, keys, positions)
            if _local_check_enabled():
                self._check_local(
                    model,
                    sampler,
                    hidden_states,
                    input_batch,
                    temperature,
                    keys,
                    positions,
                    sampled,
                )
        else:
            self._log_path(
                "verify_gathered",
                "VLLM_V41_COUPLED_DRAFTS (MRV2): keyed verification from the "
                "gathered logits after the MRV2 sampler's processing.",
            )
            processed = self._processed_logits(
                model, sampler, hidden_states, input_batch
            )
            sampled = coupled_draw.keyed_argmax(processed, temperature, keys, positions)
            if coupled_draw.TRACE:
                coupled_draw.trace_rows(
                    processed, temperature, keys, positions, sampled
                )
        sampled_ids, num_sampled = greedy_verify(
            sampled,
            draft_sampled,
            input_batch.cu_num_logits,
            rejection_sampler.num_speculative_steps,
        )
        return SamplerOutput(
            sampled_token_ids=sampled_ids,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
        )

    def _accept_from_shards(
        self,
        model: nn.Module,
        rejection_sampler: Any,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: Any,
    ) -> SamplerOutput | None:
        """VLLM_V41_ACCEPT_SHARD: one launch for a single request's round, greedy
        or sampled at plain temperature. None for every other step: it takes
        the path it took before. Host reads only, the same on every rank.

        VLLM_V41_ONE_CHOICE: also for a request that wants log-probabilities.
        On the path before, each card chooses from its own gathered copy of the
        logits and nothing compares the four choices; once one card's
        differed and the first stage's Engram reader refused the round. Here the
        four cards choose together and the gathered copy only fills the report."""
        rows = hidden_states.shape[0]
        if input_batch.num_reqs != 1 or rows > ACCEPT_ROWS:
            return None
        if input_batch.num_tokens != rows:  # a prompt chunk's end: rows are picked by index
            return None
        sampler = None if rejection_sampler is None else rejection_sampler.sampler
        # Log-probabilities after the sampler's processing need its own tensors.
        reported = (
            envs.VLLM_V41_ONE_CHOICE
            and sampler is not None
            and sampler.logprobs_mode == "raw_logprobs"
        )
        reason = self._keyed_verify_fallback(
            rejection_sampler, hidden_states, input_batch, grammar_output,
            greedy=True, reported=reported,
        )
        if reason is not None:
            return None
        slot = int(input_batch.idx_mapping_np[0])
        states = sampler.sampling_states
        if states.temperature.np[slot] != 0.0 and (
            coupled_draw.TRACE
            or states.top_k.np[slot] != states.vocab_size
            or states.top_p.np[slot] != 1.0
            or states.min_p.np[slot] != 0.0
        ):
            return None
        if self._shard_accept is None:
            raise RuntimeError("VLLM_V41_ACCEPT_SHARD: load_model did not build the kernel")
        accept = self._shard_accept
        # Before the choice: a collective, and the choice does not depend on it.
        wanted = reported and self._wants_logprobs(sampler, input_batch.idx_mapping_np[:1])
        gathered = v41_four_alike.see_scores(model.compute_logits(hidden_states)) if wanted else None

        def output(tokens: torch.Tensor, kept: torch.Tensor) -> SamplerOutput:
            return SamplerOutput(
                sampled_token_ids=tokens,
                logprobs_tensors=None if gathered is None else rejection_sampler._get_logprobs_tensors(
                    input_batch, tokens, kept, gathered
                ),
                num_nans=None,
                num_sampled=kept,
            )

        temperature = (
            accept.on_card(float(states.temperature.np[slot]))
            if envs.VLLM_V41_ACCEPT_TEMP
            else states.temperature.gpu[slot : slot + 1]
        )
        coupling = None if input_batch.copied else self.model.max_coupling
        if coupling is not None and states.temperature.np[slot] != 0.0:
            tokens, kept = coupling.check(
                model.local_logits(hidden_states, accept.count),
                slot,
                temperature,
                self._require_model_state().keys_gpu[slot : slot + 1],
                input_batch.positions[:rows],
                input_batch.input_ids[:rows],
                rejection_sampler.num_speculative_steps + 1,
            )
            return output(tokens, kept)
        tokens, kept = accept(
            model.local_logits(hidden_states, accept.count),
            temperature,
            self._require_model_state().keys_gpu[slot : slot + 1],
            input_batch.positions[:rows],
            input_batch.input_ids[:rows],
            rejection_sampler.num_speculative_steps + 1,
            DEAD if envs.VLLM_V41_LIVE_ROWS else -1,
        )
        return output(tokens, kept)

    @staticmethod
    def _wants_logprobs(sampler: Any, idx_np: np.ndarray) -> bool:
        return (
            sampler.sampling_states.max_num_logprobs(idx_np) != NO_LOGPROBS
            or sampler.logprob_token_ids_state.max_num_token_ids(idx_np) != 0
        )

    def _keyed_verify_fallback(
        self,
        rejection_sampler: Any,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: Any,
        *,
        greedy: bool = False,
        reported: bool = False,
    ) -> str | None:
        """Why this step takes the regular rejection sampler; None when the
        keyed path gives the exact output distribution. ``reported``: the
        caller fills in the log-probabilities itself. The checks mirror
        the V1 gate (v1/sample/rejection_sampler._coupled_sampling_enabled)
        on MRV2's sampler states; all are host reads, no sync."""
        if not coupled_draw.ENABLED:
            return "off"
        if grammar_output is not None:
            return "grammar"
        if self.draft_logits is not None:
            return "probabilistic_drafts"
        if rejection_sampler is None or (
            rejection_sampler.synthetic_conditional_rates is not None
        ):
            return "synthetic"
        sampler = rejection_sampler.sampler
        if sampler.compute_nans:
            return "compute_nans"
        idx_np = input_batch.idx_mapping_np[: input_batch.num_reqs]
        if not greedy and np.all(sampler.sampling_states.temperature.np[idx_np] == 0.0):
            return "all_greedy"
        if not reported and sampler.sampling_states.max_num_logprobs(idx_np) != NO_LOGPROBS:
            return "logprobs"
        if not reported and sampler.logprob_token_ids_state.max_num_token_ids(idx_np) != 0:
            return "logprob_token_ids"
        if np.any(sampler.logit_bias_state.use_logit_bias[idx_np]):
            return "logit_bias"
        if np.any(sampler.penalties_state.use_penalty[idx_np]):
            return "penalties"
        if np.any(sampler.bad_words_state.num_bad_words.np[idx_np]):
            return "bad_words"
        if (
            hidden_states.shape[0]
            != input_batch.num_reqs + input_batch.num_draft_tokens
        ):
            return "layout"
        return None

    def _processed_logits(
        self,
        model: nn.Module,
        sampler: Any,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> torch.Tensor:
        logits = model.compute_logits(hidden_states)
        logits_indices = input_batch.logits_indices
        return sampler.apply_sampling_params(
            logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping_np,
            input_batch.positions[logits_indices],
            input_batch.input_ids[logits_indices],
            input_batch.expanded_local_pos,
        )

    def _local_shard(
        self, model: nn.Module, sampler: Any, input_batch: InputBatch
    ) -> tuple[Any, str | None]:
        """(KeyedShard, None) when the step's processing is the temperature
        division alone (coupled_draw.local_fallback's conditions on MRV2
        states); (None, reason) when VLLM_V41_COUPLED_LOCAL=1 cannot apply;
        (None, None) when it is off."""
        if not _local_enabled():
            return None, None
        if coupled_draw.TRACE:
            return None, "VLLM_V41_COUPLED_TRACE"
        states = sampler.sampling_states
        idx_np = input_batch.idx_mapping_np[: input_batch.num_reqs]
        if not np.all(states.temperature.np[idx_np] > 0.0):
            return None, "greedy rows in a sampled batch"
        if np.any(states.top_k.np[idx_np] != states.vocab_size):
            return None, "top_k"
        if np.any(states.top_p.np[idx_np] != 1.0):
            return None, "top_p"
        if np.any(states.min_p.np[idx_np] != 0.0):
            return None, "min_p"
        shard = self._v41_keyed_shard(model)
        return shard, None if shard is not None else "no vocabulary shard layout"

    def _v41_keyed_shard(self, model: nn.Module):
        """coupled_draw.KeyedShard for the target's vocabulary shard, built
        once; None when the model does not lay its logits out as shards."""
        if self._keyed_shard is not False:
            return self._keyed_shard
        shard = None
        local_vocab = getattr(model, "local_vocab", None)
        layout = local_vocab() if callable(local_vocab) else None
        if layout is not None:
            from vllm.distributed import (
                get_tp_group,
                tensor_model_parallel_all_reduce,
            )

            group = get_tp_group()
            shard = coupled_draw.KeyedShard(
                *layout,
                group.rank_in_group,
                group.world_size,
                tensor_model_parallel_all_reduce,
            )
        logger.info(
            "V4.1 coupled local verify (VLLM_V41_COUPLED_LOCAL, MRV2): %s",
            f"vocabulary shard {layout[0]}+{layout[1]}"
            if layout
            else "gathered logits only",
        )
        self._keyed_shard = shard
        return shard

    def _check_local(
        self,
        model: nn.Module,
        sampler: Any,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        temperature: torch.Tensor,
        keys: torch.Tensor,
        positions: torch.Tensor,
        sampled: torch.Tensor,
    ) -> None:
        """Debug (VLLM_V41_COUPLED_LOCAL_CHECK): the gathered keyed picks for
        the same step; counts steps that differ (host sync; every rank runs it,
        so the all-gathers pair up)."""
        processed = self._processed_logits(model, sampler, hidden_states, input_batch)
        want = coupled_draw.keyed_argmax(processed, temperature, keys, positions)
        check = self._local_check
        check[0] += 1
        if not torch.equal(want, sampled):
            check[1] += 1
            logger.warning(
                "V4.1 coupled local verify (MRV2): picks differ from the "
                "gathered path (%d of %d steps)",
                check[1],
                check[0],
            )
        if check[0] % 200 == 0:
            logger.info(
                "V4.1 coupled local verify check (MRV2): %d mismatched of %d steps",
                check[1],
                check[0],
            )


def _raise_if_verify_truncation(device: torch.device) -> None:
    """The V1 runner masks drafts at verify positions the native expert
    planner did not compute (VLLM_V41_TRUNC, gguf_shared_runtime.current_trunc;
    the cutoff is set per step by VLLM_V41_TRUNC_CUTOFF). The planner
    truncates only with a cold expert set and free-slot exchange
    (VLLM_V41_SWAP_FREE=1) or a nonzero cutoff. Model Runner V2 has neither the
    mask nor the cutoff, so it refuses such a planner. A cold set of zero has
    no planner (current_trunc is None) and runs."""
    import vllm.envs as envs
    from vllm.model_executor.layers.quantization import gguf_shared_runtime

    swap_free = (envs.VLLM_V41_SWAP_FREE or "")[:1] == "1"
    cutoff = int(envs.VLLM_V41_TRUNC_CUTOFF or "0") != 0
    if not (swap_free or cutoff):
        return
    if gguf_shared_runtime.current_trunc(device) is not None:
        raise RuntimeError(
            "DeepSeek-V4.1 under Model Runner V2: verify truncation "
            "(VLLM_V41_SWAP_FREE=1 or VLLM_V41_TRUNC_CUTOFF with a cold expert "
            "set) is applied and masked only by the V1 runner. Set "
            "VLLM_V41_SWAP_FREE=0 and VLLM_V41_TRUNC_CUTOFF=0, keep every "
            "expert resident, or use VLLM_USE_V2_MODEL_RUNNER=0."
        )


# Verify fallbacks that are not a missed fast path: coupled drafts off, or an
# all-greedy step (token matching against the target argmax already).
_EXPECTED_UNKEYED = frozenset({"off", "all_greedy"})


def _local_enabled() -> bool:
    import vllm.envs as envs

    return envs.VLLM_V41_COUPLED_LOCAL == "1"


def _coupled_shard_enabled() -> bool:
    import vllm.envs as envs

    return envs.VLLM_V41_COUPLED_SHARD == "1"


def _local_check_enabled() -> bool:
    import vllm.envs as envs

    return envs.VLLM_V41_COUPLED_LOCAL_CHECK == "1"
