# Copyright 2024 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from types import MethodType
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.utils.data import Dataset, IterableDataset, Subset
from transformers import LogitsProcessor, LogitsProcessorList, Seq2SeqTrainer, StoppingCriteria, StoppingCriteriaList
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.integrations.fsdp import is_fsdp_managed_module
from transformers.trainer_utils import PredictionOutput
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler
from .distributed import exclude_static_graph_from_ddp
from .paired_replay import PairedReplayMixin, clear_adapting_lora_gradients
from .replay_window import ReplayWindowMixin
from .wrapper_ablation import ResponseWrapperFreeCollator, disabled_injection_kinds, strip_response_wrappers
from ...model.recommendation.token_stream import IncrementalTokenRows, shared_token_readback
from ...model.recommendation.in_batch import IN_BATCH_METRICS, STAT_FIELDS, EXTRA_POOL_FIELDS, EXTRA_COUNT_FIELDS
from ...model.recommendation.evidence_contrastive import EVIDENCE_METRICS


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import DataArguments, FinetuningArguments


logger = logging.get_logger(__name__)
TARGET_ITEM_PATTERN = re.compile(r"^\s*(\d+)\s*#")
HISTORY_ITEM_PATTERN = re.compile(r"(?<!\d)(\d+)\s*#")
TRAIN_STEP_LOSS_LOG = "train_step_loss_log.jsonl"
TRAIN_GRADIENT_LOG = "train_gradient_log.jsonl"
GENERATED_REPLAY_FALLBACK_LOG = "generated_replay_label_fallbacks.jsonl"
RANKING_EVAL_KS = (1, 5, 10, 20, 50)
DECODE_GRAPH_METRICS = tuple(f"generated_replay_cuda_graph_{name}" for name in ("captures", "replays", "fallbacks"))


class _GeneratedReplayQueryCompletionTracker:
    """Track rows whose generated continuation contains a validated recommendation query anchor."""

    def __init__(
        self,
        prompt_length: int,
        tokenizer: Any,
        anchor_mode: str,
        item_emb_token_id: Optional[int],
        validate_response: Callable[[List[int]], Tuple[List[int], Optional[int], Optional[str]]],
    ) -> None:
        self.prompt_length = int(prompt_length)
        self.tokenizer = tokenizer
        self.anchor_mode = str(anchor_mode).lower()
        self.item_emb_token_id = int(item_emb_token_id) if item_emb_token_id is not None else None
        self.validate_response = validate_response
        self.done: List[bool] = []
        self.completion_lengths: List[Optional[int]] = []
        self.failure_reasons: List[Optional[str]] = []
        self.token_rows = IncrementalTokenRows(self.prompt_length)
        self._last_token_text = {}

        self.item_name_pattern = tuple(
            int(token_id) for token_id in tokenizer.encode("<item_name>", add_special_tokens=False)
        )

    @staticmethod
    def _ends_with(sequence: List[int], pattern: Tuple[int, ...]) -> bool:
        return bool(pattern) and len(sequence) >= len(pattern) and tuple(sequence[-len(pattern) :]) == pattern

    def _is_anchor_candidate(self, response_token_ids: List[int]) -> bool:
        if not response_token_ids:
            return False
        if self.anchor_mode == "step3_item_emb":
            return self.item_emb_token_id is not None and int(response_token_ids[-1]) == self.item_emb_token_id
        if self.anchor_mode != "step3_item_name_end":
            return False
        if self._ends_with(response_token_ids, self.item_name_pattern):
            return True

        # Handle context-dependent BPE boundaries without decoding the full response on every token.
        last_id = response_token_ids[-1]
        if last_id not in self._last_token_text:
            try:
                self._last_token_text[last_id] = self.tokenizer.decode(
                    [last_id], skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
            except TypeError:
                self._last_token_text[last_id] = self.tokenizer.decode([last_id], skip_special_tokens=False)
        last_token_text = self._last_token_text[last_id]
        if ">" not in last_token_text:
            return False
        try:
            tail_text = self.tokenizer.decode(
                response_token_ids[-64:], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        except TypeError:
            tail_text = self.tokenizer.decode(response_token_ids[-64:], skip_special_tokens=False)
        return "<item_name>" in tail_text

    def update(self, input_ids: torch.LongTensor) -> torch.BoolTensor:
        batch_size = int(input_ids.shape[0])
        if len(self.done) != batch_size:
            self.done = [False] * batch_size
            self.completion_lengths = [None] * batch_size
            self.failure_reasons = [None] * batch_size

        response_rows = self.token_rows.update(input_ids)
        for row_idx in range(batch_size):
            if self.done[row_idx]:
                continue
            response_token_ids = response_rows[row_idx]
            if not self._is_anchor_candidate(response_token_ids):
                continue

            _, query_position, failure_reason = self.validate_response(response_token_ids)
            self.failure_reasons[row_idx] = failure_reason
            if query_position is not None and failure_reason is None:
                self.done[row_idx] = True
                self.completion_lengths[row_idx] = len(response_token_ids)

        return torch.tensor(self.done, dtype=torch.bool, device=input_ids.device)


class _GeneratedReplaySuppressEosUntilQuery(LogitsProcessor):
    """Prevent a generated-replay row from ending before its query anchor is usable."""

    def __init__(self, tracker: _GeneratedReplayQueryCompletionTracker, eos_token_ids: Sequence[int]) -> None:
        self.tracker = tracker
        self.eos_token_ids = tuple(int(token_id) for token_id in eos_token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        query_ready = self.tracker.update(input_ids)
        # nonzero() on CUDA synchronizes the CPU to discover the result size.
        # A fixed-size device mask gives exactly the same EOS scores.
        unfinished_rows = ~query_ready
        for token_id in self.eos_token_ids:
            if 0 <= token_id < int(scores.shape[-1]):
                scores[:, token_id].masked_fill_(unfinished_rows, torch.finfo(scores.dtype).min)
        return scores


class _GeneratedReplayStopOnQuery(StoppingCriteria):
    """Stop each generated-replay row immediately after its query anchor validates."""

    def __init__(self, tracker: _GeneratedReplayQueryCompletionTracker) -> None:
        self.tracker = tracker

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> torch.BoolTensor:
        return self.tracker.update(input_ids)


class _NegativeChunkDataset(Dataset):
    """Stable sample IDs, with optional repetition per active BPR negative chunk."""

    def __init__(self, dataset: Dataset, num_chunks: int) -> None:
        self.dataset = dataset
        self.num_chunks = int(num_chunks)

    def __len__(self) -> int:
        return len(self.dataset) * self.num_chunks

    def __getitem__(self, index: int) -> Dict[str, Any]:
        original_sample_index, chunk_index = divmod(int(index), self.num_chunks)
        feature = dict(self.dataset[original_sample_index])
        feature["bpr_negative_sample_index"] = original_sample_index
        feature["bpr_negative_chunk_index"] = chunk_index
        return feature


class _NegativeChunkDataCollator:
    """Preserve query labels while suppressing repeated LM loss after chunk zero."""

    def __init__(self, data_collator: Callable) -> None:
        self.data_collator = data_collator

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not features or "bpr_negative_chunk_index" not in features[0]:
            return self.data_collator(features)

        clean_features: List[Dict[str, Any]] = []
        sample_indices: List[int] = []
        chunk_indices: List[int] = []
        for feature in features:
            clean_feature = dict(feature)
            sample_indices.append(int(clean_feature.pop("bpr_negative_sample_index")))
            chunk_indices.append(int(clean_feature.pop("bpr_negative_chunk_index")))
            clean_features.append(clean_feature)

        batch = self.data_collator(clean_features)
        labels = batch.get("labels")
        if torch.is_tensor(labels):
            batch["recommendation_query_labels"] = labels.clone()
            repeated_lm_mask = torch.tensor(chunk_indices, dtype=torch.long).ne(0)
            labels[repeated_lm_mask] = IGNORE_INDEX

        batch["bpr_negative_sample_index"] = torch.tensor(sample_indices, dtype=torch.long)
        batch["bpr_negative_chunk_index"] = torch.tensor(chunk_indices, dtype=torch.long)
        return batch


class CustomSeq2SeqTrainer(ReplayWindowMixin, PairedReplayMixin, Seq2SeqTrainer):
    r"""
    Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE.
    """

    def _save(self, output_dir=None, state_dict=None):
        super()._save(output_dir, state_dict)
        from ...model.recommendation.cf_backend import save_cf_config
        save_cf_config(self.model, output_dir or self.args.output_dir)

    @staticmethod
    def _clear_interleave_generation_state(model: "torch.nn.Module") -> None:
        """Reset generation-only wrapper state on the underlying causal LM."""
        candidates = [model]
        if hasattr(model, "module"):
            candidates.append(model.module)
        if hasattr(model, "get_base_model"):
            try:
                candidates.append(model.get_base_model())
            except Exception:
                pass

        seen = set()
        for candidate in candidates:
            if candidate is None or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            clear_fn = getattr(candidate, "clear_interleave_generation_state", None)
            if callable(clear_fn):
                clear_fn()
                return

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        data_args: Optional["DataArguments"] = None,
        **kwargs,
    ) -> None:
        if kwargs.get("train_dataset") is not None and disabled_injection_kinds(finetuning_args):
            # Before negative-chunk masking and Trainer's accumulation-window
            # label count: both LM inputs and their loss denominator are clean.
            kwargs["data_collator"] = ResponseWrapperFreeCollator(
                kwargs["data_collator"], kwargs["tokenizer"], disabled_injection_kinds(finetuning_args)
            )
            logger.info_rank0("Response wrappers removed before LM collation; prompt IDs are preserved.")
        negative_chunk_size = int(finetuning_args.bpr_negative_chunk_size)
        total_negatives = int(finetuning_args.bpr_num_negatives)
        enable_negative_chunking = (
            bool(finetuning_args.enable_recommendation_train)
            and bool(finetuning_args.enable_bpr_loss)
            and negative_chunk_size > 0
            and finetuning_args.recommendation_negative_sampling == "fixed_num"
        )
        index_static_replay = getattr(finetuning_args, "generated_replay_trajectory_mode", "online") != "online"
        if enable_negative_chunking or index_static_replay:
            train_dataset = kwargs.get("train_dataset")
            if isinstance(train_dataset, IterableDataset):
                raise ValueError("Indexed replay/BPR chunks require a map-style training dataset.")
            if train_dataset is not None:
                # Static token lookup needs stable IDs even when BPR is off.
                # One chunk preserves exactly one visit per original sample;
                # the metadata does not enable the model's BPR loss/sampler.
                num_negative_chunks = total_negatives // negative_chunk_size if enable_negative_chunking else 1
                kwargs["train_dataset"] = _NegativeChunkDataset(train_dataset, num_negative_chunks)
                kwargs["data_collator"] = _NegativeChunkDataCollator(kwargs["data_collator"])

        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: "PreTrainedTokenizer" = kwargs.get("tokenizer")

        super().__init__(**kwargs)
        graph_buffers = exclude_static_graph_from_ddp(self.model)
        if graph_buffers:
            logger.info_rank0("Exclude immutable sparse graph buffers from DDP broadcast: %s", graph_buffers)
        if getattr(self.model.config, "model_type", None) == "qwen3_5_text":
            # HF 5.3 configures Accelerate with the accumulation count, unlike
            # the archived HF 4 trainer. LM already uses window token counts
            # and recommendation means use window query counts below. Trainer
            # owns the accumulation loop and explicitly sets synchronization;
            # Accelerate must not divide these normalized losses a second time.
            self.accelerator.gradient_accumulation_steps = 1
        self.finetuning_args = finetuning_args
        if finetuning_args.recommendation_negative_sampling == "in_batch":
            host = self._get_ranking_host_model()
            if (finetuning_args.in_batch_negative_filter == "all_positives"
                    and not getattr(host, "negative_sampling_positives_loaded", False)):
                raise RuntimeError("in_batch all_positives requires successfully loaded training positive exclusions.")
        self.data_args = data_args
        self._train_loss_component_sums: Dict[str, float] = defaultdict(float)
        self._train_loss_component_steps = 0
        self._last_train_loss_component_logs: Dict[str, float] = {}
        self._train_step_report_index = 0
        self._eval_user_rating_ge3_items: Optional[Dict[int, set]] = None
        self._eval_user_rating_ge3_path: Optional[str] = None
        self._train_step_loss_log_initialized = False
        self._train_gradient_log_initialized = False
        self._gradient_monitor_sums: Dict[str, float] = defaultdict(float)
        self._gradient_monitor_steps = 0
        self._current_aux_window_valid_query_count: Optional[int] = None
        self._num_negative_chunks = total_negatives // negative_chunk_size if enable_negative_chunking else 1
        self._generated_cot_replay_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._generated_replay_query_hidden_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._generated_replay_hidden_cache_warning_emitted = False
        self._generated_replay_dual_forward_phase: Optional[str] = None
        self._generated_replay_dual_lm_metrics: Dict[str, torch.Tensor] = {}
        self._generated_replay_dual_lm_forward_active = False
        self._generated_replay_dual_lm_loss_scale = 1.0
        self._last_generated_replay_label_fallback_records: List[Dict[str, Any]] = []
        self._eval_query_hidden_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._eval_query_hidden_cache_warning_emitted = False
        self._last_eval_query_hidden_cache_metrics: Dict[str, float] = {}
        self._active_prediction_gen_kwargs: Dict[str, Any] = {}
        if enable_negative_chunking:
            logger.info_rank0(
                "Expanded each training sample into %s BPR negative chunks (%s total negatives, %s per chunk).",
                self._num_negative_chunks,
                total_negatives,
                negative_chunk_size,
            )
        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        collab_max_gn = float(os.environ.get("COLLAB_PROJ_MAX_GRAD_NORM", "0") or 0.0)
        collab_clip_start_step = int(os.environ.get("COLLAB_PROJ_CLIP_START_STEP", "0") or 0)
        if collab_max_gn > 0.0:
            orig_clip = self.accelerator.clip_grad_norm_
            self._collab_grad_clip_count = 0

            def _clip_with_collab_cap(parameters, max_norm, norm_type=2):
                total_norm = orig_clip(parameters, max_norm, norm_type=norm_type)
                if math.isfinite(float(max_norm)) and int(self.state.global_step) >= collab_clip_start_step:
                    collab_params = [
                        p
                        for name, p in self.model.named_parameters()
                        if "collab_proj" in name and p.requires_grad and p.grad is not None
                    ]
                    if collab_params:
                        pre_norm = float(
                            torch.nn.utils.clip_grad_norm_(collab_params, collab_max_gn, norm_type=norm_type).item()
                        )
                        if pre_norm > collab_max_gn:
                            self._collab_grad_clip_count += 1
                            if self._collab_grad_clip_count == 1 or int(self.state.global_step) >= 500:
                                logger.info_rank0(
                                    "collab_proj grad clip #%d at step=%d: pre_norm=%.4f -> %.4f",
                                    self._collab_grad_clip_count,
                                    int(self.state.global_step),
                                    pre_norm,
                                    collab_max_gn,
                                )
                return total_norm

            self.accelerator.clip_grad_norm_ = _clip_with_collab_cap
            logger.info_rank0(
                "Using per-group collab_proj grad clip: max_norm=%.4f, start_step=%d",
                collab_max_gn,
                collab_clip_start_step,
            )

    @staticmethod
    def _eval_no_miss_enabled() -> bool:
        return os.environ.get("EVAL_NO_MISS_RECOVERY", "0").strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _eval_early_stop_on_query_enabled() -> bool:
        return os.environ.get("EVAL_EARLY_STOP_ON_QUERY", "0").strip().lower() in {"1", "true", "yes", "on"}

    def _reset_train_loss_component_accumulator(self) -> None:
        self._train_loss_component_sums = defaultdict(float)
        self._train_loss_component_steps = 0
        self._in_batch_log_rows = []

    def _get_train_loss_component_log_keys(self) -> Tuple[str, ...]:
        return (
            "lm_loss",
            "lm_loss_weighted",
            "recommendation_util_loss",
            "recommendation_util_loss_weighted",
            "recommendation_util_query_count",
            "recommendation_bpr_loss",
            "recommendation_bpr_loss_weighted",
            "recommendation_full_item_ce_loss",
            "recommendation_full_item_ce_loss_weighted",
            "recommendation_infonce_loss",
            "recommendation_infonce_loss_weighted",
            "segt_valid_sample_count",
            "segt_infonce_loss",
            "segt_cos_loss",
            "segt_recognition_loss",
            "segt_recognition_loss_weighted",
            "segt_category_loss",
            "segt_category_loss_weighted",
            "segt_total_loss",
            "segt_category_valid_answer_count",
            "recommendation_valid_sample_count",
            "recommendation_query_kept_count",
            "recommendation_dummy_zero_flag",
            "recommendation_bpr_query_count",
            "recommendation_full_item_ce_query_count",
            "recommendation_infonce_query_count",
            "gnn_injection_gate_logit",
            "gnn_injection_gate_value",
            "generated_replay_cache_hit_count",
            "generated_replay_cache_miss_count",
            "generated_replay_failure_count",
            "generated_replay_hidden_cache_hit_count",
            "generated_replay_hidden_cache_miss_count",
            "generated_replay_hidden_cache_disabled_count",
            "generated_replay_hidden_cache_failure_count",
            "generated_replay_generation_seconds",
            "generated_replay_generation_call_count",
            "generated_replay_generation_batch_size",
            "generated_replay_generated_token_count",
            "generated_replay_lm_forward_rate",
            "generated_replay_lm_loss_scale",
            "generated_replay_early_stop_count",
            "generated_replay_query_retry_count",
            "generated_replay_query_guard_failure_count",
            "generated_replay_label_fallback_count",
            "generated_replay_replay_forward_seconds",
            *DECODE_GRAPH_METRICS,
            *IN_BATCH_METRICS,
            *EVIDENCE_METRICS,
            *self._get_gradient_metric_keys(),
        )

    @staticmethod
    def _get_gradient_group_names() -> Tuple[str, ...]:
        return (
            "lora",
            "collab_proj",
            "semantic_proj",
            "step3_query_token",
            "recommendation_query_proj",
            "recommendation_item_proj",
            "recommendation_infonce_proj",
            "lightgcn_encoder",
            "graph_injection_gate",
            "shared_graph_proj",
            "other_trainable",
        )

    @staticmethod
    def _get_gradient_metric_keys() -> Tuple[str, ...]:
        metric_keys = []
        for group_name in CustomSeq2SeqTrainer._get_gradient_group_names():
            metric_keys.extend(
                (
                    f"gradient_{group_name}_norm",
                    f"gradient_{group_name}_trainable_params",
                    f"gradient_{group_name}_grad_params",
                    f"gradient_{group_name}_grad_param_fraction",
                )
            )
        return tuple(metric_keys)

    @staticmethod
    def _gradient_group_for_parameter(name: str) -> str:
        if "lora_" in name:
            return "lora"
        if "collab_proj" in name:
            return "collab_proj"
        if "semantic_proj" in name:
            return "semantic_proj"
        if "step3_query_token" in name:
            return "step3_query_token"
        if "recommendation_single_query_proj" in name or "recommendation_dual_query_proj" in name:
            return "recommendation_query_proj"
        if "recommendation_dual_item_proj" in name:
            return "recommendation_item_proj"
        if "recommendation_infonce_proj" in name:
            return "recommendation_infonce_proj"
        if "lightgcn_encoder" in name:
            return "lightgcn_encoder"
        if "graph_injection_gate" in name:
            return "graph_injection_gate"
        if "shared_graph_proj" in name:
            return "shared_graph_proj"
        return "other_trainable"

    def _collect_gradient_metrics(self, model: torch.nn.Module) -> Dict[str, float]:
        """Collect module-level gradients after backward, before optimizer.step()."""
        groups = self._get_gradient_group_names()
        stats = {
            group_name: {"trainable": 0, "grad": 0, "sumsq": None}
            for group_name in groups
        }

        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            group_name = self._gradient_group_for_parameter(name)
            group = stats[group_name]
            group["trainable"] += int(parameter.numel())
            if parameter.grad is None:
                continue

            gradient = parameter.grad.detach().float()
            group["grad"] += int(parameter.numel())
            squared_norm = gradient.pow(2).sum()
            if group["sumsq"] is None:
                group["sumsq"] = squared_norm
            else:
                group["sumsq"] = group["sumsq"] + squared_norm

        # Keep the original mean-of-rank-norms definition, with one collective
        # and one device-to-host transfer for all module groups.
        norms = torch.stack([
            torch.sqrt(stats[name]["sumsq"]).to(device=self.accelerator.device, dtype=torch.float32)
            if stats[name]["sumsq"] is not None else torch.zeros((), device=self.accelerator.device)
            for name in groups
        ])
        reduced_norms = self.accelerator.reduce(norms, reduction="mean").tolist()
        metrics: Dict[str, float] = {}
        for group_name, norm in zip(groups, reduced_norms):
            group = stats[group_name]
            trainable_params = float(group["trainable"])
            grad_params = float(group["grad"])
            grad_fraction = (
                grad_params / trainable_params if trainable_params > 0.0 else 0.0
            )
            metrics[f"gradient_{group_name}_norm"] = norm
            metrics[f"gradient_{group_name}_trainable_params"] = trainable_params
            metrics[f"gradient_{group_name}_grad_params"] = grad_params
            metrics[f"gradient_{group_name}_grad_param_fraction"] = grad_fraction
        return metrics

    def _should_collect_gradient_metrics(self) -> bool:
        # HF sets sync_gradients before training_step, also for partial final
        # accumulation windows. Observe the complete gradient before clipping.
        if not getattr(getattr(self, "accelerator", None), "sync_gradients", True):
            return False
        interval = int(getattr(self.finetuning_args, "gradient_monitor_steps", 0) or
                       getattr(self.state, "logging_steps", 0) or
                       getattr(getattr(self, "args", None), "logging_steps", 1) or 1)
        step = int(self.state.global_step) + 1
        return step == 1 or step % max(interval, 1) == 0 or step == getattr(self.state, "max_steps", -1)

    def _accumulate_gradient_metrics(self, metrics: Dict[str, float]) -> None:
        if not metrics:
            return
        for key, value in metrics.items():
            self._gradient_monitor_sums[key] += float(value)
        self._gradient_monitor_steps += 1

    def _reset_gradient_monitor_accumulator(self) -> None:
        self._gradient_monitor_sums = defaultdict(float)
        self._gradient_monitor_steps = 0

    def _write_gradient_log(self, metrics: Dict[str, float]) -> None:
        if not self.args.should_save or not self.is_world_process_zero():
            return
        output_dir = getattr(self.args, "output_dir", None)
        if not output_dir:
            return
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, TRAIN_GRADIENT_LOG)
        if not self._train_gradient_log_initialized:
            if getattr(self.args, "overwrite_output_dir", False) and os.path.exists(log_path):
                os.remove(log_path)
            self._train_gradient_log_initialized = True

        record = {
            "train_step": self._train_step_report_index,
            "optimizer_step": int(self.state.global_step),
            "epoch": float(self.state.epoch) if self.state.epoch is not None else None,
            **metrics,
        }
        with open(log_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    @override
    def _load_rng_state(self, checkpoint):
        super()._load_rng_state(checkpoint)
        if checkpoint and self.finetuning_args.generated_replay_trajectory_mode == "checkpoint_once":
            from .trajectory_refresh import audit_restored_rng
            audit_restored_rng(self, checkpoint)

    @override
    def get_batch_samples(self, epoch_iterator, num_batches, device=None):
        batch_samples, num_items_in_batch = super().get_batch_samples(epoch_iterator, num_batches, device or self.args.device)

        valid_query_count = 0
        has_target_item_ids = False
        for batch in batch_samples:
            target_item_ids = batch.get("target_item_id")
            if target_item_ids is None:
                continue

            has_target_item_ids = True
            if torch.is_tensor(target_item_ids):
                valid_query_count += int(target_item_ids.ge(0).sum().item())
            elif isinstance(target_item_ids, (list, tuple)):
                valid_query_count += sum(int(target_item_id) >= 0 for target_item_id in target_item_ids)
            else:
                valid_query_count += int(int(target_item_ids) >= 0)

        if has_target_item_ids and self.args.average_tokens_across_devices:
            count_tensor = torch.tensor(valid_query_count, device=self.accelerator.device, dtype=torch.long)
            valid_query_count = int(self.accelerator.gather(count_tensor).sum().item())

        self._current_aux_window_valid_query_count = valid_query_count if has_target_item_ids else None
        self._queue_replay_window(batch_samples)
        return batch_samples, num_items_in_batch

    def _get_nested_model_attr(self, module, attr_name: str, default=None):
        visited = set()
        stack = [module]
        while stack:
            current = stack.pop()
            if current is None:
                continue

            current_id = id(current)
            if current_id in visited:
                continue
            visited.add(current_id)

            if hasattr(current, attr_name):
                return getattr(current, attr_name)

            for child_name in ("module", "base_model", "model"):
                child = getattr(current, child_name, None)
                if child is not None and child is not current:
                    stack.append(child)

        return default

    def _collect_graph_injection_gate_metrics(self, model) -> Dict[str, Optional[float]]:
        if not bool(self._get_nested_model_attr(model, "enable_graph_injection", False)):
            return {}

        injection_mode = str(
            self._get_nested_model_attr(model, "gnn_injection_mode", "anchor")
        ).strip().lower()
        if injection_mode != "anchor":
            return {}

        graph_injection_gate = self._get_nested_model_attr(model, "graph_injection_gate")
        if graph_injection_gate is None:
            return {}

        gate_param = None
        for parameter in graph_injection_gate.parameters():
            if parameter.numel() > 0 and parameter.requires_grad:
                gate_param = parameter
                break

        if gate_param is None:
            for parameter in graph_injection_gate.parameters():
                if parameter.numel() > 0:
                    gate_param = parameter
                    break

        if gate_param is None:
            return {}

        gate_logit = gate_param.detach().float().mean()
        gate_value = torch.sigmoid(gate_logit)
        return {
            "gnn_injection_gate_logit": self._reduce_scalar_for_logging(gate_logit, reduction="mean"),
            "gnn_injection_gate_value": self._reduce_scalar_for_logging(gate_value, reduction="mean"),
        }

    def _resolve_eval_user_rating_ge3_path(self) -> Optional[str]:
        explicit_path = os.environ.get("RANKING_POSITIVE_INTERACTIONS_PATH", "").strip()
        if explicit_path:
            return explicit_path

        export_root = os.environ.get("GRAPH_EXPORT_ROOT", "").strip()
        if export_root:
            if os.path.normpath(export_root).endswith(os.path.normpath("baseline_exports/ml1m/project_rating_ge3_v1")):
                raise ValueError(
                    "GRAPH_EXPORT_ROOT points to deprecated graph export "
                    f"{export_root!r}. Do not use this graph for current train/eval."
                )
            return os.path.join(export_root, "official_protocol", "all_interactions.tsv")

        return None

    def _get_eval_user_rating_ge3_items(self) -> Dict[int, set]:
        if self._eval_user_rating_ge3_items is not None:
            return self._eval_user_rating_ge3_items

        resolved_path = self._resolve_eval_user_rating_ge3_path()
        self._eval_user_rating_ge3_path = resolved_path
        positive_items: Dict[int, set] = {}
        min_rating = float(os.environ.get("RANKING_POSITIVE_MIN_RATING", "3"))

        if resolved_path is None or not os.path.exists(resolved_path):
            logger.warning_rank0(
                "Could not find eval positive-interaction file for rating>=3 NDCG. "
                f"Expected path: {resolved_path!r}. The aggregated-user NDCG metrics will be empty."
            )
            self._eval_user_rating_ge3_items = positive_items
            return positive_items

        try:
            with open(resolved_path, "r", encoding="utf-8") as f:
                header = f.readline().rstrip("\n").split("\t")
                column_to_index = {name.strip(): idx for idx, name in enumerate(header)}
                required_columns = ("user_id", "item_id", "rating")
                if any(column_name not in column_to_index for column_name in required_columns):
                    raise ValueError(f"missing required columns: {required_columns}")

                for line in f:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) < len(header):
                        continue

                    try:
                        user_id = int(fields[column_to_index["user_id"]].strip())
                        item_id = int(fields[column_to_index["item_id"]].strip())
                        rating = float(fields[column_to_index["rating"]].strip())
                    except (TypeError, ValueError, IndexError):
                        continue

                    if rating >= min_rating:
                        positive_items.setdefault(user_id, set()).add(item_id)

            logger.info_rank0(
                "Loaded eval user aggregated positives for rating>=3 NDCG "
                f"from {resolved_path} (users={len(positive_items)}, min_rating={min_rating:g})."
            )
        except Exception as exc:
            logger.warning_rank0(
                "Failed to load eval user aggregated positives for rating>=3 NDCG "
                f"from {resolved_path}: {exc}"
            )
            positive_items = {}

        self._eval_user_rating_ge3_items = positive_items
        return positive_items

    def _reduce_scalar_for_logging(self, value: Optional[torch.Tensor], reduction: str = "mean") -> Optional[float]:
        if value is None:
            return None

        if not torch.is_tensor(value):
            value = torch.tensor(float(value), device=self.accelerator.device, dtype=torch.float32)
        else:
            value = value.detach()
            if value.numel() != 1:
                value = value.mean()
            value = value.to(device=self.accelerator.device, dtype=torch.float32)

        reduced_value = self.accelerator.reduce(value, reduction=reduction)
        return float(reduced_value.item())

    def _collect_in_batch_metrics(self, outputs):
        stats = getattr(outputs, "recommendation_negative_stats", None)
        if stats is None:
            return {}
        keys = ("pool_size",) + tuple(f"{name}_{field}" for name in ("bpr", "infonce") for field in STAT_FIELDS)
        keys += tuple(key for key in EXTRA_POOL_FIELDS + EXTRA_COUNT_FIELDS if key in stats)
        local = torch.tensor([[stats[key] for key in keys]], device=self.accelerator.device, dtype=torch.float64)
        rows = self.accelerator.gather(local).reshape(-1, len(keys))
        result = {"in_batch_pool_size": float(rows[:, 0].mean().item())}
        for key in EXTRA_POOL_FIELDS + EXTRA_COUNT_FIELDS:
            if key in keys:
                values = rows[:, keys.index(key)]
                result[f"in_batch_{key}"] = float(
                    values.mean().item() if key in EXTRA_POOL_FIELDS else values.sum().item())
        for name in ("bpr", "infonce"):
            for field in STAT_FIELDS:
                values = rows[:, keys.index(f"{name}_{field}")]
                if field == "negative_min":
                    usable = rows[:, keys.index(f"{name}_query_count")] > 0
                    value = values[usable].min().item() if usable.any() else 0
                elif field == "negative_max":
                    value = values.max().item()
                else:
                    value = values.sum().item()
                result[f"in_batch_{name}_{field}"] = float(value)
            result[f"in_batch_{name}_negative_mean"] = (
                result[f"in_batch_{name}_negative_count"] / max(1, result[f"in_batch_{name}_query_count"]))
        return result

    def _collect_evidence_metrics(self, outputs):
        if getattr(self.finetuning_args, "contrastive_loss_mode", "original") != "evidence_aware":
            return {}
        data = getattr(outputs, "evidence_diagnostics", None) or {}
        local = torch.tensor([float(data.get(key, 0)) for key in EVIDENCE_METRICS],
                             device=self.accelerator.device, dtype=torch.float32)
        values = self.accelerator.reduce(local, reduction="sum").tolist()
        return dict(zip(EVIDENCE_METRICS, values))

    def _in_batch_interval_metrics(self):
        rows = getattr(self, "_in_batch_log_rows", [])
        if not rows:
            return {}
        result = {"in_batch_pool_size": sum(r["in_batch_pool_size"] for r in rows) / len(rows)}
        for field in EXTRA_POOL_FIELDS + EXTRA_COUNT_FIELDS:
            key = f"in_batch_{field}"
            values = [r[key] for r in rows if key in r]
            if values:
                result[key] = sum(values) / len(values) if field in EXTRA_POOL_FIELDS else sum(values)
        for name in ("bpr", "infonce"):
            prefix = f"in_batch_{name}_"
            usable = [r for r in rows if r[prefix + "query_count"] > 0]
            for field in STAT_FIELDS:
                key = prefix + field
                if field == "negative_min":
                    result[key] = min((r[key] for r in usable), default=0)
                elif field == "negative_max":
                    result[key] = max((r[key] for r in usable), default=0)
                else:
                    result[key] = sum(r[key] for r in rows)
            result[prefix + "negative_mean"] = result[prefix + "negative_count"] / max(1, result[prefix + "query_count"])
        return result

    def _collect_train_step_metrics(self, outputs: Any) -> Dict[str, Optional[float]]:
        if outputs is None:
            return {}

        return {
            "lm_loss": self._reduce_scalar_for_logging(getattr(outputs, "lm_loss", None), reduction="mean"),
            "lm_loss_weighted": self._reduce_scalar_for_logging(
                getattr(outputs, "lm_loss_weighted", None), reduction="mean"
            ),
            "recommendation_bpr_loss": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_bpr_loss", None), reduction="mean"
            ),
            "recommendation_bpr_loss_weighted": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_bpr_loss_weighted", None), reduction="mean"
            ),
            "recommendation_full_item_ce_loss": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_full_item_ce_loss", None), reduction="mean"
            ),
            "recommendation_full_item_ce_loss_weighted": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_full_item_ce_loss_weighted", None), reduction="mean"
            ),
            "recommendation_infonce_loss": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_infonce_loss", None), reduction="mean"
            ),
            "recommendation_infonce_loss_weighted": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_infonce_loss_weighted", None), reduction="mean"
            ),
            "segt_valid_sample_count": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_valid_sample_count", None), reduction="sum"
            ),
            "segt_infonce_loss": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_infonce_loss", None), reduction="mean"
            ),
            "segt_cos_loss": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_cos_loss", None), reduction="mean"
            ),
            "segt_recognition_loss": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_recognition_loss", None), reduction="mean"
            ),
            "segt_recognition_loss_weighted": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_recognition_loss_weighted", None), reduction="mean"
            ),
            "segt_category_loss": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_category_loss", None), reduction="mean"
            ),
            "segt_category_loss_weighted": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_category_loss_weighted", None), reduction="mean"
            ),
            "segt_total_loss": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_total_loss", None), reduction="mean"
            ),
            "segt_category_valid_answer_count": self._reduce_scalar_for_logging(
                getattr(outputs, "segt_category_valid_answer_count", None), reduction="sum"
            ),
            "recommendation_valid_sample_count": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_valid_sample_count", None), reduction="sum"
            ),
            "recommendation_query_kept_count": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_query_kept_count", None), reduction="sum"
            ),
            "recommendation_dummy_zero_flag": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_dummy_zero_flag", None), reduction="sum"
            ),
            "recommendation_bpr_query_count": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_bpr_query_count", None), reduction="sum"
            ),
            "recommendation_full_item_ce_query_count": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_full_item_ce_query_count", None), reduction="sum"
            ),
            "recommendation_infonce_query_count": self._reduce_scalar_for_logging(
                getattr(outputs, "recommendation_infonce_query_count", None), reduction="sum"
            ),
            "generated_replay_cache_hit_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_cache_hit_count", None), reduction="sum"
            ),
            "generated_replay_cache_miss_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_cache_miss_count", None), reduction="sum"
            ),
            "generated_replay_failure_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_failure_count", None), reduction="sum"
            ),
            "generated_replay_hidden_cache_hit_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_hidden_cache_hit_count", None), reduction="sum"
            ),
            "generated_replay_hidden_cache_miss_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_hidden_cache_miss_count", None), reduction="sum"
            ),
            "generated_replay_hidden_cache_disabled_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_hidden_cache_disabled_count", None), reduction="sum"
            ),
            "generated_replay_hidden_cache_failure_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_hidden_cache_failure_count", None), reduction="sum"
            ),
            "generated_replay_generation_seconds": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_generation_seconds", None), reduction="mean"
            ),
            "generated_replay_generation_call_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_generation_call_count", None), reduction="sum"
            ),
            "generated_replay_generation_batch_size": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_generation_batch_size", None), reduction="mean"
            ),
            "generated_replay_generated_token_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_generated_token_count", None), reduction="sum"
            ),
            "generated_replay_lm_forward_rate": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_lm_forward_rate", None), reduction="mean"
            ),
            "generated_replay_lm_loss_scale": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_lm_loss_scale", None), reduction="mean"
            ),
            "generated_replay_early_stop_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_early_stop_count", None), reduction="sum"
            ),
            "generated_replay_query_retry_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_query_retry_count", None), reduction="sum"
            ),
            "generated_replay_query_guard_failure_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_query_guard_failure_count", None), reduction="sum"
            ),
            "generated_replay_label_fallback_count": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_label_fallback_count", None), reduction="sum"
            ),
            "generated_replay_replay_forward_seconds": self._reduce_scalar_for_logging(
                getattr(outputs, "generated_replay_replay_forward_seconds", None), reduction="mean"
            ),
            **self._collect_in_batch_metrics(outputs),
            **self._collect_evidence_metrics(outputs),
            **{key: self._reduce_scalar_for_logging(getattr(outputs, key, None), reduction="sum")
               for key in DECODE_GRAPH_METRICS},
        }

    def _accumulate_train_loss_components(self, step_metrics: Dict[str, Optional[float]]) -> None:
        if not step_metrics:
            return

        if "in_batch_pool_size" in step_metrics:
            if not hasattr(self, "_in_batch_log_rows"):
                self._in_batch_log_rows = []
            self._in_batch_log_rows.append({key: step_metrics[key] for key in IN_BATCH_METRICS if key in step_metrics})

        lm_loss = step_metrics.get("lm_loss")
        lm_loss_weighted = step_metrics.get("lm_loss_weighted")
        recommendation_bpr_loss = step_metrics.get("recommendation_bpr_loss")
        recommendation_full_item_ce_loss = step_metrics.get("recommendation_full_item_ce_loss")
        recommendation_infonce_loss = step_metrics.get("recommendation_infonce_loss")
        segt_recognition_loss = step_metrics.get("segt_recognition_loss")
        if all(
            value is None
            for value in (
                lm_loss,
                recommendation_bpr_loss,
                recommendation_full_item_ce_loss,
                recommendation_infonce_loss,
                segt_recognition_loss,
            )
        ):
            return

        for key in (
            "segt_valid_sample_count",
            "recommendation_valid_sample_count",
            "recommendation_query_kept_count",
            "recommendation_dummy_zero_flag",
            "recommendation_bpr_query_count",
            "recommendation_full_item_ce_query_count",
            "recommendation_infonce_query_count",
            "gnn_injection_gate_logit",
            "gnn_injection_gate_value",
            "generated_replay_cache_hit_count",
            "generated_replay_cache_miss_count",
            "generated_replay_failure_count",
            "generated_replay_hidden_cache_hit_count",
            "generated_replay_hidden_cache_miss_count",
            "generated_replay_hidden_cache_disabled_count",
            "generated_replay_hidden_cache_failure_count",
            "generated_replay_generation_seconds",
            "generated_replay_generation_call_count",
            "generated_replay_generation_batch_size",
            "generated_replay_generated_token_count",
            "generated_replay_lm_forward_rate",
            "generated_replay_lm_loss_scale",
            "generated_replay_early_stop_count",
            "generated_replay_query_retry_count",
            "generated_replay_query_guard_failure_count",
            "generated_replay_label_fallback_count",
            "generated_replay_replay_forward_seconds",
            *DECODE_GRAPH_METRICS,
            *IN_BATCH_METRICS,
        ):
            metric_value = step_metrics.get(key)
            if metric_value is not None:
                self._train_loss_component_sums[key] += metric_value

        if lm_loss is not None:
            self._train_loss_component_sums["lm_loss"] += lm_loss
        if lm_loss_weighted is not None:
            self._train_loss_component_sums["lm_loss_weighted"] += lm_loss_weighted

        for loss_name in ("bpr", "full_item_ce", "infonce", "util"):
            raw_key = f"recommendation_{loss_name}_loss"
            weighted_key = f"{raw_key}_weighted"
            if step_metrics.get(raw_key) is not None:
                self._train_loss_component_sums[raw_key] += step_metrics[raw_key]
            if step_metrics.get(weighted_key) is not None:
                self._train_loss_component_sums[weighted_key] += step_metrics[weighted_key]

        for key in (
            "segt_infonce_loss",
            "segt_cos_loss",
            "segt_recognition_loss",
            "segt_recognition_loss_weighted",
            "segt_category_loss",
            "segt_category_loss_weighted",
            "segt_total_loss",
            "segt_category_valid_answer_count",
        ):
            if step_metrics.get(key) is not None:
                self._train_loss_component_sums[key] += step_metrics[key]

        self._train_loss_component_steps += 1

    @override
    def training_step(self, model: torch.nn.Module, inputs: Dict[str, Any], num_items_in_batch=None):
        from .evidence_epoch_cache import ensure_epoch_cache
        ensure_epoch_cache(self, model)
        self._prepare_replay_window(model)
        if getattr(self.finetuning_args, "generated_replay_paired_ce", False):
            loss = self._paired_training_step(model, inputs, num_items_in_batch)
        elif self._should_use_generated_replay_dual_forward():
            self._generated_replay_dual_lm_metrics = {}
            run_lm_forward = self._should_run_generated_replay_lm_forward()
            lm_loss_interval = int(getattr(self.finetuning_args, "generated_replay_lm_loss_interval", 1))
            self._generated_replay_dual_lm_forward_active = run_lm_forward
            self._generated_replay_dual_lm_loss_scale = float(lm_loss_interval if run_lm_forward else 0.0)
            try:
                if run_lm_forward:
                    self._generated_replay_dual_forward_phase = "lm"
                    # The LM-only pass intentionally leaves recommendation heads unused. Keep it inside
                    # DDP no_sync so their buckets are completed by the following replay pass instead of
                    # being treated as an incomplete standalone DDP iteration.
                    if isinstance(model, (torch.nn.parallel.DistributedDataParallel, FullyShardedDataParallel)):
                        lm_sync_context = model.no_sync()
                    else:
                        lm_sync_context = contextlib.nullcontext()
                    with lm_sync_context:
                        lm_loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)

                self._generated_replay_dual_forward_phase = "recommendation"
                recommendation_loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
                loss = lm_loss + recommendation_loss if run_lm_forward else recommendation_loss
            finally:
                self._generated_replay_dual_forward_phase = None
                self._generated_replay_dual_lm_metrics = {}
                self._generated_replay_dual_lm_forward_active = False
                self._generated_replay_dual_lm_loss_scale = 1.0
        else:
            loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)

        adapting = clear_adapting_lora_gradients(
            model, self.state.global_step, getattr(self.state, "max_steps", 0),
            getattr(self.finetuning_args, "interleave_lora_freeze_ratio", 0.0)
        )
        if self._should_collect_gradient_metrics():
            gradient_metrics = self._collect_gradient_metrics(model)
            if getattr(self.finetuning_args, "interleave_lora_freeze_ratio", 0.0):
                gradient_metrics["interleave_projection_adapting"] = float(adapting)
            self._accumulate_gradient_metrics(gradient_metrics)
            self._write_gradient_log(gradient_metrics)
        return loss

    @staticmethod
    def _format_optional_loss_for_console(value: Optional[float]) -> str:
        if value is None:
            return "N/A"

        return f"{float(value):.6f}"

    def _maybe_sample_eval_dataset(
        self, eval_dataset: Optional["Dataset"], metric_key_prefix: str
    ) -> Tuple[Optional["Dataset"], Optional[Dict[str, float]]]:
        if eval_dataset is None or self.data_args is None:
            return eval_dataset, None

        eval_sample_size = getattr(self.data_args, "eval_sample_size", None)
        if eval_sample_size is None:
            return eval_dataset, None

        eval_sample_size = int(eval_sample_size)
        if eval_sample_size <= 0:
            return eval_dataset, None

        if isinstance(eval_dataset, IterableDataset):
            logger.warning_rank0(
                "Requested eval sampling with `eval_sample_size=%s`, but the eval dataset is iterable/streaming. "
                "Falling back to the full eval dataset.",
                eval_sample_size,
            )
            return eval_dataset, {f"{metric_key_prefix}_sampled_eval_size": 0.0}

        try:
            dataset_len = len(eval_dataset)
        except TypeError:
            logger.warning_rank0(
                "Requested eval sampling with `eval_sample_size=%s`, but the eval dataset length is unavailable. "
                "Falling back to the full eval dataset.",
                eval_sample_size,
            )
            return eval_dataset, {f"{metric_key_prefix}_sampled_eval_size": 0.0}

        if dataset_len <= eval_sample_size:
            return eval_dataset, {
                f"{metric_key_prefix}_sampled_eval_size": float(dataset_len),
                f"{metric_key_prefix}_sampled_eval_full_dataset": 1.0,
            }

        if hasattr(eval_dataset, "select"):
            sampled_eval_dataset = eval_dataset.select(range(eval_sample_size))
        else:
            sampled_eval_dataset = Subset(eval_dataset, range(eval_sample_size))

        logger.info_rank0(
            "Selected the first %s eval examples from %s for fixed step-wise evaluation.",
            eval_sample_size,
            dataset_len,
        )
        return sampled_eval_dataset, {
            f"{metric_key_prefix}_sampled_eval_size": float(eval_sample_size),
            f"{metric_key_prefix}_sampled_eval_full_dataset": 0.0,
            f"{metric_key_prefix}_sampled_eval_fixed_prefix": 1.0,
            f"{metric_key_prefix}_sampled_eval_source_size": float(dataset_len),
        }

    def _emit_explicit_train_loss_log(self, merged_logs: Dict[str, float]) -> None:
        total_loss = merged_logs.get("loss", merged_logs.get("train_loss"))
        logger.info_rank0(
            "Train loss breakdown "
            f"(step={self.state.global_step}): "
            f"total={self._format_optional_loss_for_console(total_loss)}, "
            f"lm={self._format_optional_loss_for_console(merged_logs.get('lm_loss'))}, "
            f"lm_weighted={self._format_optional_loss_for_console(merged_logs.get('lm_loss_weighted'))}, "
            f"bpr={self._format_optional_loss_for_console(merged_logs.get('recommendation_bpr_loss'))}, "
            f"full_item_ce={self._format_optional_loss_for_console(merged_logs.get('recommendation_full_item_ce_loss'))}, "
            f"infonce={self._format_optional_loss_for_console(merged_logs.get('recommendation_infonce_loss'))}, "
            f"segt_infonce={self._format_optional_loss_for_console(merged_logs.get('segt_infonce_loss'))}, "
            f"segt_cos={self._format_optional_loss_for_console(merged_logs.get('segt_cos_loss'))}, "
            f"segt_recognition={self._format_optional_loss_for_console(merged_logs.get('segt_recognition_loss'))}, "
            f"segt_category={self._format_optional_loss_for_console(merged_logs.get('segt_category_loss'))}, "
            f"segt_total={self._format_optional_loss_for_console(merged_logs.get('segt_total_loss'))}, "
            f"gnn_gate={self._format_optional_loss_for_console(merged_logs.get('gnn_injection_gate_value'))}, "
            f"gnn_gate_logit={self._format_optional_loss_for_console(merged_logs.get('gnn_injection_gate_logit'))}"
        )

        if "in_batch_pool_size" in merged_logs:
            logger.info_rank0(
                "In-batch negatives: pool=%.1f, BPR mean=%.3f, InfoNCE mean=%.3f, "
                "zero-negative queries BPR=%.1f InfoNCE=%.1f, filter=%s",
                merged_logs["in_batch_pool_size"], merged_logs.get("in_batch_bpr_negative_mean", 0),
                merged_logs.get("in_batch_infonce_negative_mean", 0),
                merged_logs.get("in_batch_bpr_zero_query_count", 0),
                merged_logs.get("in_batch_infonce_zero_query_count", 0),
                self.finetuning_args.in_batch_negative_filter)
            if "in_batch_requested_negatives" in merged_logs:
                logger.info_rank0(
                    "history_global: K=%.1f, distinct history+target items=%.1f, global users=%.1f, "
                    "shortfall queries BPR=%.1f InfoNCE=%.1f",
                    merged_logs["in_batch_requested_negatives"], merged_logs["in_batch_item_pool_size"],
                    merged_logs["in_batch_user_pool_size"], merged_logs["in_batch_bpr_shortfall_query_count"],
                    merged_logs["in_batch_infonce_shortfall_query_count"])

        if getattr(self.finetuning_args, "contrastive_loss_mode", "original") == "evidence_aware":
            count = merged_logs.get("evidence_pair_count", 0)
            logger.info_rank0("Evidence CL: paired=%.1f, unpaired=%.1f, mean score gap=%.6f, win rate=%.3f",
                count, merged_logs.get("evidence_unpaired_count", 0),
                merged_logs.get("evidence_score_gap_sum", 0) / max(count, 1e-12),
                merged_logs.get("evidence_positive_wins", 0) / max(count, 1e-12))

    def _sync_eval_ranking_metrics(self, metrics: Dict[str, float], metric_key_prefix: str) -> Dict[str, float]:
        if dist.is_available() and dist.is_initialized():
            ranking_metrics = {
                key: value
                for key, value in metrics.items()
                if key.startswith(f"{metric_key_prefix}_ranking_")
                or key.startswith(f"{metric_key_prefix}_query_hidden_cache_")
            }
            object_list: List[Optional[Dict[str, float]]] = [
                ranking_metrics if self.is_world_process_zero() else None
            ]
            dist.broadcast_object_list(object_list, src=0)
            if isinstance(object_list[0], dict):
                metrics.update(object_list[0])

        metric_to_check = self.args.metric_for_best_model
        if metric_to_check is not None:
            if not metric_to_check.startswith("eval_"):
                metric_to_check = f"eval_{metric_to_check}"
            if metric_to_check.startswith(f"{metric_key_prefix}_ranking_") and metric_to_check not in metrics:
                metrics[metric_to_check] = 0.0
                metrics.setdefault(f"{metric_key_prefix}_ranking_postprocess_failed", 1.0)
                logger.warning_rank0(
                    "Ranking metric %s is missing after evaluation; using 0.0 so best-checkpoint selection can continue.",
                    metric_to_check,
                )

        return metrics

    @override
    def evaluate(
        self,
        eval_dataset: Optional["Dataset"] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
        **gen_kwargs,
    ) -> Dict[str, float]:
        if len(gen_kwargs) == 0 and hasattr(self, "_default_generation_kwargs"):
            gen_kwargs = dict(getattr(self, "_default_generation_kwargs"))

        base_eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        sampled_eval_dataset, sampling_metrics = self._maybe_sample_eval_dataset(base_eval_dataset, metric_key_prefix)
        extra_eval_log_metrics: Dict[str, float] = {}
        metrics = super().evaluate(
            eval_dataset=sampled_eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
            **gen_kwargs,
        )
        if self._should_run_item_ranking_eval():
            # Step-based eval needs a generation pass that keeps prediction tokens so ranking/NDCG
            # can be reconstructed, while the parent evaluate path focuses on eval-loop metrics.
            _, ranking_postprocess_metrics = self._run_prediction_with_item_ranking_postprocess(
                sampled_eval_dataset,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
                cache_ranking_rows=False,
                skip_loss=True,
                **gen_kwargs,
            )
            metrics.update(ranking_postprocess_metrics)
            extra_eval_log_metrics.update(ranking_postprocess_metrics)

        if sampling_metrics:
            metrics.update(sampling_metrics)
            extra_eval_log_metrics.update(sampling_metrics)

        metrics = self._sync_eval_ranking_metrics(metrics, metric_key_prefix)

        if extra_eval_log_metrics:
            self.log(extra_eval_log_metrics)
        return metrics

    def _write_train_step_loss_log(
        self, step_metrics: Dict[str, Optional[float]], step_debug: Dict[str, Dict[str, Any]]
    ) -> None:
        if not self.args.should_save:
            return

        output_dir = getattr(self.args, "output_dir", None)
        if not output_dir:
            return

        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, TRAIN_STEP_LOSS_LOG)
        if not self._train_step_loss_log_initialized:
            if getattr(self.args, "overwrite_output_dir", False) and os.path.exists(log_path):
                os.remove(log_path)
            self._train_step_loss_log_initialized = True

        lm_loss = step_metrics.get("lm_loss")
        lm_loss_weighted = step_metrics.get("lm_loss_weighted")
        weighted_loss_components: List[float] = []
        if lm_loss_weighted is not None or lm_loss is not None:
            weighted_loss_components.append(float(lm_loss_weighted if lm_loss_weighted is not None else lm_loss))
        for loss_name in ("bpr", "full_item_ce", "infonce", "util"):
            weighted_loss = step_metrics.get(f"recommendation_{loss_name}_loss_weighted")
            if weighted_loss is not None:
                weighted_loss_components.append(float(weighted_loss))
        segt_weighted_loss = step_metrics.get("segt_total_loss")
        if segt_weighted_loss is None:
            segt_weighted_loss = step_metrics.get("segt_recognition_loss_weighted")
            segt_category_weighted_loss = step_metrics.get("segt_category_loss_weighted")
            if segt_category_weighted_loss is not None:
                segt_weighted_loss = float(segt_weighted_loss or 0.0) + float(segt_category_weighted_loss)
        if segt_weighted_loss is not None:
            weighted_loss_components.append(float(segt_weighted_loss))
        total_loss = sum(weighted_loss_components) if weighted_loss_components else None

        log_record: Dict[str, Any] = {
            "train_step": self._train_step_report_index,
            "optimizer_step": int(self.state.global_step),
            "epoch": float(self.state.epoch) if self.state.epoch is not None else None,
            "lm_loss": lm_loss,
            "lm_loss_weighted": lm_loss_weighted,
            "recommendation_bpr_loss": step_metrics.get("recommendation_bpr_loss"),
            "recommendation_bpr_loss_weighted": step_metrics.get("recommendation_bpr_loss_weighted"),
            "recommendation_full_item_ce_loss": step_metrics.get("recommendation_full_item_ce_loss"),
            "recommendation_full_item_ce_loss_weighted": step_metrics.get(
                "recommendation_full_item_ce_loss_weighted"
            ),
            "recommendation_infonce_loss": step_metrics.get("recommendation_infonce_loss"),
            "recommendation_infonce_loss_weighted": step_metrics.get("recommendation_infonce_loss_weighted"),
            "segt_valid_sample_count": step_metrics.get("segt_valid_sample_count"),
            "segt_infonce_loss": step_metrics.get("segt_infonce_loss"),
            "segt_cos_loss": step_metrics.get("segt_cos_loss"),
            "segt_recognition_loss": step_metrics.get("segt_recognition_loss"),
            "segt_recognition_loss_weighted": step_metrics.get("segt_recognition_loss_weighted"),
            "segt_category_loss": step_metrics.get("segt_category_loss"),
            "segt_category_loss_weighted": step_metrics.get("segt_category_loss_weighted"),
            "segt_total_loss": step_metrics.get("segt_total_loss"),
            "segt_category_valid_answer_count": step_metrics.get("segt_category_valid_answer_count"),
            "recommendation_valid_sample_count": step_metrics.get("recommendation_valid_sample_count"),
            "recommendation_query_kept_count": step_metrics.get("recommendation_query_kept_count"),
            "recommendation_dummy_zero_flag": step_metrics.get("recommendation_dummy_zero_flag"),
            "recommendation_bpr_query_count": step_metrics.get("recommendation_bpr_query_count"),
            "recommendation_full_item_ce_query_count": step_metrics.get(
                "recommendation_full_item_ce_query_count"
            ),
            "recommendation_infonce_query_count": step_metrics.get("recommendation_infonce_query_count"),
            "gnn_injection_gate_logit": step_metrics.get("gnn_injection_gate_logit"),
            "gnn_injection_gate_value": step_metrics.get("gnn_injection_gate_value"),
            "generated_replay_cache_hit_count": step_metrics.get("generated_replay_cache_hit_count"),
            "generated_replay_cache_miss_count": step_metrics.get("generated_replay_cache_miss_count"),
            "generated_replay_failure_count": step_metrics.get("generated_replay_failure_count"),
            "generated_replay_generation_seconds": step_metrics.get("generated_replay_generation_seconds"),
            "generated_replay_generation_call_count": step_metrics.get("generated_replay_generation_call_count"),
            "generated_replay_generation_batch_size": step_metrics.get("generated_replay_generation_batch_size"),
            "generated_replay_generated_token_count": step_metrics.get("generated_replay_generated_token_count"),
            "generated_replay_replay_forward_seconds": step_metrics.get("generated_replay_replay_forward_seconds"),
            "generated_replay_lm_forward_rate": step_metrics.get("generated_replay_lm_forward_rate"),
            "generated_replay_lm_loss_scale": step_metrics.get("generated_replay_lm_loss_scale"),
            "generated_replay_early_stop_count": step_metrics.get("generated_replay_early_stop_count"),
            "generated_replay_query_retry_count": step_metrics.get("generated_replay_query_retry_count"),
            "generated_replay_query_guard_failure_count": step_metrics.get(
                "generated_replay_query_guard_failure_count"
            ),
            "generated_replay_label_fallback_count": step_metrics.get(
                "generated_replay_label_fallback_count"
            ),
            "total_loss_estimate": total_loss,
            "sample_debug": step_debug,
            **{key: step_metrics.get(key) for key in DECODE_GRAPH_METRICS},
            **{key: step_metrics[key] for key in IN_BATCH_METRICS if key in step_metrics},
            **{key: step_metrics.get(key) for key in EVIDENCE_METRICS},
            "contrastive_loss_mode": getattr(self.finetuning_args, "contrastive_loss_mode", "original"),
            "recommendation_negative_sampling": self.finetuning_args.recommendation_negative_sampling,
            "in_batch_negative_filter": self.finetuning_args.in_batch_negative_filter,
            "in_batch_sampling_strategy": self.finetuning_args.in_batch_sampling_strategy,
        }

        with open(log_path, "a", encoding="utf-8") as f:
            log_record.update({k:v for k,v in step_metrics.items() if k.startswith(('recommendation_util_','evidence_util_'))})
            f.write(json.dumps(log_record, ensure_ascii=False) + "\n")

    def _get_recommendation_train_query_source(self) -> str:
        return str(getattr(self.finetuning_args, "recommendation_train_query_source", "teacher_forced_label")).lower()

    def _should_use_generated_replay_dual_forward(self) -> bool:
        return (
            bool(getattr(self.finetuning_args, "enable_recommendation_train", False))
            and self._get_recommendation_train_query_source() == "generated_replay"
            and bool(getattr(self.finetuning_args, "enable_lm_loss", False))
        )

    def _should_run_generated_replay_lm_forward(self) -> bool:
        interval = int(getattr(self.finetuning_args, "generated_replay_lm_loss_interval", 1))
        return int(self.state.global_step) % interval == 0

    def _should_use_generated_replay_train_query(self, model: "torch.nn.Module") -> bool:
        return (
            bool(getattr(self.finetuning_args, "enable_recommendation_train", False))
            and self._get_recommendation_train_query_source() == "generated_replay"
            and bool(getattr(model, "training", False))
        )

    @staticmethod
    def _connect_trainable_parameters_to_loss(loss: torch.Tensor, model: "torch.nn.Module") -> torch.Tensor:
        """Trigger DDP hooks for conditional trainable modules without changing the loss."""
        parameter_anchor = loss.new_zeros(())
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.numel() > 0:
                parameter_anchor = parameter_anchor + parameter.reshape(-1)[0].to(dtype=loss.dtype) * 0.0

        return loss + parameter_anchor

    def _get_generated_replay_generation_kwargs(self) -> Dict[str, Any]:
        gen_kwargs = dict(getattr(self, "_default_generation_kwargs", {}) or {})
        gen_kwargs.pop("return_dict_in_generate", None)
        gen_kwargs.pop("output_scores", None)
        gen_kwargs.pop("output_hidden_states", None)
        gen_kwargs.setdefault("do_sample", False)
        gen_kwargs.setdefault("num_beams", 1)
        gen_kwargs.setdefault("use_cache", True)
        if not bool(gen_kwargs.get("do_sample", False)):
            # Override sampling values inherited from the base generation_config.
            # Removing them from kwargs is insufficient because generate() then
            # falls back to the checkpoint values and emits misleading warnings.
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None
        if "max_new_tokens" not in gen_kwargs:
            gen_kwargs["max_new_tokens"] = int(getattr(self.args, "generation_max_new_tokens", None) or 1024)
        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        eos_token_id = getattr(self.processing_class, "eos_token_id", None)
        if pad_token_id is not None:
            gen_kwargs.setdefault("pad_token_id", int(pad_token_id))
        if eos_token_id is not None:
            gen_kwargs.setdefault("eos_token_id", int(eos_token_id))
        return gen_kwargs

    def _extract_training_prompt_token_ids(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor], labels: Optional[torch.Tensor]) -> List[List[int]]:
        prompt_token_ids: List[List[int]] = []
        batch_size = int(input_ids.shape[0])
        for row_idx in range(batch_size):
            if attention_mask is not None:
                active_positions = attention_mask[row_idx].detach().ne(0).nonzero(as_tuple=False).reshape(-1)
                if active_positions.numel() == 0:
                    prompt_token_ids.append([])
                    continue
                active_start = int(active_positions[0].item())
                active_end = int(active_positions[-1].item()) + 1
            else:
                active_start = 0
                active_end = int(input_ids.shape[1])

            prompt_end = active_end
            if labels is not None:
                label_positions = labels[row_idx, active_start:active_end].detach().ne(IGNORE_INDEX).nonzero(as_tuple=False).reshape(-1)
                if label_positions.numel() > 0:
                    prompt_end = active_start + int(label_positions[0].item())

            prompt_ids = input_ids[row_idx, active_start:prompt_end].detach().cpu().tolist()
            prompt_token_ids.append([int(token_id) for token_id in prompt_ids])
        return prompt_token_ids

    def _extract_training_response_token_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        prompt_token_rows: List[List[int]],
    ) -> List[List[int]]:
        if int(input_ids.shape[0]) != len(prompt_token_rows):
            raise ValueError("Training inputs and extracted prompts must have the same batch size.")

        response_token_rows: List[List[int]] = []
        for row_idx, prompt_token_ids in enumerate(prompt_token_rows):
            if attention_mask is not None:
                active_positions = attention_mask[row_idx].detach().ne(0).nonzero(as_tuple=False).reshape(-1)
                if active_positions.numel() == 0:
                    response_token_rows.append([])
                    continue
                active_start = int(active_positions[0].item())
                active_end = int(active_positions[-1].item()) + 1
            else:
                active_start = 0
                active_end = int(input_ids.shape[1])

            active_token_ids = [
                int(token_id)
                for token_id in input_ids[row_idx, active_start:active_end].detach().cpu().tolist()
            ]
            prompt_length = len(prompt_token_ids)
            if prompt_length > len(active_token_ids):
                raise RuntimeError(
                    "Extracted generated-replay prompt is longer than its active training sequence: "
                    f"row={row_idx}, prompt_tokens={prompt_length}, active_tokens={len(active_token_ids)}."
                )
            response_token_rows.append(active_token_ids[prompt_length:])
        return response_token_rows

    @staticmethod
    def _generated_replay_token_ids_sha1(token_ids: Sequence[int]) -> str:
        payload = ",".join(str(int(token_id)) for token_id in token_ids).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()

    def _apply_generated_replay_label_fallbacks(
        self,
        host_model: "torch.nn.Module",
        response_rows: List[List[int]],
        final_failures: List[Tuple[int, str, int]],
        fallback_response_token_rows: Optional[List[List[int]]],
        enforce_query_anchor: bool,
    ) -> List[Dict[str, Any]]:
        require_query_anchor = bool(
            enforce_query_anchor
            and getattr(self.finetuning_args, "generated_replay_require_query_anchor", True)
        )
        if getattr(self.finetuning_args, "prompt_candidate_pool_size", 0):
            return []
        if not final_failures or not require_query_anchor:
            return []
        if fallback_response_token_rows is None:
            raise RuntimeError(
                "Generated-replay query guard exhausted and no label-token fallback rows were provided: "
                + "; ".join(
                    f"row={row_idx}, reason={reason}, generated_tokens={token_count}"
                    for row_idx, reason, token_count in final_failures
                )
            )
        if len(fallback_response_token_rows) != len(response_rows):
            raise ValueError("Generated replay responses and label-token fallback rows must have the same batch size.")

        fallback_records: List[Dict[str, Any]] = []
        for row_idx, failure_reason, generated_token_count in final_failures:
            label_response_token_ids = [int(token_id) for token_id in fallback_response_token_rows[row_idx]]
            _, query_position, label_failure_reason = self._prepare_response_for_full_replay(
                host_model, label_response_token_ids
            )
            if query_position is None or label_failure_reason is not None:
                generated_response_token_ids = list(response_rows[row_idx])
                fallback_records.append(
                    {
                        "row_idx": int(row_idx),
                        "failure_reason": str(failure_reason),
                        "generated_token_count": int(generated_token_count),
                        "generated_token_sha1": self._generated_replay_token_ids_sha1(
                            generated_response_token_ids
                        ),
                        "generated_tail_token_ids": generated_response_token_ids[-128:],
                        "label_token_count": len(label_response_token_ids),
                        "label_token_sha1": self._generated_replay_token_ids_sha1(label_response_token_ids),
                        "fallback_source": "teacher_forced_label",
                        "fallback_applied": False,
                        "fallback_failure_reason": str(
                            label_failure_reason or "label_query_anchor_not_found"
                        ),
                    }
                )
                continue

            generated_response_token_ids = list(response_rows[row_idx])
            response_rows[row_idx] = label_response_token_ids
            fallback_records.append(
                {
                    "row_idx": int(row_idx),
                    "failure_reason": str(failure_reason),
                    "generated_token_count": int(generated_token_count),
                    "generated_token_sha1": self._generated_replay_token_ids_sha1(
                        generated_response_token_ids
                    ),
                    "generated_tail_token_ids": generated_response_token_ids[-128:],
                    "label_token_count": len(label_response_token_ids),
                    "label_token_sha1": self._generated_replay_token_ids_sha1(label_response_token_ids),
                    "fallback_source": "teacher_forced_label",
                    "fallback_applied": True,
                }
            )
        return fallback_records

    def _write_generated_replay_fallback_record(self, record: Dict[str, Any]) -> None:
        configured_path = os.environ.get("GENERATED_REPLAY_FALLBACK_LOG_FILE")
        log_path = configured_path or os.path.join(self.args.output_dir, GENERATED_REPLAY_FALLBACK_LOG)
        root, extension = os.path.splitext(log_path)
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else int(os.environ.get("RANK", "0"))
        rank_log_path = f"{root}.rank{rank}{extension or '.jsonl'}"
        os.makedirs(os.path.dirname(os.path.abspath(rank_log_path)), exist_ok=True)
        with open(rank_log_path, "a", encoding="utf-8") as fallback_log:
            fallback_log.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _generated_replay_cache_key(
        self,
        prompt_token_ids: List[int],
        user_id: int,
        target_item_id: int,
        gen_kwargs: Dict[str, Any],
    ) -> Tuple[Any, ...]:
        prompt_digest = hashlib.sha1(",".join(str(int(token_id)) for token_id in prompt_token_ids).encode("utf-8")).hexdigest()
        key_gen_kwargs = tuple(
            sorted(
                (str(key), str(value))
                for key, value in gen_kwargs.items()
                if key in {"max_new_tokens", "do_sample", "num_beams", "temperature", "top_p", "eos_token_id", "pad_token_id"}
            )
        )
        return (
            prompt_digest,
            int(user_id),
            int(target_item_id),
            str(getattr(self.finetuning_args, "recommendation_query_anchor", "eos")).lower(),
            bool(getattr(self.finetuning_args, "generated_replay_early_stop_on_query", False)),
            int(getattr(self.finetuning_args, "generated_replay_query_retry_max_new_tokens", 1536)),
            key_gen_kwargs,
        )

    @staticmethod
    def _cache_value_to_text(value: Any) -> str:
        if torch.is_tensor(value):
            value = value.detach().cpu().reshape(-1).tolist()
        if isinstance(value, (list, tuple)):
            return ",".join(str(item) for item in value)
        return str(value)

    def _get_active_generation_cache_kwargs(self) -> Tuple[Tuple[str, str], ...]:
        gen_kwargs = dict(getattr(self, "_active_prediction_gen_kwargs", {}) or {})
        generation_config = getattr(self.model, "generation_config", None)
        key_names = ("max_new_tokens", "do_sample", "num_beams", "temperature", "top_p", "eos_token_id", "pad_token_id")
        cache_items = []
        for key in key_names:
            value = gen_kwargs.get(key, None)
            if value is None and generation_config is not None:
                value = getattr(generation_config, key, None)
            cache_items.append((key, self._cache_value_to_text(value)))
        return tuple(cache_items)

    def _eval_query_hidden_cache_key(
        self,
        prompt_token_ids: List[int],
        response_token_ids: List[int],
        user_id: int,
        query_source: str,
    ) -> Tuple[Any, ...]:
        prompt_digest = hashlib.sha1(",".join(str(int(token_id)) for token_id in prompt_token_ids).encode("utf-8")).hexdigest()
        response_digest = hashlib.sha1(",".join(str(int(token_id)) for token_id in response_token_ids).encode("utf-8")).hexdigest()
        return (
            prompt_digest,
            response_digest,
            int(user_id),
            str(query_source).lower(),
            str(getattr(self.finetuning_args, "recommendation_query_anchor", "eos")).lower(),
            self._get_active_generation_cache_kwargs(),
        )

    @staticmethod
    def _to_bool_flag(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() not in {"", "0", "false", "none", "null", "no"}
        return bool(value)

    def _get_active_generation_value(self, key: str, default: Any = None) -> Any:
        gen_kwargs = dict(getattr(self, "_active_prediction_gen_kwargs", {}) or {})
        value = gen_kwargs.get(key, None)
        if value is None:
            generation_config = getattr(self.model, "generation_config", None)
            if generation_config is not None:
                value = getattr(generation_config, key, None)
        return default if value is None else value

    @staticmethod
    def _to_int_flag(value: Any, default: int) -> int:
        if value is None:
            return int(default)
        try:
            return int(value)
        except (TypeError, ValueError):
            return int(default)

    def _should_use_eval_query_hidden_cache(self, host_model: "torch.nn.Module", query_source: str) -> bool:
        requested = bool(getattr(self.finetuning_args, "generated_replay_query_hidden_cache", False))
        if not requested:
            return False

        disabled_reason = None
        if str(query_source).lower() != "generated":
            disabled_reason = "recommendation_eval_query_source_is_not_generated"
        elif bool(getattr(self.finetuning_args, "enable_lm_loss", True)):
            disabled_reason = "lm_loss_enabled"
        elif bool(getattr(self.finetuning_args, "train_llm_lora", False)):
            disabled_reason = "llm_lora_trainable"
        elif bool(getattr(self.finetuning_args, "enable_gnn_injection", True)) or bool(
            getattr(host_model, "enable_graph_injection", False)
        ):
            disabled_reason = "gnn_injection_enabled"
        elif self._to_bool_flag(self._get_active_generation_value("do_sample", False)):
            disabled_reason = "generation_is_sampling"
        elif self._to_int_flag(self._get_active_generation_value("num_beams", 1), 1) != 1:
            disabled_reason = "generation_is_beam_search"

        if disabled_reason is not None:
            if not self._eval_query_hidden_cache_warning_emitted:
                logger.info_rank0("Eval query hidden cache disabled: %s.", disabled_reason)
                self._eval_query_hidden_cache_warning_emitted = True
            return False

        return True

    @contextlib.contextmanager
    def _generated_replay_generation_context(self, host_model: "torch.nn.Module"):
        """Expose generated-replay-only controller settings without changing normal generation."""
        sentinel = object()
        attribute_values = {
            "_generated_replay_context_active": True,
            "_generated_replay_decode_backend": getattr(self.finetuning_args, "generated_replay_decode_backend", "eager"),
            "_generated_replay_fast_wrapper_scan_active": bool(
                getattr(self.finetuning_args, "generated_replay_fast_wrapper_scan", False)
            ),
            "_generated_replay_detailed_debug_enabled": (
                int(getattr(self.finetuning_args, "generated_replay_debug_max_steps", -1)) < 0
                or self._train_step_report_index
                < int(getattr(self.finetuning_args, "generated_replay_debug_max_steps", -1))
            ),
        }
        previous_values = {
            attribute_name: getattr(host_model, attribute_name, sentinel)
            for attribute_name in attribute_values
        }
        for attribute_name, value in attribute_values.items():
            setattr(host_model, attribute_name, value)
        try:
            yield
        finally:
            for attribute_name, previous_value in previous_values.items():
                if previous_value is sentinel:
                    delattr(host_model, attribute_name)
                else:
                    setattr(host_model, attribute_name, previous_value)

    @staticmethod
    def _truncate_generated_replay_continuation(
        token_ids: List[int], eos_token_id: Any, pad_token_id: Optional[int]
    ) -> List[int]:
        if torch.is_tensor(eos_token_id):
            eos_token_id = eos_token_id.detach().cpu().reshape(-1).tolist()
        if isinstance(eos_token_id, (list, tuple, set)):
            eos_token_ids = {int(token_id) for token_id in eos_token_id}
        elif eos_token_id is None:
            eos_token_ids = set()
        else:
            eos_token_ids = {int(eos_token_id)}

        continuation = [int(token_id) for token_id in token_ids]
        for token_index, token_id in enumerate(continuation):
            if token_id in eos_token_ids:
                return continuation[: token_index + 1]

        if pad_token_id is not None:
            while continuation and continuation[-1] == int(pad_token_id):
                continuation.pop()
        return continuation

    def _generate_replay_response_token_ids_batch(
        self,
        generation_model: "torch.nn.Module",
        prompt_token_rows: List[List[int]],
        user_ids: List[int],
        gen_kwargs: Dict[str, Any],
        device: torch.device,
        _allow_query_retry: bool = True,
        _enforce_query_anchor: bool = True,
        fallback_response_token_rows: Optional[List[List[int]]] = None,
    ) -> List[List[int]]:
        self._last_generated_replay_early_stop_count = 0
        self._last_generated_replay_query_retry_count = 0
        self._last_generated_replay_query_guard_failure_count = 0
        self._last_generated_replay_label_fallback_records = []
        if len(prompt_token_rows) != len(user_ids):
            raise ValueError("Generated replay prompts and user ids must have the same batch size.")
        if not prompt_token_rows:
            return []

        response_rows: List[List[int]] = [[] for _ in prompt_token_rows]
        active_row_indices = [row_index for row_index, prompt in enumerate(prompt_token_rows) if prompt]
        if not active_row_indices:
            return response_rows
        active_prompt_rows = [prompt_token_rows[row_index] for row_index in active_row_indices]
        active_user_ids = [user_ids[row_index] for row_index in active_row_indices]

        pad_token_id = gen_kwargs.get("pad_token_id", getattr(self.processing_class, "pad_token_id", None))
        if pad_token_id is None:
            pad_token_id = gen_kwargs.get("eos_token_id", getattr(self.processing_class, "eos_token_id", 0))
        if isinstance(pad_token_id, (list, tuple)):
            pad_token_id = pad_token_id[0]
        pad_token_id = int(pad_token_id if pad_token_id is not None else 0)
        max_prompt_length = max(len(prompt_token_ids) for prompt_token_ids in active_prompt_rows)
        prompt_tensor = torch.full(
            (len(active_prompt_rows), max_prompt_length),
            pad_token_id,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros_like(prompt_tensor, dtype=torch.long, device=device)
        for row_index, prompt_token_ids in enumerate(active_prompt_rows):
            prompt_length = len(prompt_token_ids)
            prompt_tensor[row_index, -prompt_length:] = torch.tensor(
                prompt_token_ids, dtype=torch.long, device=device
            )
            attention_mask[row_index, -prompt_length:] = 1

        generate_kwargs = dict(gen_kwargs)
        finetuning_args = getattr(self, "finetuning_args", None)
        anchor_mode = str(getattr(finetuning_args, "recommendation_query_anchor", "eos")).lower()
        query_early_stop_enabled = bool(
            getattr(finetuning_args, "generated_replay_early_stop_on_query", False)
        ) and anchor_mode in {"step3_item_name_end", "step3_item_emb"}
        host_model = self._get_ranking_host_model() if query_early_stop_enabled else None
        query_tracker: Optional[_GeneratedReplayQueryCompletionTracker] = None
        if query_early_stop_enabled:
            if host_model is None:
                raise RuntimeError("Cannot install generated-replay query guard without the Qwen2 host model.")
            query_tracker = _GeneratedReplayQueryCompletionTracker(
                prompt_length=max_prompt_length,
                tokenizer=self.processing_class,
                anchor_mode=anchor_mode,
                item_emb_token_id=getattr(host_model, "item_emb_id", None),
                validate_response=lambda response: self._prepare_response_for_full_replay(host_model, response),
            )

            eos_token_ids: set = set()
            self._add_token_id_values(
                eos_token_ids,
                generate_kwargs.get("eos_token_id", getattr(self.processing_class, "eos_token_id", None)),
            )
            existing_logits_processors = generate_kwargs.pop("logits_processor", None)
            logits_processors = LogitsProcessorList(list(existing_logits_processors or []))
            if eos_token_ids:
                logits_processors.append(_GeneratedReplaySuppressEosUntilQuery(query_tracker, sorted(eos_token_ids)))
            generate_kwargs["logits_processor"] = logits_processors

            existing_stopping_criteria = generate_kwargs.pop("stopping_criteria", None)
            stopping_criteria = StoppingCriteriaList(list(existing_stopping_criteria or []))
            stopping_criteria.append(_GeneratedReplayStopOnQuery(query_tracker))
            generate_kwargs["stopping_criteria"] = stopping_criteria

        try:
            # Do not put inference-only casts of trainable LoRA weights into an
            # enclosing autocast cache that the subsequent replay backward uses.
            with shared_token_readback(
                bool(getattr(finetuning_args, "generated_replay_shared_token_readback", True))
            ), torch.inference_mode(), torch.autocast(
                device.type, enabled=torch.is_autocast_enabled(device.type),
                dtype=torch.get_autocast_dtype(device.type), cache_enabled=False,
            ):
                generated_tokens = generation_model.generate(
                    input_ids=prompt_tensor,
                    attention_mask=attention_mask,
                    user_id=torch.tensor(active_user_ids, dtype=torch.long, device=device),
                    **generate_kwargs,
                )
        finally:
            self._clear_interleave_generation_state(generation_model)
        if not torch.is_tensor(generated_tokens):
            sequences = getattr(generated_tokens, "sequences", None)
            if torch.is_tensor(sequences):
                generated_tokens = sequences
            else:
                return response_rows

        generated_rows = generated_tokens.detach().cpu().tolist()
        if len(generated_rows) != len(active_row_indices):
            raise RuntimeError(
                "Generated replay returned a different batch size than its active prompts: "
                f"responses={len(generated_rows)}, prompts={len(active_row_indices)}."
            )
        eos_token_id = generate_kwargs.get("eos_token_id", getattr(self.processing_class, "eos_token_id", None))
        for active_idx, (source_row_index, generated_row) in enumerate(zip(active_row_indices, generated_rows)):
            continuation = generated_row[max_prompt_length:]
            completion_length = (
                query_tracker.completion_lengths[active_idx]
                if query_tracker is not None and active_idx < len(query_tracker.completion_lengths)
                else None
            )
            if completion_length is not None:
                response_rows[source_row_index] = [int(token_id) for token_id in continuation[:completion_length]]
            else:
                response_rows[source_row_index] = self._truncate_generated_replay_continuation(
                    continuation,
                    eos_token_id,
                    pad_token_id,
                )

        early_stop_count = int(sum(query_tracker.done)) if query_tracker is not None else 0
        retry_count = 0
        if query_early_stop_enabled and host_model is not None:
            query_failures: List[Tuple[int, str]] = []
            for source_row_index in active_row_indices:
                _, query_position, failure_reason = self._prepare_response_for_full_replay(
                    host_model, response_rows[source_row_index]
                )
                if query_position is None or failure_reason is not None:
                    query_failures.append((source_row_index, str(failure_reason or "query_anchor_not_found")))

            initial_max_new_tokens = int(generate_kwargs.get("max_new_tokens", 1024))
            retry_max_new_tokens = int(
                getattr(finetuning_args, "generated_replay_query_retry_max_new_tokens", 1536)
            )
            if query_failures and _allow_query_retry and retry_max_new_tokens > initial_max_new_tokens:
                failed_row_indices = [source_row_index for source_row_index, _ in query_failures]
                retry_count = len(failed_row_indices)
                retry_batch_size = max(
                    1,
                    int(getattr(finetuning_args, "per_device_generated_replay_batch_size", 1)),
                )
                for retry_start in range(0, len(failed_row_indices), retry_batch_size):
                    retry_source_rows = failed_row_indices[retry_start : retry_start + retry_batch_size]
                    retry_kwargs = dict(gen_kwargs)
                    retry_kwargs["max_new_tokens"] = retry_max_new_tokens
                    retried_rows = self._generate_replay_response_token_ids_batch(
                        generation_model,
                        [prompt_token_rows[source_row_index] for source_row_index in retry_source_rows],
                        [user_ids[source_row_index] for source_row_index in retry_source_rows],
                        retry_kwargs,
                        device,
                        _allow_query_retry=False,
                        _enforce_query_anchor=False,
                    )
                    early_stop_count += int(getattr(self, "_last_generated_replay_early_stop_count", 0))
                    for source_row_index, retried_row in zip(retry_source_rows, retried_rows):
                        response_rows[source_row_index] = retried_row

            final_failures: List[Tuple[int, str, int]] = []
            for source_row_index in active_row_indices:
                _, query_position, failure_reason = self._prepare_response_for_full_replay(
                    host_model, response_rows[source_row_index]
                )
                if query_position is None or failure_reason is not None:
                    final_failures.append(
                        (
                            source_row_index,
                            str(failure_reason or "query_anchor_not_found"),
                            len(response_rows[source_row_index]),
                        )
                    )

            self._last_generated_replay_query_guard_failure_count = len(final_failures)
            self._last_generated_replay_label_fallback_records = self._apply_generated_replay_label_fallbacks(
                host_model,
                response_rows,
                final_failures,
                fallback_response_token_rows,
                _enforce_query_anchor,
            )

        self._last_generated_replay_early_stop_count = early_stop_count
        self._last_generated_replay_query_retry_count = retry_count
        return response_rows

    def _generate_replay_response_token_ids(
        self,
        generation_model: "torch.nn.Module",
        prompt_token_ids: List[int],
        user_id: int,
        gen_kwargs: Dict[str, Any],
        device: torch.device,
    ) -> List[int]:
        """Compatibility wrapper for tests and configurations using generation batch size one."""
        return self._generate_replay_response_token_ids_batch(
            generation_model,
            [prompt_token_ids],
            [user_id],
            gen_kwargs,
            device,
        )[0]

    def _prepare_generated_replay_payload(
        self,
        host_model: "torch.nn.Module",
        prompt_token_ids: List[int],
        response_token_ids: List[int],
    ) -> Tuple[List[int], int, Optional[str]]:
        replay_response_token_ids, query_response_index, failure_reason = self._prepare_response_for_full_replay(
            host_model,
            response_token_ids,
        )
        if failure_reason is not None:
            return prompt_token_ids, -1, failure_reason
        if query_response_index is None:
            return prompt_token_ids, -1, "query_anchor_not_found"
        full_input_ids = prompt_token_ids + replay_response_token_ids
        query_position = len(prompt_token_ids) + int(query_response_index)
        get_injection_mode = getattr(host_model, "_get_gnn_injection_mode", None)
        injection_mode = str(get_injection_mode() if callable(get_injection_mode) else getattr(host_model, "gnn_injection_mode", "anchor")).lower()
        graph_injection_enabled = bool(getattr(host_model, "enable_graph_injection", True)) and not bool(
            getattr(host_model, "disable_item_injection", False)
        )
        item_emb_id = getattr(host_model, "item_emb_id", None)
        model_sequence_length = len(full_input_ids)
        if injection_mode == "bridge" and graph_injection_enabled and item_emb_id is not None:
            bridge_shift_before_query = sum(
                1 for token_id in full_input_ids[:query_position] if int(token_id) == int(item_emb_id)
            )
            bridge_shift_total = sum(1 for token_id in full_input_ids if int(token_id) == int(item_emb_id))
            query_position += bridge_shift_before_query
            model_sequence_length += bridge_shift_total
        if query_position < 0 or query_position >= model_sequence_length:
            return prompt_token_ids, -1, "query_position_out_of_range"
        return full_input_ids, int(query_position), None

    @staticmethod
    def _generated_replay_graph_injection_enabled(host_model: "torch.nn.Module") -> bool:
        if not bool(getattr(host_model, "enable_graph_injection", False)):
            return False
        if bool(getattr(host_model, "disable_item_injection", False)):
            return False
        return bool(getattr(host_model, "enable_item_token_injection", True)) or bool(
            getattr(host_model, "enable_user_token_injection", True)
        )

    def _validate_generated_replay_interleave_alignment(
        self,
        host_model: "torch.nn.Module",
        full_input_ids: List[int],
        response_start_position: int,
    ) -> Optional[str]:
        """Validate response-owned wrappers before a strict replay forward."""
        if not self._generated_replay_graph_injection_enabled(host_model):
            return None

        tokenizer = self.processing_class
        response_token_ids = full_input_ids[int(response_start_position) :]
        try:
            response_text = tokenizer.decode(
                response_token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except TypeError:
            response_text = tokenizer.decode(response_token_ids, skip_special_tokens=False)

        def extract_section(step: int) -> str:
            markers = list(
                re.finditer(
                    rf"Step\s*{step}(?:\s*\([^\r\n]*\))?\s*:",
                    response_text,
                    flags=re.IGNORECASE,
                )
            )
            if not markers:
                return ""
            marker = markers[-1]
            end_candidates = []
            separator_position = response_text.find("###", marker.end())
            if separator_position >= 0:
                end_candidates.append(separator_position)
            next_marker = re.search(
                rf"Step\s*{step + 1}(?:\s*\([^\r\n]*\))?\s*:",
                response_text[marker.end() :],
                flags=re.IGNORECASE,
            )
            if next_marker is not None:
                end_candidates.append(marker.end() + next_marker.start())
            end = min(end_candidates) if end_candidates else len(response_text)
            return response_text[marker.start() : end]

        top_k = max(1, int(getattr(host_model, "semantic_injection_top_k", 5)))
        num_items = int(getattr(host_model, "num_items", 0) or 0)
        item_ids_by_step: Dict[int, List[int]] = {}
        placeholder_counts: Dict[int, int] = {}
        specs = {
            1: ("<item_emb>", "<|item_emb|>", "</item_emb>"),
            2: ("<neighbor_emb>", "<|user_emb|>", "</neighbor_emb>"),
        }
        enabled_by_step = {
            1: bool(getattr(host_model, "enable_item_token_injection", True)),
            2: bool(getattr(host_model, "enable_user_token_injection", True)),
        }
        no_miss = self._eval_no_miss_enabled()
        name_sep = (
            r"(?:(?:#|\s*)(?P<name>(?:(?!</item_name>).)*))?"
            if no_miss
            else r"(?:#(?P<name>(?:(?!</item_name>).)*))?"
        )
        for step, (wrapper_open, token, wrapper_close) in specs.items():
            if not enabled_by_step[step]:
                continue
            section = extract_section(step)
            placeholder_count = section.count(token)
            pair_pattern = re.compile(
                r"<item_name>\s*(?P<id>\d+)\s*"
                + name_sep
                + r"</item_name>\s*"
                + re.escape(wrapper_open)
                + r"\s*"
                + re.escape(token)
                + r"\s*"
                + re.escape(wrapper_close),
                flags=re.DOTALL,
            )
            canonicalize_item_id = getattr(host_model, "_canonicalize_interleave_item_id", None)
            item_ids = []
            for match in pair_pattern.finditer(section):
                item_id = int(match.group("id"))
                item_name_val = (match.group("name") or "").strip() if no_miss else (match.group("name") or "")
                if callable(canonicalize_item_id) and item_name_val:
                    item_id = int(canonicalize_item_id(item_id, item_name_val))
                item_ids.append(item_id)
            item_ids_by_step[step] = item_ids
            placeholder_counts[step] = placeholder_count
            if placeholder_count != len(item_ids):
                return (
                    f"step{step}_wrapper_id_mismatch:placeholders={placeholder_count},"
                    f"adjacent_ids={len(item_ids)}"
                )
            if placeholder_count > top_k:
                return f"step{step}_placeholder_count_exceeds_top_k:{placeholder_count}>{top_k}"
            if num_items > 0:
                invalid_ids = [item_id for item_id in item_ids if not 0 <= item_id < num_items]
                if invalid_ids:
                    return f"step{step}_item_id_out_of_range:{invalid_ids[:4]}"

        step1_ids = item_ids_by_step.get(1, [])
        if enabled_by_step[1] and not step1_ids:
            return "step1_has_no_aligned_item_wrapper"
        if enabled_by_step[2]:
            step2_ids = item_ids_by_step.get(2, [])
            selected_step2_count = len(step2_ids) if step2_ids else len(step1_ids)
            if placeholder_counts.get(2, 0) != selected_step2_count:
                return (
                    "step2_selected_id_count_mismatch:"
                    f"placeholders={placeholder_counts.get(2, 0)},selected_ids={selected_step2_count}"
                )
        return None

    def _should_use_generated_replay_query_hidden_cache(self, host_model: "torch.nn.Module") -> bool:
        requested = bool(getattr(self.finetuning_args, "generated_replay_query_hidden_cache", False))
        if not requested:
            return False

        disabled_reason = None
        if self._get_recommendation_train_query_source() != "generated_replay":
            disabled_reason = "recommendation_train_query_source_is_not_generated_replay"
        elif bool(getattr(self.finetuning_args, "enable_lm_loss", True)):
            disabled_reason = "lm_loss_enabled"
        elif bool(getattr(self.finetuning_args, "train_llm_lora", False)):
            disabled_reason = "llm_lora_trainable"
        elif bool(getattr(self.finetuning_args, "enable_gnn_injection", True)) or bool(
            getattr(host_model, "enable_graph_injection", False)
        ):
            disabled_reason = "gnn_injection_enabled"

        if disabled_reason is not None:
            if not self._generated_replay_hidden_cache_warning_emitted:
                logger.info_rank0("Generated replay query hidden cache disabled: %s.", disabled_reason)
                self._generated_replay_hidden_cache_warning_emitted = True
            return False

        return True

    def _compute_generated_replay_training_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, prepare_only=False):
        if not prepare_only and getattr(self, "_prepared_replay_window", None):
            return self._forward_prepared_replay(model, inputs)
        input_ids = inputs.get("input_ids")
        if not torch.is_tensor(input_ids):
            raise ValueError("generated replay training requires `input_ids` in the batch.")
        attention_mask = inputs.get("attention_mask")
        labels = inputs.get("labels")
        prompt_boundary_labels = inputs.get("recommendation_query_labels", labels)
        user_ids = inputs.get("user_id")
        target_item_ids = inputs.get("target_item_id")
        if not torch.is_tensor(user_ids) or not torch.is_tensor(target_item_ids):
            raise ValueError("generated replay training requires `user_id` and `target_item_id` in the batch.")

        host_model = self._get_ranking_host_model()
        if host_model is None:
            raise RuntimeError("Cannot locate the underlying Qwen2 recommendation model for generated replay training.")

        generation_model = self.accelerator.unwrap_model(model)
        generation_device = self._infer_model_device(generation_model)
        replay_device = input_ids.device
        gen_kwargs = self._get_generated_replay_generation_kwargs()
        graph_pool = getattr(host_model, "_decode_graph_pool", None)
        graph_before = {name: getattr(graph_pool, name, 0) for name in ("captures", "replays", "fallbacks")}
        prompt_token_rows = self._extract_training_prompt_token_ids(input_ids, attention_mask, prompt_boundary_labels)
        label_response_token_rows = self._extract_training_response_token_ids(
            input_ids, attention_mask, prompt_token_rows
        )
        use_cache = bool(getattr(self.finetuning_args, "generated_cot_replay_cache", True)) and not bool(
            getattr(self.finetuning_args, "enable_lm_loss", True)
        )
        hidden_cache_requested = bool(getattr(self.finetuning_args, "generated_replay_query_hidden_cache", False))
        use_hidden_cache = self._should_use_generated_replay_query_hidden_cache(host_model)

        replay_examples_by_row: List[Optional[Dict[str, Any]]] = [None] * len(prompt_token_rows)
        pending_generation: List[Dict[str, Any]] = []
        cache_hits = 0
        cache_misses = 0
        hidden_cache_hits = 0
        hidden_cache_misses = 0
        hidden_cache_failures = 0
        hidden_cache_disabled = len(prompt_token_rows) if hidden_cache_requested and not use_hidden_cache else 0
        generation_seconds = 0.0
        generation_call_count = 0
        generated_token_count = 0
        generated_row_count = 0
        early_stop_count = 0
        query_retry_count = 0
        query_guard_failure_count = 0
        label_fallback_count = 0
        generation_batch_size = int(
            getattr(self.finetuning_args, "per_device_generated_replay_batch_size", 1)
        )
        was_training = bool(generation_model.training)
        generation_model.eval()
        try:
            for row_idx, prompt_token_ids in enumerate(prompt_token_rows):
                user_id = int(user_ids[row_idx].detach().item())
                target_item_id = int(target_item_ids[row_idx].detach().item())
                cache_key = self._generated_replay_cache_key(prompt_token_ids, user_id, target_item_id, gen_kwargs)
                if (getattr(self.finetuning_args, "generated_replay_trajectory_mode", "online") != "online"
                        and not self.finetuning_args.generated_replay_prepare_only):
                    store = getattr(self, "_trajectory_store", None)
                    if store is None or "bpr_negative_sample_index" not in inputs:
                        raise RuntimeError("Static replay requires a bound cache and stable sample indices")
                    sample_index = int(inputs["bpr_negative_sample_index"][row_idx].item())
                    payload = store.lookup(sample_index, prompt_token_ids, user_id, target_item_id)
                    disabled_kinds = disabled_injection_kinds(host_model, model=True)
                    if disabled_kinds:
                        # Derived no-wrapper trajectory stores should already be clean. Keep
                        # this guard so a stale/misrouted cache cannot silently restore the
                        # Step1/Step2 wrapper tokens during indexed replay.
                        response_start = int(payload["interleave_response_start_position"])
                        response_ids = payload["input_ids"][response_start:]
                        response_text = self.processing_class.decode(
                            response_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                        )
                        stripped = strip_response_wrappers(response_text, disabled_kinds)
                        if stripped != response_text:
                            clean_ids, clean_query, error = self._prepare_response_for_full_replay(
                                host_model, self.processing_class.encode(stripped, add_special_tokens=False)
                            )
                            if error:
                                raise RuntimeError(f"Cannot strip cached interleave wrappers: {error}")
                            payload["input_ids"] = payload["input_ids"][:response_start] + clean_ids
                            payload["query_position"] = response_start + int(clean_query)
                    payload["hidden_cache_key"] = cache_key
                    replay_examples_by_row[row_idx] = payload
                    cache_hits += 1
                    label_fallback_count += int(payload.get("label_fallback", False))
                    continue
                hidden_cached_payload = self._generated_replay_query_hidden_cache.get(cache_key) if use_hidden_cache else None
                if hidden_cached_payload is not None:
                    hidden_cache_hits += 1
                    payload = {
                        "input_ids": prompt_token_ids,
                        "query_position": -1,
                        "failure_reason": hidden_cached_payload.get("failure_reason"),
                        "hidden_cache_key": cache_key,
                        "query_hidden_state": hidden_cached_payload.get("query_hidden_state"),
                        "interleave_response_start_position": len(prompt_token_ids),
                    }
                    replay_examples_by_row[row_idx] = payload
                    continue

                if use_hidden_cache:
                    hidden_cache_misses += 1
                cached_payload = self._generated_cot_replay_cache.get(cache_key) if use_cache else None
                if cached_payload is not None:
                    cache_hits += 1
                    payload = dict(cached_payload)
                    payload["hidden_cache_key"] = cache_key
                    payload.setdefault("interleave_response_start_position", len(prompt_token_ids))
                    label_fallback_count += int(bool(payload.get("label_fallback", False)))
                    replay_examples_by_row[row_idx] = payload
                else:
                    cache_misses += 1
                    pending_generation.append(
                        {
                            "row_idx": row_idx,
                            "prompt_token_ids": prompt_token_ids,
                            "user_id": user_id,
                            "target_item_id": target_item_id,
                            "sample_index": (
                                int(inputs["bpr_negative_sample_index"][row_idx].detach().item())
                                if torch.is_tensor(inputs.get("bpr_negative_sample_index"))
                                else row_idx
                            ),
                            "negative_chunk_index": (
                                int(inputs["bpr_negative_chunk_index"][row_idx].detach().item())
                                if torch.is_tensor(inputs.get("bpr_negative_chunk_index"))
                                else 0
                            ),
                            "cache_key": cache_key,
                        }
                    )

            with self._generated_replay_generation_context(host_model):
                for chunk_start in range(0, len(pending_generation), generation_batch_size):
                    generation_chunk = pending_generation[chunk_start : chunk_start + generation_batch_size]
                    generation_start_time = time.perf_counter()
                    response_token_rows = self._generate_replay_response_token_ids_batch(
                        generation_model,
                        [entry["prompt_token_ids"] for entry in generation_chunk],
                        [entry["user_id"] for entry in generation_chunk],
                        gen_kwargs,
                        generation_device,
                        fallback_response_token_rows=[
                            label_response_token_rows[entry["row_idx"]] for entry in generation_chunk
                        ],
                    )
                    early_stop_count += int(getattr(self, "_last_generated_replay_early_stop_count", 0))
                    query_retry_count += int(getattr(self, "_last_generated_replay_query_retry_count", 0))
                    query_guard_failure_count += int(
                        getattr(self, "_last_generated_replay_query_guard_failure_count", 0)
                    )
                    fallback_records = list(
                        getattr(self, "_last_generated_replay_label_fallback_records", [])
                    )
                    label_fallback_count += sum(
                        bool(record.get("fallback_applied", True)) for record in fallback_records
                    )
                    fallback_records_by_row = {
                        int(record["row_idx"]): record
                        for record in fallback_records
                        if bool(record.get("fallback_applied", True))
                    }
                    for fallback_record in fallback_records:
                        local_row_idx = int(fallback_record["row_idx"])
                        entry = generation_chunk[local_row_idx]
                        enriched_record = dict(fallback_record)
                        enriched_record.update(
                            {
                                "rank": (
                                    dist.get_rank()
                                    if dist.is_available() and dist.is_initialized()
                                    else int(os.environ.get("RANK", "0"))
                                ),
                                "optimizer_step": int(self.state.global_step),
                                "epoch": float(self.state.epoch) if self.state.epoch is not None else None,
                                "batch_row": int(entry["row_idx"]),
                                "sample_index": int(entry["sample_index"]),
                                "negative_chunk_index": int(entry["negative_chunk_index"]),
                                "user_id": int(entry["user_id"]),
                                "target_item_id": int(entry["target_item_id"]),
                                "prompt_token_sha1": entry["cache_key"][0],
                            }
                        )
                        self._write_generated_replay_fallback_record(enriched_record)
                    generation_seconds += time.perf_counter() - generation_start_time
                    generation_call_count += 1
                    generated_row_count += len(generation_chunk)
                    if len(response_token_rows) != len(generation_chunk):
                        raise RuntimeError(
                            "Generated replay returned a different number of responses than prompts: "
                            f"responses={len(response_token_rows)}, prompts={len(generation_chunk)}."
                        )

                    for local_row_idx, (entry, response_token_ids) in enumerate(
                        zip(generation_chunk, response_token_rows)
                    ):
                        fallback_record = fallback_records_by_row.get(local_row_idx)
                        generated_token_count += int(
                            fallback_record["generated_token_count"]
                            if fallback_record is not None
                            else len(response_token_ids)
                        )
                        full_input_ids, query_position, failure_reason = self._prepare_generated_replay_payload(
                            host_model,
                            entry["prompt_token_ids"],
                            response_token_ids,
                        )
                        response_start_position = len(entry["prompt_token_ids"])
                        alignment_failure = None
                        if failure_reason is None:
                            alignment_failure = self._validate_generated_replay_interleave_alignment(
                                host_model,
                                full_input_ids,
                                response_start_position,
                            )
                        if getattr(self.finetuning_args, "prompt_candidate_pool_size", 0):
                            if alignment_failure is not None:
                                query_position, failure_reason = -1, "interleave_alignment:" + str(alignment_failure)
                            if prepare_only:
                                self._candidate_generated_rows[entry["sample_index"]] = list(response_token_ids)
                        elif alignment_failure is not None:
                            generated_response_token_ids = list(response_token_ids)
                            label_response_token_ids = label_response_token_rows[entry["row_idx"]]
                            (
                                fallback_input_ids,
                                fallback_query_position,
                                fallback_failure_reason,
                            ) = self._prepare_generated_replay_payload(
                                host_model,
                                entry["prompt_token_ids"],
                                label_response_token_ids,
                            )
                            if fallback_failure_reason is None:
                                fallback_failure_reason = self._validate_generated_replay_interleave_alignment(
                                    host_model,
                                    fallback_input_ids,
                                    response_start_position,
                                )
                            if fallback_failure_reason is None:
                                full_input_ids = fallback_input_ids
                                query_position = fallback_query_position
                                failure_reason = None
                                if fallback_record is None:
                                    fallback_record = {
                                        "row_idx": int(local_row_idx),
                                        "failure_reason": f"interleave_alignment:{alignment_failure}",
                                        "generated_token_count": len(generated_response_token_ids),
                                        "generated_token_sha1": self._generated_replay_token_ids_sha1(
                                            generated_response_token_ids
                                        ),
                                        "generated_tail_token_ids": generated_response_token_ids[-128:],
                                        "label_token_count": len(label_response_token_ids),
                                        "label_token_sha1": self._generated_replay_token_ids_sha1(
                                            label_response_token_ids
                                        ),
                                        "fallback_source": "teacher_forced_label",
                                    }
                                    label_fallback_count += 1
                                    enriched_record = dict(fallback_record)
                                    enriched_record.update(
                                        {
                                            "rank": (
                                                dist.get_rank()
                                                if dist.is_available() and dist.is_initialized()
                                                else int(os.environ.get("RANK", "0"))
                                            ),
                                            "optimizer_step": int(self.state.global_step),
                                            "epoch": float(self.state.epoch) if self.state.epoch is not None else None,
                                            "batch_row": int(entry["row_idx"]),
                                            "sample_index": int(entry["sample_index"]),
                                            "negative_chunk_index": int(entry["negative_chunk_index"]),
                                            "user_id": int(entry["user_id"]),
                                            "target_item_id": int(entry["target_item_id"]),
                                            "prompt_token_sha1": entry["cache_key"][0],
                                        }
                                    )
                                    self._write_generated_replay_fallback_record(enriched_record)
                            else:
                                full_input_ids = list(entry["prompt_token_ids"])
                                query_position = -1
                                failure_reason = (
                                    f"interleave_alignment:{alignment_failure};"
                                    f"label_fallback_invalid:{fallback_failure_reason}"
                                )
                        payload = {
                            "input_ids": full_input_ids,
                            "query_position": int(query_position),
                            "failure_reason": failure_reason,
                            "hidden_cache_key": entry["cache_key"],
                            "label_fallback": fallback_record is not None,
                            "interleave_response_start_position": response_start_position,
                        }
                        if use_cache:
                            self._generated_cot_replay_cache[entry["cache_key"]] = {
                                key: value for key, value in payload.items() if key != "hidden_cache_key"
                            }
                        replay_examples_by_row[entry["row_idx"]] = payload
        finally:
            if was_training:
                generation_model.train()
            model.train()

        if any(example is None for example in replay_examples_by_row):
            missing_rows = [row_idx for row_idx, example in enumerate(replay_examples_by_row) if example is None]
            raise RuntimeError(f"Generated replay did not build payloads for batch rows: {missing_rows}.")
        replay_examples = [example for example in replay_examples_by_row if example is not None]
        if self.finetuning_args.replay_query_token and not self.finetuning_args.generated_replay_prepare_only:
            from ...model.recommendation.query_readout import append_query_readout, expand_evidence_tokens
            if use_hidden_cache or host_model._get_gnn_injection_mode() != "direct":
                raise ValueError("Dedicated Query training requires direct online hidden-state replay")
            _arch = getattr(host_model.config, "collab_proj_arch", "legacy")
            expand_mult = 8 if _arch == "linear_ln_rms_8tok" else (4 if _arch in ("linear_ln_rms_4tok", "linear_ln_rms_1tok_repeat4_gated") else 1)
            ev_ids = [getattr(host_model, "item_emb_id", None), getattr(host_model, "user_emb_id", None)]
            for example in replay_examples:
                if example.get("failure_reason") is None and int(example["query_position"]) >= 0:
                    inp_ids = example["input_ids"]
                    qpos = int(example["query_position"])
                    rstart = int(example["interleave_response_start_position"])
                    if expand_mult > 1:
                        inp_ids, qpos = expand_evidence_tokens(inp_ids, qpos, rstart, ev_ids, repeat=expand_mult)
                    example["input_ids"], example["query_position"] = append_query_readout(
                        inp_ids, qpos, rstart, host_model.config.replay_query_token_id,
                    )
        if getattr(self.finetuning_args, "generated_replay_prepare_only", False):
            self._last_trajectory_examples = replay_examples
        failures = sum(example.get("failure_reason") is not None for example in replay_examples)
        graph_pool = getattr(host_model, "_decode_graph_pool", None)
        graph_stats = {f"generated_replay_cuda_graph_{name}": getattr(graph_pool, name, 0) - value
                       for name, value in graph_before.items()}

        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.processing_class, "eos_token_id", 0)
        pad_token_id = int(pad_token_id if pad_token_id is not None else 0)
        align_pad_token_id = self._get_align_pad_token_id()
        max_length = max(1, max(len(example["input_ids"]) for example in replay_examples))
        replay_input_ids = torch.full((len(replay_examples), max_length), pad_token_id, dtype=torch.long, device=replay_device)
        replay_attention_mask = torch.zeros_like(replay_input_ids, dtype=torch.long, device=replay_device)
        replay_query_positions = torch.full((len(replay_examples),), -1, dtype=torch.long, device=replay_device)
        replay_response_start_positions = torch.full(
            (len(replay_examples),), -1, dtype=torch.long, device=replay_device
        )
        for row_idx, example in enumerate(replay_examples):
            token_ids = [int(token_id) for token_id in example["input_ids"]]
            if not token_ids:
                continue
            token_tensor = torch.tensor(token_ids, dtype=torch.long, device=replay_device)
            replay_input_ids[row_idx, : len(token_ids)] = token_tensor
            token_attention_mask = torch.ones_like(token_tensor, dtype=torch.long, device=replay_device)
            if align_pad_token_id is not None:
                token_attention_mask.masked_fill_(token_tensor == int(align_pad_token_id), 0)
            replay_attention_mask[row_idx, : len(token_ids)] = token_attention_mask
            replay_query_positions[row_idx] = int(example["query_position"])
            replay_response_start_positions[row_idx] = int(example["interleave_response_start_position"])

        common_inputs: Dict[str, Any] = {
            "user_id": user_ids.to(replay_device),
            "target_item_id": target_item_ids.to(replay_device),
            "recommendation_query_mode": "generated_replay_hidden_cache" if use_hidden_cache else "generated_replay",
            "return_dict": True,
        }
        if getattr(self.finetuning_args, "contrastive_loss_mode", "original") == "evidence_aware":
            common_inputs["evidence_optimizer_step"] = int(self.state.global_step)
        for key in (
            "bpr_negative_sample_index",
            "bpr_negative_chunk_index",
            "bpr_negative_epoch",
            "bpr_negative_seed",
        ):
            if key in inputs:
                value = inputs[key]
                common_inputs[key] = value.to(replay_device) if torch.is_tensor(value) else value

        if not prepare_only:
            from .evidence_epoch_cache import attach_epoch_cache
            attach_epoch_cache(self, common_inputs)
        replay_forward_start_time = time.perf_counter()
        if prepare_only:
            replay_inputs = dict(common_inputs, input_ids=replay_input_ids, attention_mask=replay_attention_mask,
                recommendation_query_positions=replay_query_positions,
                interleave_response_start_positions=replay_response_start_positions,
                strict_interleave_response_alignment=True, output_hidden_states=False, use_cache=False, logits_to_keep=1)
            statistics = {
                "generated_replay_cache_hit_count": cache_hits,
                "generated_replay_cache_miss_count": cache_misses,
                "generated_replay_failure_count": failures,
                "generated_replay_generation_seconds": generation_seconds,
                "generated_replay_generation_call_count": generation_call_count,
                "generated_replay_generation_batch_size": generated_row_count / max(1, generation_call_count),
                "generated_replay_generated_token_count": generated_token_count,
                "generated_replay_early_stop_count": early_stop_count,
                "generated_replay_query_retry_count": query_retry_count,
                "generated_replay_query_guard_failure_count": query_guard_failure_count,
                "generated_replay_label_fallback_count": label_fallback_count,
                **graph_stats,
            }
            return replay_inputs, statistics
        if use_hidden_cache:
            hidden_rows: List[torch.Tensor] = []
            hidden_valid_mask: List[bool] = []
            missing_rows: List[int] = []
            for row_idx, example in enumerate(replay_examples):
                cached_hidden = example.get("query_hidden_state")
                if torch.is_tensor(cached_hidden) and example.get("failure_reason") is None:
                    hidden_rows.append(cached_hidden.detach().cpu().reshape(-1))
                    hidden_valid_mask.append(True)
                elif example.get("failure_reason") is None and int(example.get("query_position", -1)) >= 0:
                    hidden_rows.append(torch.zeros(host_model.config.hidden_size, dtype=torch.float32))
                    hidden_valid_mask.append(False)
                    missing_rows.append(row_idx)
                else:
                    hidden_cache_failures += 1
                    hidden_rows.append(torch.zeros(host_model.config.hidden_size, dtype=torch.float32))
                    hidden_valid_mask.append(False)

            if missing_rows:
                was_training = bool(generation_model.training)
                generation_model.eval()
                try:
                    with self._generated_replay_generation_context(host_model), torch.no_grad():
                        missing_index = torch.tensor(missing_rows, dtype=torch.long, device=replay_device)
                        hidden_outputs = generation_model(
                            input_ids=replay_input_ids.index_select(0, missing_index),
                            attention_mask=replay_attention_mask.index_select(0, missing_index),
                            user_id=user_ids.to(replay_device).index_select(0, missing_index),
                            interleave_response_start_positions=replay_response_start_positions.index_select(
                                0, missing_index
                            ),
                            strict_interleave_response_alignment=True,
                            output_hidden_states=False,
                            use_cache=False,
                            return_dict=True,
                            logits_to_keep=1,
                        )
                    hidden_state_table = getattr(hidden_outputs, "last_hidden_state", None)
                    if not torch.is_tensor(hidden_state_table):
                        hidden_cache_failures += len(missing_rows)
                    else:
                        for local_idx, source_row_idx in enumerate(missing_rows):
                            query_position = int(replay_query_positions[source_row_idx].item())
                            if 0 <= query_position < int(hidden_state_table.shape[1]):
                                hidden_row = hidden_state_table[local_idx, query_position, :].detach().float().cpu()
                                hidden_rows[source_row_idx] = hidden_row
                                hidden_valid_mask[source_row_idx] = True
                                cache_key = replay_examples[source_row_idx].get("hidden_cache_key")
                                if cache_key is not None:
                                    self._generated_replay_query_hidden_cache[cache_key] = {
                                        "query_hidden_state": hidden_row,
                                        "failure_reason": None,
                                    }
                            else:
                                hidden_cache_failures += 1
                finally:
                    if was_training:
                        generation_model.train()
                    model.train()

            hidden_tensor = torch.stack(hidden_rows, dim=0).to(device=replay_device)
            hidden_mask_tensor = torch.tensor(hidden_valid_mask, dtype=torch.bool, device=replay_device)
            fast_inputs = dict(common_inputs)
            fast_inputs.update(
                {
                    "precomputed_recommendation_query_hidden_states": hidden_tensor,
                    "precomputed_recommendation_query_hidden_mask": hidden_mask_tensor,
                }
            )
            with self._generated_replay_generation_context(host_model):
                outputs = model(**fast_inputs)
        else:
            replay_inputs: Dict[str, Any] = {
                "input_ids": replay_input_ids,
                "attention_mask": replay_attention_mask,
                "recommendation_query_positions": replay_query_positions,
                "interleave_response_start_positions": replay_response_start_positions,
                "strict_interleave_response_alignment": True,
                "output_hidden_states": False,
                "use_cache": False,
                "logits_to_keep": 1,
            }
            replay_inputs.update(common_inputs)
            with self._generated_replay_generation_context(host_model):
                outputs = model(**replay_inputs)
        replay_forward_seconds = time.perf_counter() - replay_forward_start_time

        loss = outputs.loss
        if loss is None:
            loss = replay_input_ids.float().sum() * 0.0
        loss = self._connect_trainable_parameters_to_loss(loss, model)
        outputs.loss = loss
        stat_device = loss.device
        for key, value in graph_stats.items():
            setattr(outputs, key, torch.tensor(float(value), device=stat_device))
        outputs.generated_replay_cache_hit_count = torch.tensor(float(cache_hits), device=stat_device)
        outputs.generated_replay_cache_miss_count = torch.tensor(float(cache_misses), device=stat_device)
        outputs.generated_replay_failure_count = torch.tensor(float(failures), device=stat_device)
        outputs.generated_replay_hidden_cache_hit_count = torch.tensor(float(hidden_cache_hits), device=stat_device)
        outputs.generated_replay_hidden_cache_miss_count = torch.tensor(float(hidden_cache_misses), device=stat_device)
        outputs.generated_replay_hidden_cache_disabled_count = torch.tensor(float(hidden_cache_disabled), device=stat_device)
        outputs.generated_replay_hidden_cache_failure_count = torch.tensor(float(hidden_cache_failures), device=stat_device)
        outputs.generated_replay_generation_seconds = torch.tensor(float(generation_seconds), device=stat_device)
        outputs.generated_replay_generation_call_count = torch.tensor(float(generation_call_count), device=stat_device)
        outputs.generated_replay_generation_batch_size = torch.tensor(
            float(generated_row_count / generation_call_count if generation_call_count else 0.0),
            device=stat_device,
        )
        outputs.generated_replay_generated_token_count = torch.tensor(float(generated_token_count), device=stat_device)
        outputs.generated_replay_early_stop_count = torch.tensor(float(early_stop_count), device=stat_device)
        outputs.generated_replay_query_retry_count = torch.tensor(float(query_retry_count), device=stat_device)
        outputs.generated_replay_query_guard_failure_count = torch.tensor(
            float(query_guard_failure_count), device=stat_device
        )
        outputs.generated_replay_label_fallback_count = torch.tensor(
            float(label_fallback_count), device=stat_device
        )
        outputs.generated_replay_replay_forward_seconds = torch.tensor(
            float(replay_forward_seconds), device=stat_device
        )
        return loss, outputs

    @override
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if getattr(self, "_paired_replay_phase", None) is not None:
            loss, outputs = self._paired_phase_loss(model, inputs)
            return (loss, outputs) if return_outputs else loss
        if "bpr_negative_chunk_index" in inputs:
            inputs["bpr_negative_epoch"] = int(math.floor(float(self.state.epoch or 0.0)))
            inputs["bpr_negative_seed"] = int(self.args.seed)

        dual_forward_phase = self._generated_replay_dual_forward_phase
        if dual_forward_phase == "lm":
            lm_inputs = dict(inputs)
            lm_inputs["compute_recommendation_loss"] = False
            loss, outputs = super().compute_loss(
                model, lm_inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
            )
            lm_loss_scale = float(self._generated_replay_dual_lm_loss_scale)
            if lm_loss_scale != 1.0:
                loss = loss * lm_loss_scale
                outputs.loss = outputs.loss * lm_loss_scale
                lm_loss_weighted = getattr(outputs, "lm_loss_weighted", None)
                if torch.is_tensor(lm_loss_weighted):
                    outputs.lm_loss_weighted = lm_loss_weighted * lm_loss_scale
            self._generated_replay_dual_lm_metrics = {
                attr_name: attr_value.detach()
                for attr_name in ("lm_loss", "lm_loss_weighted")
                if torch.is_tensor(attr_value := getattr(outputs, attr_name, None))
            }
            return (loss, outputs) if return_outputs else loss

        generated_replay = self._should_use_generated_replay_train_query(model)
        if generated_replay:
            loss, outputs = self._compute_generated_replay_training_loss(
                model,
                inputs,
                return_outputs=True,
                num_items_in_batch=num_items_in_batch,
            )
            evidence = getattr(outputs, "evidence_diagnostics", None) or {}
            if evidence.get("corruption_records") and self.state.global_step < 20:
                audit_path = os.path.join(self.args.output_dir, f"train_evidence_pairs_rank{self.accelerator.process_index}.jsonl")
                with open(audit_path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"optimizer_step": self.state.global_step,
                        "records": evidence["corruption_records"]}) + "\n")
        else:
            loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
            )

        if dual_forward_phase == "recommendation":
            for attr_name, attr_value in self._generated_replay_dual_lm_metrics.items():
                setattr(outputs, attr_name, attr_value)
            stat_device = loss.device
            outputs.generated_replay_lm_forward_rate = torch.tensor(
                float(self._generated_replay_dual_lm_forward_active), device=stat_device
            )
            outputs.generated_replay_lm_loss_scale = torch.tensor(
                float(self._generated_replay_dual_lm_loss_scale)
                if self._generated_replay_dual_lm_forward_active
                else 0.0,
                device=stat_device,
            )

        if model.training:
            window_valid_query_count = self._current_aux_window_valid_query_count
            returned_loss_scale = (
                self.accelerator.num_processes
                if self.args.average_tokens_across_devices
                and (num_items_in_batch is not None or (generated_replay and window_valid_query_count is not None))
                else 1
            )
            if generated_replay:
                # Replay calls model() directly, bypassing HF compute_loss's DDP
                # compensation. Scale BOTH the raw loss and its correction, once.
                # Query normalization also applies on steps without an LM token count.
                # Keep outputs.loss unscaled for metrics (no in-place multiplication).
                loss = loss * returned_loss_scale
            in_batch_counts = getattr(self, "_in_batch_window_counts", None)
            if (window_valid_query_count is not None and window_valid_query_count > 0) or in_batch_counts is not None:
                # LM is normalized over the full accumulation window; weight auxiliary means by their query share.
                loss_delta = loss.new_zeros(())
                for loss_name in ("bpr", "full_item_ce", "infonce", "util"):
                    weighted_attr = f"recommendation_{loss_name}_loss_weighted"
                    count_attr = f"recommendation_{loss_name}_query_count"
                    weighted_loss = getattr(outputs, weighted_attr, None)
                    query_count = getattr(outputs, count_attr, None)
                    if weighted_loss is None or query_count is None:
                        continue
                    if torch.is_tensor(query_count):
                        query_count = float(query_count.detach().item())
                    else:
                        query_count = float(query_count)
                    if loss_name == "util" and getattr(self, "_evidence_util_window_count", None) is not None:
                        denominator = self._evidence_util_window_count
                        factor = query_count / denominator if denominator else 0.0
                    elif in_batch_counts is not None and loss_name in in_batch_counts:
                        # DDP averages gradients: make each enabled objective a global
                        # mean over nonempty queries, independently of LM token settings.
                        denominator = in_batch_counts[loss_name]
                        factor = (query_count / denominator if denominator else 0.0)
                        factor *= self.accelerator.num_processes / returned_loss_scale
                    else:
                        factor = query_count / float(window_valid_query_count) if window_valid_query_count else 0.0
                    scaled_weighted_loss = weighted_loss * factor
                    loss_delta = loss_delta + scaled_weighted_loss - weighted_loss
                    setattr(outputs, weighted_attr, scaled_weighted_loss)

                loss = loss + loss_delta * returned_loss_scale
                outputs.loss = outputs.loss + loss_delta

            self._train_step_report_index += 1
            step_metrics = self._collect_train_step_metrics(outputs)
            for attr in ('recommendation_util_loss','recommendation_util_loss_weighted','recommendation_util_query_count'):
                value=getattr(outputs,attr,None)
                if value is not None:step_metrics[attr]=self._reduce_scalar_for_logging(value,reduction='sum' if attr.endswith('count') else 'mean')
            for name,value in (getattr(outputs,'evidence_diagnostics',None) or {}).items():
                if name.startswith('evidence_util_'):
                    step_metrics[name]=self._reduce_scalar_for_logging(value,reduction='mean')
            step_metrics.update(self._collect_graph_injection_gate_metrics(model))
            self._accumulate_train_loss_components(step_metrics)
            self._write_train_step_loss_log(step_metrics, self._get_latest_train_recommendation_debug(reset=True))

        return (loss, outputs) if return_outputs else loss

    @override
    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        merged_logs = dict(logs)
        if self.optimizer is not None:
            for param_group in self.optimizer.param_groups:
                group_name = param_group.get("group_name")
                if group_name in {"lora", "collab_proj"}:
                    merged_logs[f"{group_name}_learning_rate"] = float(param_group["lr"])
                    if group_name == "lora" and self.state.global_step < math.ceil(
                        self.state.max_steps * self.finetuning_args.interleave_lora_freeze_ratio
                    ):
                        merged_logs["lora_learning_rate"] = 0.0

        if self._train_loss_component_steps > 0 and ("loss" in merged_logs or "train_loss" in merged_logs):
            component_count = float(self._train_loss_component_steps)
            for key, value in self._train_loss_component_sums.items():
                merged_logs[key] = float(value / component_count)

            merged_logs.update(self._in_batch_interval_metrics())

            self._last_train_loss_component_logs = {
                key: float(merged_logs[key])
                for key in self._get_train_loss_component_log_keys()
                if key in merged_logs and merged_logs[key] is not None
            }
            self._reset_train_loss_component_accumulator()
        elif "train_loss" in merged_logs and self._last_train_loss_component_logs:
            for key, value in self._last_train_loss_component_logs.items():
                merged_logs.setdefault(key, value)

        if self._gradient_monitor_steps > 0 and ("loss" in merged_logs or "train_loss" in merged_logs):
            gradient_count = float(self._gradient_monitor_steps)
            for key, value in self._gradient_monitor_sums.items():
                merged_logs[key] = float(value / gradient_count)
            self._reset_gradient_monitor_accumulator()
        elif "train_loss" in merged_logs and self._last_train_loss_component_logs:
            for key in self._get_gradient_metric_keys():
                if key in self._last_train_loss_component_logs:
                    merged_logs.setdefault(key, self._last_train_loss_component_logs[key])

        if "loss" in merged_logs or "train_loss" in merged_logs:
            self._emit_explicit_train_loss_log(merged_logs)

        super().log(merged_logs, start_time=start_time)

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, train_dataset=None) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)

        return super()._get_train_sampler(train_dataset)

    def _get_ranking_host_model(self) -> Optional["torch.nn.Module"]:
        model = self.accelerator.unwrap_model(self.model)
        stack = [model]
        visited = set()

        while len(stack) > 0:
            current = stack.pop()
            if id(current) in visited:
                continue

            visited.add(id(current))
            ranking_method = getattr(current, "compute_item_ranking_topk_from_token_ids", None)
            if callable(ranking_method):
                # PEFT forwards attribute reads, but writes stay on the wrapper.
                # Controller flags must reach the module implementing generate().
                owner = getattr(ranking_method, "__self__", current)
                if isinstance(owner, torch.nn.Module):
                    return owner

            for attr in ("model", "base_model", "module"):
                child = getattr(current, attr, None)
                if isinstance(child, torch.nn.Module):
                    stack.append(child)

        return None

    def _reset_interleave_diagnostics(self) -> None:
        return

    def _get_latest_train_recommendation_debug(self, reset: bool = False) -> Dict[str, Dict[str, Any]]:
        host_model = self._get_ranking_host_model()
        if host_model is None or not hasattr(host_model, "get_latest_train_recommendation_debug"):
            return {}

        return host_model.get_latest_train_recommendation_debug(reset=reset)

    def _is_eval_query_hidden_debug_enabled(self) -> bool:
        return str(os.environ.get("SAVE_EVAL_QUERY_HIDDEN_DEBUG", "")).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    @staticmethod
    def _add_token_id_values(token_ids: set, value: Any) -> None:
        if value is None:
            return

        if isinstance(value, (list, tuple, set)):
            for item in value:
                CustomSeq2SeqTrainer._add_token_id_values(token_ids, item)
            return

        if torch.is_tensor(value):
            if value.numel() == 0:
                return
            if value.numel() == 1:
                CustomSeq2SeqTrainer._add_token_id_values(token_ids, int(value.item()))
                return
            for item in value.detach().cpu().reshape(-1).tolist():
                CustomSeq2SeqTrainer._add_token_id_values(token_ids, item)
            return

        try:
            token_ids.add(int(value))
        except (TypeError, ValueError):
            return

    def _get_query_stop_token_ids(self) -> set:
        stop_token_ids = set()
        tokenizer = self.processing_class
        self._add_token_id_values(stop_token_ids, getattr(tokenizer, "eos_token_id", None))
        generation_config = getattr(self.model, "generation_config", None)
        model_config = getattr(self.model, "config", None)
        self._add_token_id_values(stop_token_ids, getattr(generation_config, "eos_token_id", None))
        self._add_token_id_values(stop_token_ids, getattr(model_config, "eos_token_id", None))

        return stop_token_ids

    def _get_align_pad_token_id(self) -> Optional[int]:
        tokenizer = self.processing_class
        align_pad_token = "<|align_pad|>"
        get_added_vocab = getattr(tokenizer, "get_added_vocab", None)
        if callable(get_added_vocab):
            token_id = get_added_vocab().get(align_pad_token)
            if token_id is not None:
                return int(token_id)

        convert_tokens_to_ids = getattr(tokenizer, "convert_tokens_to_ids", None)
        convert_ids_to_tokens = getattr(tokenizer, "convert_ids_to_tokens", None)
        if not callable(convert_tokens_to_ids) or not callable(convert_ids_to_tokens):
            return None

        token_id = convert_tokens_to_ids(align_pad_token)
        if token_id is None or convert_ids_to_tokens(int(token_id)) != align_pad_token:
            return None

        return int(token_id)

    @staticmethod
    def _ensure_semantic_collab_replay_placeholders(text: str, semantic_count: int = 5, collab_count: int = 5) -> str:
        """Normalize full-replay response text to the interleave-only item/user placeholder layout."""
        item_count = int(semantic_count)
        user_count = int(collab_count)
        text = re.sub(r"<semantic_embs>.*?</semantic_embs>\s*", "", text, flags=re.DOTALL)
        text = re.sub(r"<collab_embs>.*?</collab_embs>\s*", "", text, flags=re.DOTALL)
        text = text.replace("<|semantic_emb|>", "").replace("<|collab_emb|>", "")
        def strip_payloads(section: str) -> str:
            for wrapper, token in (("item_emb", "<|item_emb|>"), ("neighbor_emb", "<|user_emb|>")):
                section = re.sub(rf"<{wrapper}>.*?</{wrapper}>", "", section, flags=re.DOTALL)
                section = section.replace(token, "").replace(f"<{wrapper}>", "").replace(f"</{wrapper}>", "")
            return section

        def section_bounds(payload_text: str, step: int) -> Optional[Tuple[int, int]]:
            marker_matches = list(
                re.finditer(
                    rf"Step\s*{int(step)}(?:\s*\([^\r\n]*\))?\s*:",
                    payload_text,
                    flags=re.IGNORECASE,
                )
            )
            if not marker_matches:
                return None
            # Generated text can restart and emit a second three-step response.
            # Injection parsing and the Step 3 query anchor both use the last
            # occurrence, so replay normalization must select the same block.
            marker_match = marker_matches[-1]
            end_candidates = []
            separator_position = payload_text.find("###", marker_match.end())
            if separator_position >= 0:
                end_candidates.append(separator_position)
            next_match = re.search(
                rf"Step\s*{int(step) + 1}(?:\s*\([^\r\n]*\))?\s*:",
                payload_text[marker_match.end() :],
                flags=re.IGNORECASE,
            )
            if next_match is not None:
                end_candidates.append(marker_match.end() + next_match.start())
            section_end = min(end_candidates) if end_candidates else len(payload_text)
            return marker_match.start(), section_end

        def normalize_section(
            section: str,
            step: int,
            wrapper_open: str,
            token: str,
            wrapper_close: str,
            max_count: int,
        ) -> str:
            owner_marker = f"__LLAMAFACTORY_INTERLEAVE_OWNER_STEP_{step}__"
            owned_pair_pattern = re.compile(
                r"(?P<item><item_name>(?:(?!</item_name>).)*</item_name>"
                r"(?:\s*<item_id>\s*\d+\s*</item_id>)?)\s*"
                + re.escape(wrapper_open)
                + r".*?"
                + re.escape(wrapper_close),
                flags=re.DOTALL,
            )
            section, preserved_owner_count = owned_pair_pattern.subn(
                lambda match: match.group("item") + owner_marker,
                section,
            )
            section = strip_payloads(section)
            no_miss = CustomSeq2SeqTrainer._eval_no_miss_enabled()
            id_first_sep = r"(?:#\s*|\s*)" if no_miss else r"#\s*"
            item_pattern = re.compile(
                rf"<item_name>\s*(?:(?P<id_first>\d+)\s*{id_first_sep}"
                r"(?P<name_first>(?:(?!</item_name>).)*)|"
                r"(?P<name_only>(?:(?!</item_name>).)*))\s*</item_name>"
                r"(?:\s*<item_id>\s*(?P<id_after>\d+)\s*</item_id>)?",
                flags=re.DOTALL,
            )
            replaced = 0

            def replace_item(match: re.Match) -> str:
                nonlocal replaced
                original = match.group(0)
                if replaced >= max_count:
                    return original
                has_preserved_owner = section.startswith(owner_marker, match.end())
                is_step2_owner = (
                    step == 2
                    and re.search(
                        r"(?:^|[\r\n]|<\|neighbour\|>|Step\s*2(?:\s*\([^\r\n]*\))?\s*:)"
                        r"\s*For\s*$",
                        section[: match.start()],
                        flags=re.IGNORECASE,
                    )
                    is not None
                )
                should_inject = has_preserved_owner or is_step2_owner or (step == 1 and preserved_owner_count == 0)
                if not should_inject:
                    return original
                if match.group("id_first") is not None:
                    item_id = match.group("id_first")
                    item_name = match.group("name_first") or ""
                    if no_miss and not item_name.strip() and "#" not in original:
                        replaced += 1
                        return f"{original}{wrapper_open}{token}{wrapper_close}"
                elif match.group("id_after") is not None:
                    item_id = match.group("id_after")
                    item_name = match.group("name_only") or ""
                elif re.fullmatch(r"\s*\d+\s*", match.group("name_only") or ""):
                    # Decode already accepts ID-only wrappers. Keep their text
                    # unchanged so replay sees the same item-name tokens.
                    replaced += 1
                    return f"{original}{wrapper_open}{token}{wrapper_close}"
                else:
                    return original
                item_name = re.sub(r"\s+", " ", item_name).strip()
                replaced += 1
                return f"<item_name>{item_id}#{item_name}</item_name>{wrapper_open}{token}{wrapper_close}"

            section = item_pattern.sub(replace_item, section)
            return section.replace(owner_marker, "")

        # Preserve ownership inside active sections before removing stale
        # wrappers outside them (restarted responses / early separators).
        sections = []
        for step, wrapper, token, count in (
            (1, "item_emb", "<|item_emb|>", item_count),
            (2, "neighbor_emb", "<|user_emb|>", user_count),
        ):
            bounds = section_bounds(text, step)
            if bounds is not None:
                sections.append((*bounds, step, wrapper, token, count))
        parts = []
        cursor = 0
        for start, end, step, wrapper, token, count in sorted(sections):
            parts.append(strip_payloads(text[cursor:start]))
            parts.append(normalize_section(text[start:end], step, f"<{wrapper}>", token, f"</{wrapper}>", count))
            cursor = end
        parts.append(strip_payloads(text[cursor:]))
        return "".join(parts)

    @staticmethod
    def _strip_interleave_replay_placeholders(text: str) -> str:
        """Remove all item/user wrapper payloads for a true no-injection replay."""
        return strip_response_wrappers(text)

    @staticmethod
    def _ensure_step3_query_replay_placeholder(text: str) -> str:
        """Place the Step 3 query wrapper immediately after the heading and before the predicted item."""
        step3_matches = list(
            re.finditer(r"Step\s*3(?:\s*\([^\r\n]*\))?\s*:", text, flags=re.IGNORECASE)
        )
        if not step3_matches:
            return text

        query_wrapper = "<item_emb><|item_emb|></item_emb>"
        section_start = int(step3_matches[-1].end())
        prefix = text[:section_start]
        section = text[section_start:]
        section = re.sub(
            rf"\s*{re.escape(query_wrapper)}\s*",
            "\n",
            section,
        ).lstrip()
        return f"{prefix}\n{query_wrapper}\n{section}"

    def _prepare_response_for_full_replay(
        self, host_model: "torch.nn.Module", response_token_ids: List[int]
    ) -> Tuple[List[int], Optional[int], Optional[str]]:
        self._last_prepare_recovery_tag = None
        if len(response_token_ids) == 0:
            return [], None, "empty_generation"

        anchor_mode = str(
            getattr(
                host_model,
                "recommendation_query_anchor",
                getattr(self.finetuning_args, "recommendation_query_anchor", "eos"),
            )
        ).lower()
        if anchor_mode == "step3_item_name_end":
            tokenizer = self.processing_class
            align_pad_token_id = self._get_align_pad_token_id()
            anchor_source_token_ids = response_token_ids
            if align_pad_token_id is not None:
                anchor_source_token_ids = [
                    int(token_id)
                    for token_id in response_token_ids
                    if int(token_id) != int(align_pad_token_id)
                ]

            try:
                response_text = tokenizer.decode(
                    anchor_source_token_ids,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            except TypeError:
                response_text = tokenizer.decode(anchor_source_token_ids, skip_special_tokens=False)

            step3_positions = [
                int(match.start())
                for match in re.finditer(r"Step\s*3\b", response_text, flags=re.IGNORECASE)
            ]

            if len(step3_positions) == 0:
                return response_token_ids, None, "step3_marker_not_found"

            item_name_marker = "<item_name>"
            item_name_position = -1
            for step3_position in reversed(step3_positions):
                item_name_position = response_text.find(
                    item_name_marker,
                    step3_position,
                )
                if item_name_position >= 0:
                    break

            if item_name_position < 0:
                if not self._eval_no_miss_enabled():
                    return response_token_ids, None, "step3_item_name_anchor_not_found"
                header_matches = list(
                    re.finditer(r"Step\s*3(?:\s*\([^\r\n]*\))?\s*:", response_text, flags=re.IGNORECASE)
                )
                if not header_matches:
                    header_matches = list(
                        re.finditer(r"Step\s*3\b[^\r\n]*", response_text, flags=re.IGNORECASE)
                    )
                anchor_header_end = (
                    int(header_matches[-1].end()) if header_matches else int(step3_positions[-1]) + len("Step 3")
                )
                replay_response_text = response_text[:anchor_header_end].rstrip() + "\n" + item_name_marker
                self._last_prepare_recovery_tag = "tier2_step3_header_anchored"
            else:
                anchor_text_end = item_name_position + len(item_name_marker)
                replay_response_text = response_text[:anchor_text_end]
            if self._generated_replay_graph_injection_enabled(host_model):
                top_k = max(1, int(getattr(host_model, "semantic_injection_top_k", 5)))
                replay_response_text = self._ensure_semantic_collab_replay_placeholders(
                    replay_response_text,
                    semantic_count=top_k if bool(getattr(host_model, "enable_item_token_injection", True)) else 0,
                    collab_count=top_k if bool(getattr(host_model, "enable_user_token_injection", True)) else 0,
                )
            else:
                replay_response_text = self._strip_interleave_replay_placeholders(replay_response_text)
            replay_response_token_ids = [
                int(token_id)
                for token_id in tokenizer.encode(
                    replay_response_text,
                    add_special_tokens=False,
                )
            ]
            if len(replay_response_token_ids) == 0:
                return response_token_ids, None, "query_anchor_retokenize_empty"

            return replay_response_token_ids, len(replay_response_token_ids) - 1, None

        if anchor_mode == "step3_item_emb":
            tokenizer = self.processing_class
            try:
                response_text = tokenizer.decode(
                    response_token_ids,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            except TypeError:
                response_text = tokenizer.decode(response_token_ids, skip_special_tokens=False)

            normalized_response_text = self._ensure_step3_query_replay_placeholder(response_text)
            if normalized_response_text != response_text:
                response_token_ids = [
                    int(token_id)
                    for token_id in tokenizer.encode(
                        normalized_response_text,
                        add_special_tokens=False,
                    )
                ]

        find_anchor = getattr(host_model, "find_recommendation_query_anchor", None)
        if not callable(find_anchor):
            return response_token_ids, None, "query_anchor_locator_missing"

        query_anchor_index, failure_reason = find_anchor(response_token_ids)
        if query_anchor_index is None:
            return response_token_ids, None, str(failure_reason or "query_anchor_not_found")

        replay_response_token_ids = response_token_ids[: int(query_anchor_index) + 1]
        return replay_response_token_ids, int(query_anchor_index), None

    def _infer_model_device(self, model: "torch.nn.Module") -> torch.device:
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _regenerate_single_eval_response(
        self,
        host_model: "torch.nn.Module",
        dataset: "Dataset",
        row_idx: int,
        prompt_token_ids: List[int],
        pad_token_id: int,
        align_pad_token_id: Optional[int],
        temperature: float,
        seed: int,
    ) -> List[int]:
        from .paired_replay import ReplayRNG

        gen_model = getattr(self, "model_wrapped", None) or self.model
        model_device = self._infer_model_device(host_model)
        was_training = bool(gen_model.training)
        gen_model.eval()
        single_input_ids = torch.tensor(prompt_token_ids, dtype=torch.long, device=model_device).unsqueeze(0)
        single_attention_mask = torch.ones_like(single_input_ids)
        if align_pad_token_id is not None:
            single_attention_mask.masked_fill_(single_input_ids == int(align_pad_token_id), 0)
        gen_inputs: Dict[str, Any] = {
            "input_ids": single_input_ids,
            "attention_mask": single_attention_mask,
        }
        user_id_val = self._get_dataset_row_value(dataset, row_idx, "user_id", None)
        if user_id_val is not None:
            try:
                gen_inputs["user_id"] = torch.tensor([int(user_id_val)], dtype=torch.long, device=model_device)
            except (TypeError, ValueError):
                pass

        gen_kwargs = dict(getattr(self, "_active_prediction_gen_kwargs", {}) or {})
        gen_kwargs.pop("num_beams", None)
        if "max_length" in gen_kwargs and gen_kwargs["max_length"] is None:
            gen_kwargs.pop("max_length")
        max_new_tokens = int(
            gen_kwargs.get("max_new_tokens")
            or getattr(self.args, "generation_max_length", None)
            or getattr(self.model.generation_config, "max_new_tokens", None)
            or 2048
        )
        gen_kwargs.update(
            {
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": 0.9,
                "repetition_penalty": 1.05,
                "num_beams": 1,
            }
        )
        rng = ReplayRNG()
        try:
            with rng.replay(), torch.no_grad(), self.compute_loss_context_manager():
                torch.manual_seed(int(seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seed))
                generated_tokens = gen_model.generate(**gen_inputs, **gen_kwargs)
        finally:
            self._clear_interleave_generation_state(gen_model)
            if was_training:
                gen_model.train()

        prompt_len = int(single_input_ids.shape[-1])
        return [
            int(tok)
            for tok in generated_tokens[0, prompt_len:].detach().cpu().tolist()
            if int(tok) != int(pad_token_id)
        ]

    def _apply_deterministic_no_miss_fallback(
        self,
        host_model: "torch.nn.Module",
        response_token_ids: List[int],
        *,
        alignment_failure: Optional[str],
        tokenizer: Any,
        pad_token_id: int,
        align_pad_token_id: Optional[int],
    ) -> Tuple[List[int], int, bool]:
        filtered_ids = [
            int(t)
            for t in response_token_ids
            if int(t) != int(pad_token_id)
            and (align_pad_token_id is None or int(t) != int(align_pad_token_id))
        ]
        try:
            text = tokenizer.decode(filtered_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except TypeError:
            text = tokenizer.decode(filtered_ids, skip_special_tokens=False)

        eos_tok = getattr(tokenizer, "eos_token", None)
        if eos_tok:
            text = text.replace(eos_tok, "").strip()
        text = text.replace("<|endoftext|>", "").strip()

        strict_alignment = alignment_failure is None
        if alignment_failure is not None:
            text = strip_response_wrappers(text)

        step3_headers = list(re.finditer(r"Step\s*3(?:\s*\([^\r\n]*\))?\s*:", text, flags=re.IGNORECASE))
        if not step3_headers:
            step3_headers = list(re.finditer(r"Step\s*3\b[^\r\n]*", text, flags=re.IGNORECASE))
        if step3_headers:
            replay_text = text[: int(step3_headers[-1].end())].rstrip() + "\n<item_name>"
        else:
            # Trim incomplete HTML/wrapper tag if truncated at max_new_tokens.
            text = re.sub(r"<[^>]*$", "", text).rstrip()
            replay_text = (text + "\n" if text else "") + "Step 3 (Next Item Prediction):\n<item_name>"

        if strict_alignment and self._generated_replay_graph_injection_enabled(host_model):
            top_k = max(1, int(getattr(host_model, "semantic_injection_top_k", 5)))
            replay_text = self._ensure_semantic_collab_replay_placeholders(
                replay_text,
                semantic_count=top_k if bool(getattr(host_model, "enable_item_token_injection", True)) else 0,
                collab_count=top_k if bool(getattr(host_model, "enable_user_token_injection", True)) else 0,
            )
        else:
            replay_text = self._strip_interleave_replay_placeholders(replay_text)

        replay_ids = [int(t) for t in tokenizer.encode(replay_text, add_special_tokens=False)]
        if not replay_ids:
            replay_ids = [int(t) for t in tokenizer.encode("Step 3 (Next Item Prediction):\n<item_name>", add_special_tokens=False)]
        return replay_ids, len(replay_ids) - 1, strict_alignment

    def _build_full_replay_eval_query_entries(
        self,
        host_model: "torch.nn.Module",
        dataset: "Dataset",
        response_token_matrix: np.ndarray,
        query_source: str,
    ) -> List[Dict[str, Any]]:
        tokenizer = self.processing_class
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(tokenizer, "eos_token_id", 0)
        pad_token_id = int(pad_token_id if pad_token_id is not None else 0)
        align_pad_token_id = self._get_align_pad_token_id()
        query_source = str(query_source).lower()
        evidence_intervention = str(getattr(
            self.finetuning_args, "recommendation_eval_evidence_intervention", "correct"
        ))
        eval_intervention_kwargs: Dict[str, Any] = {}
        payload_override = getattr(self.finetuning_args, "recommendation_eval_payload_override", None)
        if payload_override is not None:
            eval_intervention_kwargs["interleave_payload_override"] = payload_override
        elif evidence_intervention in {"wrong_step1_item", "wrong_step2_user"}:
            eval_intervention_kwargs["evidence_corruption_seed"] = int(getattr(
                self.finetuning_args, "recommendation_eval_evidence_seed", 42
            ))
            eval_intervention_kwargs["evidence_corruption_kind"] = (
                "item" if evidence_intervention == "wrong_step1_item" else "user"
            )
        use_hidden_cache = self._should_use_eval_query_hidden_cache(host_model, query_source)
        sasrec_gated = bool(getattr(host_model.config, "sasrec_gate", False))
        if sasrec_gated:
            use_hidden_cache = False
        if (getattr(self.finetuning_args, "recommendation_eval_payload_override", None) is not None
                or evidence_intervention != "correct"):
            use_hidden_cache = False
        hidden_cache_requested = bool(getattr(self.finetuning_args, "generated_replay_query_hidden_cache", False))
        hidden_cache_hits = 0
        hidden_cache_misses = 0
        hidden_cache_failures = 0
        hidden_cache_disabled = len(response_token_matrix) if hidden_cache_requested and not use_hidden_cache else 0

        entries: List[Dict[str, Any]] = []
        replay_examples: List[Dict[str, Any]] = []
        usable_response_count = 0

        def attach_intervention_records(outputs: Any, batch_examples: List[Dict[str, Any]]) -> None:
            diagnostics = getattr(outputs, "evidence_diagnostics", None) or {}
            for record in diagnostics.get("records", []):
                local_idx = int(record.get("batch_idx", -1))
                if 0 <= local_idx < len(batch_examples):
                    row_idx = int(batch_examples[local_idx]["row_idx"])
                    entries[row_idx].setdefault("evidence_intervention_records", []).append(record)
            payload_audit = getattr(outputs, "interleave_payload_diagnostics", None) or {}
            for record in payload_audit.get("rows", []):
                local_idx = int(record["batch_idx"])
                if 0 <= local_idx < len(batch_examples):
                    row_idx = int(batch_examples[local_idx]["row_idx"])
                    entries[row_idx]["evidence_payload_diagnostics"] = record

        def intervention_kwargs_for(batch_examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            values = dict(eval_intervention_kwargs)
            if evidence_intervention == "wrong_step1_item":
                values["evidence_corruption_target_item_id"] = torch.tensor(
                    [int(example.get("target_item_id", -1)) for example in batch_examples],
                    dtype=torch.long,
                    device=self._infer_model_device(host_model),
                )
            return values
        no_miss = self._eval_no_miss_enabled() and query_source == "generated"
        using_saved_predictions = bool(getattr(self.finetuning_args, "recommendation_eval_predictions_path", None))
        no_miss_stats = getattr(self, "_eval_no_miss_stats", None)
        if not isinstance(no_miss_stats, dict):
            no_miss_stats = {
                "tier2_step3_header_anchored": 0,
                "tier3_regenerated": 0,
                "tier3_deterministic_fallback": 0,
            }
            self._eval_no_miss_stats = no_miss_stats
        regen_map = getattr(self, "_eval_regenerated_predictions", None)
        if not isinstance(regen_map, dict):
            regen_map = {}
            self._eval_regenerated_predictions = regen_map

        for idx in range(len(response_token_matrix)):
            prompt_token_ids = [
                int(token_id)
                for token_id in self._get_dataset_row_value(dataset, idx, "input_ids", []) or []
            ]
            if query_source == "teacher_forced_label":
                response_token_ids = self._extract_label_response_token_ids(response_token_matrix[idx], pad_token_id)
            else:
                response_token_ids = self._extract_generated_response_token_ids(response_token_matrix[idx], pad_token_id)
            if len(response_token_ids) > 0:
                usable_response_count += 1
            replay_response_token_ids, query_response_index, failure_reason = self._prepare_response_for_full_replay(
                host_model, response_token_ids
            )
            recovery_tag = getattr(self, "_last_prepare_recovery_tag", None)
            strict_alignment = True
            alignment_failure = None
            if failure_reason is None and len(prompt_token_ids) > 0 and query_response_index is not None:
                alignment_failure = self._validate_generated_replay_interleave_alignment(
                    host_model, prompt_token_ids + replay_response_token_ids, len(prompt_token_ids)
                )

            if no_miss and len(prompt_token_ids) > 0 and (
                failure_reason is not None or query_response_index is None or alignment_failure is not None
            ):
                recovered_by_regen = False
                if not using_saved_predictions:
                    for attempt, temp in enumerate((0.4, 0.6), start=1):
                        try:
                            retry_ids = self._regenerate_single_eval_response(
                                host_model,
                                dataset,
                                idx,
                                prompt_token_ids,
                                pad_token_id,
                                align_pad_token_id,
                                temperature=temp,
                                seed=42 + idx * 17 + attempt,
                            )
                        except Exception as regen_exc:
                            logger.warning_rank0(
                                f"Tier-3a regenerate failed at row {idx} attempt {attempt}: {regen_exc}"
                            )
                            continue
                        r_replay_ids, r_qidx, r_fail = self._prepare_response_for_full_replay(host_model, retry_ids)
                        r_align = None
                        if r_fail is None and r_qidx is not None:
                            r_align = self._validate_generated_replay_interleave_alignment(
                                host_model, prompt_token_ids + r_replay_ids, len(prompt_token_ids)
                            )
                        if r_fail is None and r_qidx is not None and r_align is None:
                            response_token_ids = retry_ids
                            replay_response_token_ids = r_replay_ids
                            query_response_index = r_qidx
                            failure_reason = None
                            alignment_failure = None
                            recovery_tag = "tier3_regenerated"
                            regen_map[int(idx)] = list(response_token_ids)
                            recovered_by_regen = True
                            break

                if not recovered_by_regen:
                    replay_response_token_ids, query_response_index, strict_alignment = (
                        self._apply_deterministic_no_miss_fallback(
                            host_model,
                            response_token_ids,
                            alignment_failure=alignment_failure,
                            tokenizer=tokenizer,
                            pad_token_id=pad_token_id,
                            align_pad_token_id=align_pad_token_id,
                        )
                    )
                    if strict_alignment and self._validate_generated_replay_interleave_alignment(
                        host_model, prompt_token_ids + replay_response_token_ids, len(prompt_token_ids)
                    ) is not None:
                        replay_response_token_ids, query_response_index, strict_alignment = (
                            self._apply_deterministic_no_miss_fallback(
                                host_model,
                                response_token_ids,
                                alignment_failure="force_strip_wrappers",
                                tokenizer=tokenizer,
                                pad_token_id=pad_token_id,
                                align_pad_token_id=align_pad_token_id,
                            )
                        )
                    failure_reason = None
                    alignment_failure = None
                    recovery_tag = "tier3_deterministic_fallback"

            if recovery_tag and failure_reason is None and alignment_failure is None and query_response_index is not None:
                no_miss_stats[recovery_tag] = int(no_miss_stats.get(recovery_tag, 0)) + 1

            entry: Dict[str, Any] = {
                "response_token_ids": response_token_ids,
                "eval_query_hidden_state": None,
                "failure_reason": failure_reason,
                "query_source": query_source,
            }
            if evidence_intervention in {"none", "step1_only", "step2_only"}:
                entry["interleave_sequence_audit"] = {
                    "disabled_kinds": list(disabled_injection_kinds(host_model, model=True)),
                    "replay_response_token_ids": replay_response_token_ids,
                    "replay_response_text": tokenizer.decode(replay_response_token_ids, skip_special_tokens=False),
                    "query_response_position": query_response_index,
                    "payload_override": None,
                }
            entries.append(entry)

            if failure_reason is not None:
                continue

            if len(prompt_token_ids) == 0:
                entry["failure_reason"] = "empty_prompt"
                continue

            if query_response_index is None:
                entry["failure_reason"] = "no_non_stop_generation"
                continue

            if strict_alignment and alignment_failure is None:
                alignment_failure = self._validate_generated_replay_interleave_alignment(
                    host_model, prompt_token_ids + replay_response_token_ids, len(prompt_token_ids)
                )
            if alignment_failure is not None:
                entry["failure_reason"] = f"interleave_alignment:{alignment_failure}"
                logger.warning_rank0(
                    f"Full-replay injection alignment failed for row {idx}: {alignment_failure}"
                )
                continue

            if self.finetuning_args.replay_query_token:
                from ...model.recommendation.query_readout import append_query_readout, expand_evidence_tokens
                if query_source != "generated" or host_model._get_gnn_injection_mode() != "direct":
                    raise ValueError("Dedicated Query evaluation requires generated responses and direct injection")
                _eval_arch = getattr(host_model.config, "collab_proj_arch", "legacy")
                _eval_mult = 8 if _eval_arch == "linear_ln_rms_8tok" else (4 if _eval_arch in ("linear_ln_rms_4tok", "linear_ln_rms_1tok_repeat4_gated") else 1)
                if _eval_mult > 1:
                    if hasattr(host_model, "_ensure_special_token_ids"):
                        host_model._ensure_special_token_ids()
                    ev_ids = [getattr(host_model, "item_emb_id", None), getattr(host_model, "user_emb_id", None)]
                    if not all(x is not None for x in ev_ids):
                        raise RuntimeError(f"Special token IDs unresolved before multi-token eval expansion: {ev_ids}")
                    replay_response_token_ids, query_response_index = expand_evidence_tokens(
                        replay_response_token_ids, query_response_index, 0, ev_ids, repeat=_eval_mult,
                    )
                replay_response_token_ids, query_response_index = append_query_readout(
                    replay_response_token_ids, query_response_index, 0, host_model.config.replay_query_token_id,
                )
                entry["interleave_sequence_audit"] = dict(
                    query_response_position=query_response_index,
                    query_token_id=host_model.config.replay_query_token_id,
                    replay_response_token_ids=replay_response_token_ids,
                )
            full_input_ids = prompt_token_ids + replay_response_token_ids
            selected_position = len(prompt_token_ids) + int(query_response_index)
            if selected_position < 0 or selected_position >= len(full_input_ids):
                entry["failure_reason"] = "selected_position_out_of_range"
                continue

            user_id_value = self._get_dataset_row_value(dataset, idx, "user_id", -1)
            try:
                user_id = int(user_id_value) if user_id_value is not None else -1
            except (TypeError, ValueError):
                user_id = -1
            target_item_value = self._get_dataset_row_value(dataset, idx, "target_item_id", -1)
            try:
                target_item_id = int(target_item_value) if target_item_value is not None else -1
            except (TypeError, ValueError):
                target_item_id = -1

            cache_key = None
            if use_hidden_cache:
                cache_key = self._eval_query_hidden_cache_key(
                    prompt_token_ids,
                    response_token_ids,
                    user_id,
                    query_source,
                )
                cached_payload = self._eval_query_hidden_cache.get(cache_key)
                if cached_payload is not None:
                    cached_hidden_state = cached_payload.get("eval_query_hidden_state")
                    if torch.is_tensor(cached_hidden_state):
                        hidden_cache_hits += 1
                        entry["eval_query_hidden_state"] = cached_hidden_state
                        entry["failure_reason"] = None
                        continue

                    hidden_cache_failures += 1
                hidden_cache_misses += 1

            replay_examples.append(
                {
                    "row_idx": int(idx),
                    "input_ids": full_input_ids,
                    "selected_position": int(selected_position),
                    "interleave_response_start_position": int(len(prompt_token_ids)),
                    "user_id": int(user_id),
                    "target_item_id": int(target_item_id),
                    "cache_key": cache_key,
                    "strict_interleave_response_alignment": bool(strict_alignment),
                }
            )

        if query_source == "teacher_forced_label" and usable_response_count == 0:
            raise ValueError(
                "`recommendation_eval_query_source=teacher_forced_label` requires eval labels with assistant answer "
                "tokens, but no usable label response tokens were found. Use `ml1m_loo_train_interleave` for this "
                "diagnostic or switch back to `generated`."
            )

        if len(replay_examples) == 0:
            self._last_eval_query_hidden_cache_metrics = {
                "query_hidden_cache_hit_count": float(hidden_cache_hits),
                "query_hidden_cache_miss_count": float(hidden_cache_misses),
                "query_hidden_cache_disabled_count": float(hidden_cache_disabled),
                "query_hidden_cache_failure_count": float(hidden_cache_failures),
            }
            return entries

        replay_batch_size = int(
            os.environ.get(
                "RECOMMENDATION_EVAL_REPLAY_BATCH_SIZE",
                max(1, int(getattr(self.args, "per_device_eval_batch_size", 1) or 1)),
            )
        )
        replay_batch_size = max(1, replay_batch_size)
        model_device = self._infer_model_device(host_model)
        was_training = bool(host_model.training)
        host_model.eval()

        def _retry_replay_rows_individually(batch_examples: List[Dict[str, Any]], batch_error: Exception) -> None:
            """Keep valid rows when one batched replay forward fails."""
            nonlocal hidden_cache_failures
            logger.warning_rank0(
                "Full-replay batch failed; retrying rows individually. "
                f"batch_size={len(batch_examples)}, "
                f"error={type(batch_error).__name__}: {batch_error}"
            )
            for example in batch_examples:
                entry = entries[int(example["row_idx"])]
                try:
                    token_ids = [int(token_id) for token_id in example["input_ids"]]
                    single_input_ids = torch.tensor(
                        token_ids,
                        dtype=torch.long,
                        device=model_device,
                    ).unsqueeze(0)
                    single_attention_mask = torch.ones_like(single_input_ids)
                    if align_pad_token_id is not None:
                        single_attention_mask.masked_fill_(
                            single_input_ids == align_pad_token_id,
                            0,
                        )
                    single_outputs = host_model(
                        **intervention_kwargs_for([example]),
                        **({"sasrec_eval_positions": torch.tensor([example["selected_position"]],
                                                                  device=model_device)} if sasrec_gated else {}),
                        input_ids=single_input_ids,
                        attention_mask=single_attention_mask,
                        user_id=torch.tensor(
                            [int(example["user_id"])],
                            dtype=torch.long,
                            device=model_device,
                        ),
                        interleave_response_start_positions=torch.tensor(
                            [int(example["interleave_response_start_position"])],
                            dtype=torch.long,
                            device=model_device,
                        ),
                        output_hidden_states=False,
                        use_cache=False,
                        return_dict=True,
                        logits_to_keep=1,
                        strict_interleave_response_alignment=bool(
                            example.get("strict_interleave_response_alignment", True)
                        ),
                    )
                    attach_intervention_records(single_outputs, [example])
                    single_hidden_state = getattr(single_outputs, "last_hidden_state", None)
                    if not torch.is_tensor(single_hidden_state) or single_hidden_state.ndim != 3:
                        raise RuntimeError("full_replay_hidden_missing")
                    selected_position = min(
                        max(int(example["selected_position"]), 0),
                        int(single_hidden_state.shape[1]) - 1,
                    )
                    query_hidden_state = single_hidden_state[0, selected_position, :].detach().cpu()
                    entry["eval_query_hidden_state"] = query_hidden_state
                    if sasrec_gated:
                        entry["sasrec_rank_query"] = single_outputs.sasrec_rank_queries[0].detach().cpu()
                    entry["failure_reason"] = None
                    cache_key = example.get("cache_key")
                    if use_hidden_cache and cache_key is not None:
                        self._eval_query_hidden_cache[cache_key] = {
                            "eval_query_hidden_state": query_hidden_state,
                        }
                except Exception as row_exc:
                    entry["failure_reason"] = (
                        f"full_replay_forward_error:{type(row_exc).__name__}"
                    )
                    entry["failure_detail"] = str(row_exc)
                    if use_hidden_cache:
                        hidden_cache_failures += 1
                    logger.warning_rank0(
                        "Full-replay query failed for one sample; continuing evaluation. "
                        f"row_idx={example['row_idx']}, error={type(row_exc).__name__}: {row_exc}"
                    )

        try:
            with torch.no_grad():
                for batch_start in range(0, len(replay_examples), replay_batch_size):
                    batch_examples = replay_examples[batch_start : batch_start + replay_batch_size]
                    max_length = max(len(example["input_ids"]) for example in batch_examples)
                    replay_input_ids = torch.full(
                        (len(batch_examples), max_length),
                        pad_token_id,
                        dtype=torch.long,
                        device=model_device,
                    )
                    replay_attention_mask = torch.zeros(
                        (len(batch_examples), max_length),
                        dtype=torch.long,
                        device=model_device,
                    )
                    selected_positions = []
                    response_start_positions = []
                    user_ids = []
                    for row_idx, example in enumerate(batch_examples):
                        token_ids = example["input_ids"]
                        token_tensor = torch.tensor(token_ids, dtype=torch.long, device=model_device)
                        replay_input_ids[row_idx, : len(token_ids)] = token_tensor
                        token_attention_mask = torch.ones_like(token_tensor, dtype=replay_attention_mask.dtype)
                        if align_pad_token_id is not None:
                            token_attention_mask.masked_fill_(token_tensor == align_pad_token_id, 0)
                        replay_attention_mask[row_idx, : len(token_ids)] = token_attention_mask
                        selected_positions.append(int(example["selected_position"]))
                        response_start_positions.append(int(example["interleave_response_start_position"]))
                        user_ids.append(int(example["user_id"]))

                    if not all(example.get("strict_interleave_response_alignment", True) for example in batch_examples):
                        _retry_replay_rows_individually(batch_examples, RuntimeError("no_miss_mixed_strict_alignment"))
                        continue
                    try:
                        replay_outputs = host_model(
                            **intervention_kwargs_for(batch_examples),
                            **({"sasrec_eval_positions": torch.tensor(selected_positions, device=model_device)}
                               if sasrec_gated else {}),
                            input_ids=replay_input_ids,
                            attention_mask=replay_attention_mask,
                            user_id=torch.tensor(user_ids, dtype=torch.long, device=model_device),
                            interleave_response_start_positions=torch.tensor(
                                response_start_positions,
                                dtype=torch.long,
                                device=model_device,
                            ),
                            output_hidden_states=False,
                            use_cache=False,
                            return_dict=True,
                            logits_to_keep=1,
                            # Validate actual wrapper/ID counts, not a fixed five.
                            # Failures retry per row and cannot invalidate peers.
                            strict_interleave_response_alignment=True,
                        )
                        attach_intervention_records(replay_outputs, batch_examples)
                    except Exception as batch_exc:
                        _retry_replay_rows_individually(batch_examples, batch_exc)
                        continue
                    last_hidden_state = getattr(replay_outputs, "last_hidden_state", None)
                    if not torch.is_tensor(last_hidden_state) or last_hidden_state.ndim != 3:
                        for example in batch_examples:
                            entries[int(example["row_idx"])]["failure_reason"] = "full_replay_hidden_missing"
                            if use_hidden_cache:
                                hidden_cache_failures += 1
                        continue

                    selected_position_tensor = torch.tensor(
                        selected_positions,
                        dtype=torch.long,
                        device=last_hidden_state.device,
                    ).clamp(min=0, max=last_hidden_state.shape[1] - 1)
                    batch_indices = torch.arange(
                        len(batch_examples),
                        dtype=torch.long,
                        device=last_hidden_state.device,
                    )
                    query_hidden_states = last_hidden_state[batch_indices, selected_position_tensor, :].detach().cpu()
                    for row_idx, example in enumerate(batch_examples):
                        entry = entries[int(example["row_idx"])]
                        query_hidden_state = query_hidden_states[row_idx]
                        entry["eval_query_hidden_state"] = query_hidden_state
                        if sasrec_gated:
                            entry["sasrec_rank_query"] = replay_outputs.sasrec_rank_queries[row_idx].detach().cpu()
                        entry["failure_reason"] = None
                        cache_key = example.get("cache_key")
                        if use_hidden_cache and cache_key is not None:
                            self._eval_query_hidden_cache[cache_key] = {
                                "eval_query_hidden_state": query_hidden_state,
                            }
        finally:
            if was_training:
                host_model.train()

        self._last_eval_query_hidden_cache_metrics = {
            "query_hidden_cache_hit_count": float(hidden_cache_hits),
            "query_hidden_cache_miss_count": float(hidden_cache_misses),
            "query_hidden_cache_disabled_count": float(hidden_cache_disabled),
            "query_hidden_cache_failure_count": float(hidden_cache_failures),
            "evidence_intervention_replaced_count": float(sum(
                len(entry.get("evidence_intervention_records", [])) for entry in entries
            )),
        }
        return entries

    def _save_eval_query_hidden_debug(
        self, metric_key_prefix: str, entries: List[Dict[str, Any]]
    ) -> None:
        if not self.is_world_process_zero():
            return

        hidden_states: List[torch.Tensor] = []
        row_indices: List[int] = []
        failure_reason_counts: Dict[str, int] = defaultdict(int)
        for row_idx, entry in enumerate(entries):
            hidden_state = entry.get("eval_query_hidden_state") if isinstance(entry, dict) else None
            if not torch.is_tensor(hidden_state):
                failure_reason = entry.get("failure_reason") if isinstance(entry, dict) else None
                failure_reason_counts[str(failure_reason or "unknown")] += 1
                continue

            hidden_states.append(hidden_state.detach().float().cpu().reshape(-1))
            row_indices.append(int(row_idx))

        global_step = int(getattr(self.state, "global_step", 0) or 0)
        output_prefix = os.path.join(
            self.args.output_dir,
            f"eval_query_hidden_debug_{metric_key_prefix}_step{global_step}",
        )
        os.makedirs(self.args.output_dir, exist_ok=True)

        if len(hidden_states) > 0:
            hidden_tensor = torch.stack(hidden_states, dim=0)
        else:
            hidden_tensor = torch.empty((0, 0), dtype=torch.float32)

        query_anchor = str(getattr(self.finetuning_args, "recommendation_query_anchor", "eos")).lower()
        query_hidden_source = f"full_replay_{query_anchor}"

        stats: Dict[str, Any] = {
            "count": int(hidden_tensor.shape[0]),
            "missing_count": int(max(len(entries) - hidden_tensor.shape[0], 0)),
            "failure_reason_counts": dict(sorted(failure_reason_counts.items())),
            "query_hidden_source": query_hidden_source,
            "recommendation_query_anchor": query_anchor,
            "eos_token_ids": sorted(self._get_query_stop_token_ids()),
        }

        def add_scalar_stats(prefix: str, values: torch.Tensor) -> None:
            if values.numel() == 0:
                for name in ("mean", "std", "min", "max", "p50", "p90", "p95", "p99"):
                    stats[f"{prefix}_{name}"] = None
                return

            values = values.float().reshape(-1)
            quantile_values = values
            max_quantile_values = int(os.environ.get("EVAL_QUERY_HIDDEN_DEBUG_MAX_QUANTILE_VALUES", "1000000"))
            if values.numel() > max_quantile_values:
                sample_indices = torch.linspace(
                    0,
                    values.numel() - 1,
                    steps=max_quantile_values,
                    dtype=torch.long,
                )
                quantile_values = values[sample_indices]

            quantiles = torch.quantile(
                quantile_values,
                torch.tensor([0.5, 0.9, 0.95, 0.99], dtype=quantile_values.dtype),
            )
            stats[f"{prefix}_mean"] = float(values.mean().item())
            stats[f"{prefix}_std"] = float(values.std(unbiased=False).item())
            stats[f"{prefix}_min"] = float(values.min().item())
            stats[f"{prefix}_max"] = float(values.max().item())
            stats[f"{prefix}_count"] = int(values.numel())
            stats[f"{prefix}_quantile_count"] = int(quantile_values.numel())
            stats[f"{prefix}_p50"] = float(quantiles[0].item())
            stats[f"{prefix}_p90"] = float(quantiles[1].item())
            stats[f"{prefix}_p95"] = float(quantiles[2].item())
            stats[f"{prefix}_p99"] = float(quantiles[3].item())

        def pairwise_cosine_values(values: torch.Tensor, prefix: str) -> torch.Tensor:
            if values.shape[0] <= 1:
                stats[f"{prefix}_total_count"] = 0
                stats[f"{prefix}_sample_count"] = 0
                return torch.empty(0, dtype=torch.float32)

            normalized_values = torch.nn.functional.normalize(values.float(), p=2, dim=1)
            total_pair_count = int(values.shape[0] * (values.shape[0] - 1) // 2)
            max_pair_count = max(
                1,
                int(os.environ.get("EVAL_QUERY_HIDDEN_DEBUG_MAX_PAIR_VALUES", "1000000")),
            )
            if total_pair_count <= max_pair_count:
                cosine_matrix = normalized_values @ normalized_values.transpose(0, 1)
                pair_rows, pair_cols = torch.triu_indices(values.shape[0], values.shape[0], offset=1)
                pairwise_cosine = cosine_matrix[pair_rows, pair_cols]
            else:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(0)
                pair_rows = torch.randint(values.shape[0], (max_pair_count,), generator=generator)
                pair_cols = torch.randint(values.shape[0] - 1, (max_pair_count,), generator=generator)
                pair_cols = pair_cols + (pair_cols >= pair_rows).to(dtype=pair_cols.dtype)
                pairwise_cosine = (normalized_values[pair_rows] * normalized_values[pair_cols]).sum(dim=-1)

            stats[f"{prefix}_total_count"] = total_pair_count
            stats[f"{prefix}_sample_count"] = int(pairwise_cosine.numel())
            return pairwise_cosine

        def add_effective_rank_stats(prefix: str, values: torch.Tensor) -> None:
            if values.shape[0] <= 1 or values.shape[1] == 0:
                stats[f"{prefix}_effective_rank"] = None
                stats[f"{prefix}_stable_rank"] = None
                stats[f"{prefix}_rank_sample_count"] = int(values.shape[0])
                return

            max_rank_rows = max(
                2,
                int(os.environ.get("EVAL_QUERY_HIDDEN_DEBUG_MAX_RANK_ROWS", "1024")),
            )
            rank_values = values.float()
            if rank_values.shape[0] > max_rank_rows:
                sample_indices = torch.linspace(
                    0,
                    rank_values.shape[0] - 1,
                    steps=max_rank_rows,
                    dtype=torch.long,
                )
                rank_values = rank_values[sample_indices]

            gram_matrix = rank_values @ rank_values.transpose(0, 1)
            eigenvalues = torch.linalg.eigvalsh(gram_matrix).clamp_min_(0.0)
            positive_eigenvalues = eigenvalues[eigenvalues > torch.finfo(eigenvalues.dtype).eps]
            if positive_eigenvalues.numel() == 0:
                effective_rank = 0.0
                stable_rank = 0.0
            else:
                probabilities = positive_eigenvalues / positive_eigenvalues.sum()
                effective_rank = float(torch.exp(-(probabilities * probabilities.log()).sum()).item())
                stable_rank = float((positive_eigenvalues.sum() / positive_eigenvalues.max()).item())

            stats[f"{prefix}_effective_rank"] = effective_rank
            stats[f"{prefix}_stable_rank"] = stable_rank
            stats[f"{prefix}_rank_sample_count"] = int(rank_values.shape[0])

        def add_embedding_stats(
            prefix: str, values: torch.Tensor, legacy_raw_names: bool = False
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if values.numel() == 0:
                add_scalar_stats(f"{prefix}_norm", torch.empty(0, dtype=torch.float32))
                add_scalar_stats(f"{prefix}_pairwise_cos", torch.empty(0, dtype=torch.float32))
                add_scalar_stats(f"{prefix}_centered_pairwise_cos", torch.empty(0, dtype=torch.float32))
                stats[f"{prefix}_mean_norm_over_avg_norm"] = None
                add_effective_rank_stats(f"{prefix}_centered", values)
                return torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.float32)

            values = values.float()
            norms = torch.linalg.vector_norm(values, dim=1)
            add_scalar_stats(f"{prefix}_norm", norms)
            pairwise_cosine = pairwise_cosine_values(values, f"{prefix}_pairwise_cos")
            add_scalar_stats(f"{prefix}_pairwise_cos", pairwise_cosine)

            mean_vector = values.mean(dim=0, keepdim=True)
            mean_norm = torch.linalg.vector_norm(mean_vector)
            stats[f"{prefix}_mean_norm_over_avg_norm"] = float(
                (mean_norm / norms.mean().clamp_min(torch.finfo(norms.dtype).eps)).item()
            )
            mean_direction = torch.nn.functional.normalize(mean_vector, p=2, dim=1)
            cos_to_mean = torch.nn.functional.normalize(values, p=2, dim=1) @ mean_direction.transpose(0, 1)
            add_scalar_stats(f"{prefix}_cos_to_mean_direction", cos_to_mean.reshape(-1))

            centered_values = values - mean_vector
            centered_pairwise_cosine = pairwise_cosine_values(
                centered_values,
                f"{prefix}_centered_pairwise_cos",
            )
            add_scalar_stats(f"{prefix}_centered_pairwise_cos", centered_pairwise_cosine)
            add_effective_rank_stats(f"{prefix}_centered", centered_values)

            if legacy_raw_names:
                for suffix in ("mean", "std", "min", "max", "count", "quantile_count", "p50", "p90", "p95", "p99"):
                    stats[f"hidden_norm_{suffix}"] = stats.get(f"{prefix}_norm_{suffix}")
                    stats[f"pairwise_cos_{suffix}"] = stats.get(f"{prefix}_pairwise_cos_{suffix}")

            return pairwise_cosine, centered_pairwise_cosine

        projected_query_tensor = torch.empty((0, 0), dtype=torch.float32)
        host_model = self._get_ranking_host_model()
        project_fn = getattr(host_model, "_forward_float_module_with_aligned_dtype", None)
        get_query_projection = getattr(host_model, "_get_recommendation_query_projection", None)
        recommendation_query_proj = get_query_projection() if callable(get_query_projection) else None
        if hidden_tensor.numel() > 0 and callable(project_fn) and isinstance(
            recommendation_query_proj, torch.nn.Module
        ):
            projection_batch_size = max(
                1,
                int(os.environ.get("EVAL_QUERY_HIDDEN_DEBUG_PROJ_BATCH_SIZE", "64")),
            )
            projected_chunks: List[torch.Tensor] = []
            with torch.no_grad():
                for hidden_chunk in hidden_tensor.split(projection_batch_size, dim=0):
                    projected_chunk = project_fn(recommendation_query_proj, hidden_chunk)
                    projected_chunks.append(
                        torch.nn.functional.normalize(projected_chunk, p=2, dim=-1).detach().float().cpu()
                    )
            projected_query_tensor = torch.cat(projected_chunks, dim=0)
        elif hidden_tensor.numel() > 0:
            stats["projected_query_failure_reason"] = "recommendation_projection_unavailable"

        raw_pairwise_cosine, raw_centered_pairwise_cosine = add_embedding_stats(
            "raw_hidden",
            hidden_tensor,
            legacy_raw_names=True,
        )
        projected_pairwise_cosine, projected_centered_pairwise_cosine = add_embedding_stats(
            "projected_query",
            projected_query_tensor,
        )
        if raw_pairwise_cosine.shape == projected_pairwise_cosine.shape and raw_pairwise_cosine.numel() > 0:
            add_scalar_stats(
                "projected_minus_raw_pairwise_cos",
                projected_pairwise_cosine - raw_pairwise_cosine,
            )
        if (
            raw_centered_pairwise_cosine.shape == projected_centered_pairwise_cosine.shape
            and raw_centered_pairwise_cosine.numel() > 0
        ):
            add_scalar_stats(
                "projected_minus_raw_centered_pairwise_cos",
                projected_centered_pairwise_cosine - raw_centered_pairwise_cosine,
            )

        torch.save(
            {
                "hidden_states": hidden_tensor,
                "projected_query_states": projected_query_tensor,
                "row_indices": torch.tensor(row_indices, dtype=torch.long),
                "query_hidden_source": query_hidden_source,
                "recommendation_query_anchor": query_anchor,
                "eos_token_ids": sorted(self._get_query_stop_token_ids()),
            },
            f"{output_prefix}.pt",
        )
        with open(f"{output_prefix}.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        logger.info_rank0(
            "Saved eval query hidden debug artifacts to "
            f"{output_prefix}.pt and {output_prefix}.json"
        )

    def _collect_interleave_diagnostics(self, metric_key_prefix: str) -> Dict[str, float]:
        return {}

    def _normalize_prediction_tokens(self, predictions: np.ndarray) -> np.ndarray:
        preds = np.where(
            predictions != IGNORE_INDEX,
            predictions,
            self.processing_class.pad_token_id,
        ).copy()

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        return preds

    def _get_recommendation_eval_query_source(self) -> str:
        query_source = str(getattr(self.finetuning_args, "recommendation_eval_query_source", "generated")).lower()
        if query_source not in {"generated", "teacher_forced_label"}:
            raise ValueError("`recommendation_eval_query_source` must be one of `generated` or `teacher_forced_label`.")
        return query_source

    def _extract_generated_response_token_ids(self, token_row: np.ndarray, pad_token_id: int) -> List[int]:
        return [int(token_id) for token_id in token_row.tolist() if int(token_id) != int(pad_token_id)]

    def _extract_label_response_token_ids(self, token_row: np.ndarray, pad_token_id: int) -> List[int]:
        response_token_ids: List[int] = []
        for token_id in token_row.tolist():
            token_id = int(token_id)
            if token_id == int(IGNORE_INDEX) or token_id == int(pad_token_id):
                continue
            response_token_ids.append(token_id)
        return response_token_ids

    @staticmethod
    def _parse_target_item_id(target_item: Any) -> int:
        if target_item is None:
            return -1

        if isinstance(target_item, (int, np.integer)):
            return int(target_item)

        target_text = str(target_item).strip()
        match = TARGET_ITEM_PATTERN.match(target_text)
        if match:
            return int(match.group(1))

        if target_text.isdigit():
            return int(target_text)

        return -1

    @staticmethod
    def _extract_history_item_ids_from_sequence(sequence: Any) -> List[int]:
        if sequence is None:
            return []

        history_item_ids: List[int] = []
        for match in HISTORY_ITEM_PATTERN.finditer(str(sequence)):
            try:
                history_item_ids.append(int(match.group(1)))
            except (TypeError, ValueError):
                continue

        return history_item_ids

    @staticmethod
    def _compute_ranking_ndcg(topk_item_ids: List[int], positive_item_ids: set, k: int) -> float:
        if k <= 0 or len(positive_item_ids) == 0:
            return 0.0

        dcg = 0.0
        for rank_idx, item_id in enumerate(topk_item_ids[:k]):
            if int(item_id) in positive_item_ids:
                dcg += 1.0 / math.log2(rank_idx + 2.0)

        ideal_hits = min(len(positive_item_ids), k)
        if ideal_hits == 0:
            return 0.0

        idcg = sum(1.0 / math.log2(rank_idx + 2.0) for rank_idx in range(ideal_hits))
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def _compute_ranking_hit(topk_item_ids: List[int], positive_item_ids: set, k: int) -> float:
        if k <= 0 or len(positive_item_ids) == 0:
            return 0.0

        for item_id in topk_item_ids[:k]:
            if int(item_id) in positive_item_ids:
                return 1.0

        return 0.0

    def _should_run_item_ranking_eval(self) -> bool:
        if not bool(getattr(self.args, "predict_with_generate", False)):
            return False

        host_model = self._get_ranking_host_model()
        if host_model is None:
            return False

        return bool(getattr(host_model, "enable_recommendation_eval", False))

    def _get_dataset_row_value(self, dataset: "Dataset", row_idx: int, key: str, default: Any) -> Any:
        if isinstance(dataset, Subset):
            subset_index = dataset.indices[int(row_idx)]
            return self._get_dataset_row_value(dataset.dataset, int(subset_index), key, default)

        try:
            row = dataset[int(row_idx)]
        except Exception:
            return default

        if isinstance(row, dict):
            return row.get(key, default)

        return default

    def _build_item_ranking_prediction_artifacts(
        self, dataset: "Dataset", predict_results: "PredictionOutput", metric_key_prefix: str
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        host_model = self._get_ranking_host_model()
        if host_model is None or not bool(getattr(host_model, "enable_recommendation_eval", False)):
            return [], {}

        if not self.is_world_process_zero():
            return [], {}

        normalized_preds = self._normalize_prediction_tokens(predict_results.predictions)
        query_source = self._get_recommendation_eval_query_source()
        if query_source == "teacher_forced_label":
            if predict_results.label_ids is None:
                raise ValueError(
                    "`recommendation_eval_query_source=teacher_forced_label` requires `predict_results.label_ids`, "
                    "but labels are missing."
                )
            query_token_matrix = predict_results.label_ids
        else:
            query_token_matrix = normalized_preds

        full_replay_query_entries = self._build_full_replay_eval_query_entries(
            host_model,
            dataset,
            query_token_matrix,
            query_source,
        )
        if self._is_eval_query_hidden_debug_enabled():
            self._save_eval_query_hidden_debug(metric_key_prefix, full_replay_query_entries)

        if len(full_replay_query_entries) != len(normalized_preds):
            logger.warning_rank0(
                "Full-replay query cache size does not match gathered prediction count. "
                f"cache_entries={len(full_replay_query_entries)}, gathered_predictions={len(normalized_preds)}"
            )
        ranking_rows: List[Dict[str, Any]] = []
        ranking_metrics: Dict[str, List[float]] = {}
        for k in RANKING_EVAL_KS:
            ranking_metrics[f"hit@{k}"] = []
            ranking_metrics[f"ndcg@{k}"] = []
        available_count = 0
        missing_count = 0
        exclude_missing = getattr(self.finetuning_args, "recommendation_eval_query_failure_policy", "zero") == "exclude"
        empty_positive_count = 0
        row_exception_count = 0
        first_row_exception: Optional[str] = None
        query_failure_reason_counts: Dict[str, int] = defaultdict(int)

        for idx in range(len(normalized_preds)):
            prompt_token_ids = [
                int(token_id)
                for token_id in self._get_dataset_row_value(dataset, idx, "input_ids", []) or []
            ]
            response_token_ids = [
                int(token_id)
                for token_id in normalized_preds[idx].tolist()
                if int(token_id) != int(self.processing_class.pad_token_id)
            ]
            eval_query_hidden_state = None
            sasrec_rank_query = None
            forced_query_failure_reason = None
            if idx < len(full_replay_query_entries):
                cache_entry = full_replay_query_entries[idx]
                sasrec_rank_query = cache_entry.get("sasrec_rank_query")
                cached_response_token_ids = cache_entry.get("response_token_ids")
                if isinstance(cached_response_token_ids, list):
                    response_token_ids = [int(token_id) for token_id in cached_response_token_ids]
                cached_hidden_state = cache_entry.get("eval_query_hidden_state")
                if torch.is_tensor(cached_hidden_state):
                    eval_query_hidden_state = cached_hidden_state
                cached_failure_reason = cache_entry.get("failure_reason")
                if cached_failure_reason is not None:
                    forced_query_failure_reason = str(cached_failure_reason)
            else:
                forced_query_failure_reason = "full_replay_hidden_missing"

            target_id_value = self._get_dataset_row_value(dataset, idx, "target_item_id", -1)
            try:
                target_item_id = int(target_id_value) if target_id_value is not None else -1
            except (TypeError, ValueError):
                target_item_id = -1

            if target_item_id < 0:
                target_item_id = self._parse_target_item_id(self._get_dataset_row_value(dataset, idx, "target_item", -1))

            # Strict next-item evaluation uses the current sample target only.
            prompt_single_target_positive_item_ids = {target_item_id} if target_item_id >= 0 else set()
            history_item_ids = self._extract_history_item_ids_from_sequence(
                str(self._get_dataset_row_value(dataset, idx, "historical_item_seq", ""))
            )

            try:
                ranking_result = host_model.compute_item_ranking_topk_from_token_ids(
                    prompt_token_ids=prompt_token_ids,
                    response_token_ids=response_token_ids,
                    history_item_ids=history_item_ids,
                    top_k=max(RANKING_EVAL_KS),
                    eval_query_hidden_state=eval_query_hidden_state,
                    forced_query_failure_reason=forced_query_failure_reason,
                    target_item_id=target_item_id,
                    **({"sasrec_rank_query": sasrec_rank_query} if sasrec_rank_query is not None else {}),
                )
                ranking_error_text = None
            except Exception as exc:
                row_exception_count += 1
                ranking_error_text = f"{type(exc).__name__}: {exc}"
                if first_row_exception is None:
                    first_row_exception = f"sample_idx={idx}: {exc}"
                    logger.warning_rank0(
                        "Item ranking post-processing failed for one prediction row. "
                        "The row will be kept with empty ranking outputs so the rest of the evaluation can continue. "
                        f"First error: {first_row_exception}"
                    )

                ranking_result = {
                    "available": False,
                    "topk_item_ids": [],
                    "topk_scores": [],
                }

            row = {
                "ranking_query_available": bool(ranking_result.get("available", False)),
                "ranking_query_source": query_source,
                "ranking_topk_item_ids": ranking_result.get("topk_item_ids", []),
                "ranking_topk_scores": ranking_result.get("topk_scores", []),
                "ranking_target_item_id": target_item_id,
                "ranking_target_item_score": ranking_result.get("target_item_score"),
                "ranking_target_item_rank": ranking_result.get("target_item_rank"),
                "ranking_evidence_intervention": str(getattr(
                    self.finetuning_args, "recommendation_eval_evidence_intervention", "correct"
                )),
                "ranking_evidence_intervention_records": (
                    full_replay_query_entries[idx].get("evidence_intervention_records", [])
                    if idx < len(full_replay_query_entries) else []
                ),
                "ranking_evidence_payload_diagnostics": (
                    full_replay_query_entries[idx].get("evidence_payload_diagnostics")
                    if idx < len(full_replay_query_entries) else None
                ),
                "ranking_interleave_sequence_audit": (
                    full_replay_query_entries[idx].get("interleave_sequence_audit")
                    if idx < len(full_replay_query_entries) else None
                ),
            }
            query_failure_reason = ranking_result.get("query_failure_reason")
            if query_failure_reason is not None:
                row["ranking_query_failure_reason"] = str(query_failure_reason)
            if ranking_error_text is not None:
                row["ranking_error"] = ranking_error_text

            if row["ranking_query_available"]:
                available_count += 1
            else:
                missing_count += 1
                query_failure_reason_counts[str(query_failure_reason or "unknown")] += 1

            if len(prompt_single_target_positive_item_ids) == 0:
                empty_positive_count += 1
                for k in RANKING_EVAL_KS:
                    row[f"ranking_hit@{k}"] = 0.0
                    row[f"ranking_ndcg@{k}"] = 0.0
            else:
                topk_item_ids = [int(item_id) for item_id in row["ranking_topk_item_ids"]]
                for k in RANKING_EVAL_KS:
                    row[f"ranking_hit@{k}"] = self._compute_ranking_hit(
                        topk_item_ids, prompt_single_target_positive_item_ids, k
                    )
                    row[f"ranking_ndcg@{k}"] = self._compute_ranking_ndcg(
                        topk_item_ids, prompt_single_target_positive_item_ids, k
                    )
                    if row["ranking_query_available"] or not exclude_missing:
                        ranking_metrics[f"hit@{k}"].append(float(row[f"ranking_hit@{k}"]))
                        ranking_metrics[f"ndcg@{k}"].append(float(row[f"ranking_ndcg@{k}"]))

            ranking_rows.append(row)

        if exclude_missing and available_count == 0:
            raise ValueError("No valid generated ranking queries; evaluation has no scoring denominator.")

        metrics = {
            f"{metric_key_prefix}_ranking_excludes_missing_queries": float(exclude_missing),
            f"{metric_key_prefix}_ranking_attempted_count": float(len(normalized_preds)),
            f"{metric_key_prefix}_ranking_evaluated_count": float(available_count if exclude_missing else len(normalized_preds)),
            f"{metric_key_prefix}_ranking_excluded_count": float(missing_count if exclude_missing else 0),
            f"{metric_key_prefix}_ranking_query_source_teacher_forced_label": (
                1.0 if query_source == "teacher_forced_label" else 0.0
            ),
            f"{metric_key_prefix}_ranking_query_available_count": float(available_count),
            f"{metric_key_prefix}_ranking_query_missing_count": float(missing_count),
            f"{metric_key_prefix}_ranking_query_missing_rate": float(missing_count / max(len(normalized_preds), 1)),
            f"{metric_key_prefix}_ranking_positive_empty_count": float(empty_positive_count),
            f"{metric_key_prefix}_ranking_row_exception_count": float(row_exception_count),
        }
        for cache_metric_name, cache_metric_value in getattr(
            self, "_last_eval_query_hidden_cache_metrics", {}
        ).items():
            metrics[f"{metric_key_prefix}_{cache_metric_name}"] = float(cache_metric_value)
        if self._eval_no_miss_enabled():
            for no_miss_key, no_miss_val in (getattr(self, "_eval_no_miss_stats", None) or {}).items():
                metrics[f"{metric_key_prefix}_no_miss_{no_miss_key}"] = float(no_miss_val)
        for k in RANKING_EVAL_KS:
            for metric_name in ("hit", "ndcg"):
                values = ranking_metrics[f"{metric_name}@{k}"]
                metrics[f"{metric_key_prefix}_ranking_{metric_name}@{k}"] = (
                    float(np.mean(values)) if values else 0.0
                )
        for reason_text, reason_count in sorted(query_failure_reason_counts.items()):
            metrics[f"{metric_key_prefix}_ranking_query_missing_reason_{reason_text}"] = float(reason_count)
        return ranking_rows, metrics

    def _save_eval_generation_predictions(
        self,
        dataset: "Dataset",
        predict_results: "PredictionOutput",
        ranking_rows: List[Dict[str, Any]],
        metric_key_prefix: str,
    ) -> None:
        if metric_key_prefix != "eval" or not self.is_world_process_zero():
            return

        if predict_results.predictions is None:
            return

        global_step = int(getattr(self.state, "global_step", 0) or 0)
        epoch = getattr(self.state, "epoch", None)
        epoch_text = "none" if epoch is None else f"{float(epoch):.4f}".replace(".", "p")
        output_prediction_file = os.path.join(
            self.args.output_dir,
            f"eval_generated_predictions_step{global_step}_epoch{epoch_text}.jsonl",
        )
        os.makedirs(self.args.output_dir, exist_ok=True)

        pad_token_id = self.processing_class.pad_token_id

        def trim_token_ids(token_ids: Any) -> List[int]:
            trimmed: List[int] = []
            if token_ids is None:
                return trimmed

            if torch.is_tensor(token_ids):
                token_ids = token_ids.detach().cpu().reshape(-1).tolist()
            elif hasattr(token_ids, "reshape"):
                token_ids = token_ids.reshape(-1).tolist()

            for token_id in token_ids:
                token_id = int(token_id)
                if token_id == IGNORE_INDEX:
                    continue
                if pad_token_id is not None and token_id == int(pad_token_id):
                    continue
                trimmed.append(token_id)
            return trimmed

        normalized_preds = self._normalize_prediction_tokens(predict_results.predictions)
        label_rows = predict_results.label_ids
        if label_rows is not None:
            label_rows = np.where(label_rows != IGNORE_INDEX, label_rows, pad_token_id)

        logger.info_rank0(f"Saving eval generation results to {output_prediction_file}")
        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for idx in range(len(normalized_preds)):
                prompt_token_ids = trim_token_ids(self._get_dataset_row_value(dataset, idx, "input_ids", []))
                pred_token_ids = trim_token_ids(normalized_preds[idx])
                label_token_ids = trim_token_ids(label_rows[idx]) if label_rows is not None else []

                payload = {
                    "sample_index": idx,
                    "prompt": self.processing_class.decode(prompt_token_ids, skip_special_tokens=False),
                    "predict": self.processing_class.decode(pred_token_ids, skip_special_tokens=True),
                    "predict_with_special_tokens": self.processing_class.decode(
                        pred_token_ids, skip_special_tokens=False
                    ),
                    "label": self.processing_class.decode(label_token_ids, skip_special_tokens=True),
                    "label_with_special_tokens": self.processing_class.decode(
                        label_token_ids, skip_special_tokens=False
                    ),
                    "predict_token_count": len(pred_token_ids),
                }
                if idx < len(ranking_rows):
                    payload.update(ranking_rows[idx])

                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _load_saved_replay_predictions(
        self, dataset: "Dataset", path: str, metric_key_prefix: str
    ) -> "PredictionOutput":
        """Reuse raw token IDs only; never reuse old hidden states or ranking scores."""
        if os.path.realpath(path) == os.path.realpath(os.path.join(self.args.output_dir, "generated_predictions.jsonl")):
            raise ValueError("Replay output_dir must not overwrite the source predictions.")
        with open(path, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if not rows or len(rows) != len(dataset):
            raise ValueError(f"Saved prediction row count {len(rows)} does not match dataset size {len(dataset)}.")
        tokenizer = self.processing_class
        vocab_size = len(tokenizer)
        token_rows = []
        label_rows = []
        for idx, row in enumerate(rows):
            prompt_ids = self._get_dataset_row_value(dataset, idx, "input_ids", [])
            if row.get("prompt") != tokenizer.decode(prompt_ids, skip_special_tokens=False):
                raise ValueError(f"Saved prediction prompt mismatch at row {idx}; check dataset order/template.")
            target = self._get_dataset_row_value(dataset, idx, "target_item_id", None)
            if target is None or row.get("ranking_target_item_id") != int(target):
                raise ValueError(f"Saved prediction target mismatch at row {idx}.")
            ids = row.get("predict_token_ids")
            if not isinstance(ids, list) or not ids or any(
                type(token_id) is not int or not 0 <= token_id < vocab_size for token_id in ids
            ):
                raise ValueError(f"Missing or invalid raw predict_token_ids at row {idx}; cannot replay decoded text.")
            if row.get("predict_with_special_tokens") != tokenizer.decode(ids, skip_special_tokens=False):
                raise ValueError(f"Saved prediction tokenizer mismatch at row {idx}.")
            disabled = disabled_injection_kinds(getattr(self, "finetuning_args", None))
            if disabled:
                original_text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                clean_text = strip_response_wrappers(original_text, disabled)
                if clean_text != original_text:
                    ids = tokenizer.encode(clean_text, add_special_tokens=False)
            token_rows.append(ids)
            label_rows.append(self._get_dataset_row_value(dataset, idx, "labels", []) or [])
            if (idx + 1) % 100 == 0:
                logger.info_rank0(f"Validated saved replay sequences: {idx + 1}/{len(rows)}")
        predictions = np.full((len(rows), max(map(len, token_rows))), tokenizer.pad_token_id, dtype=np.int64)
        labels = np.full((len(rows), max(1, max(map(len, label_rows)))), IGNORE_INDEX, dtype=np.int64)
        for idx, (ids, label_ids) in enumerate(zip(token_rows, label_rows)):
            predictions[idx, :len(ids)] = ids
            labels[idx, :len(label_ids)] = label_ids
        logger.info_rank0(f"Replay-only evaluation: reusing {len(rows)} saved token sequences from {path}; no generate calls.")
        return PredictionOutput(predictions=predictions, label_ids=labels, metrics={
            f"{metric_key_prefix}_reused_generation_count": float(len(rows)),
            f"{metric_key_prefix}_generation_call_count": 0.0,
        })

    @override
    def evaluation_loop(self, dataloader, *args, **kwargs):
        if self._should_run_item_ranking_eval():
            # Seq2SeqTrainer selects raw gather to retain multiple returned
            # sequences. Ranking expects one sequence per input; raw gather
            # retains padded examples from the final distributed batch in HF5.
            self.gather_function = self.accelerator.gather_for_metrics
        return super().evaluation_loop(dataloader, *args, **kwargs)

    def _run_prediction_with_item_ranking_postprocess(
        self,
        dataset: "Dataset",
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "test",
        cache_ranking_rows: bool = True,
        skip_loss: bool = False,
        **gen_kwargs,
    ) -> Tuple["PredictionOutput", Dict[str, float]]:
        if len(gen_kwargs) == 0 and hasattr(self, "_default_generation_kwargs"):
            gen_kwargs = dict(getattr(self, "_default_generation_kwargs"))

        self._reset_interleave_diagnostics()
        self._cached_item_ranking_rows = []
        self._active_prediction_gen_kwargs = dict(gen_kwargs)
        self._eval_no_miss_stats = {
            "tier2_step3_header_anchored": 0,
            "tier3_regenerated": 0,
            "tier3_deterministic_fallback": 0,
        }
        self._eval_regenerated_predictions = {}

        previous_do_predict = bool(getattr(self.args, "do_predict", False))
        if skip_loss and not previous_do_predict:
            setattr(self.args, "do_predict", True)

        try:
            saved_predictions = getattr(self.finetuning_args, "recommendation_eval_predictions_path", None)
            if saved_predictions:
                if (
                    self.args.do_train or self.is_in_train or self.accelerator.num_processes != 1
                    or self.is_deepspeed_enabled or self.is_fsdp_enabled
                    or not self.finetuning_args.enable_recommendation_eval
                    or self._get_recommendation_eval_query_source() != "generated"
                ):
                    raise ValueError("Saved-token replay requires standalone, single-process generated-query ranking eval.")
                prediction_output = self._load_saved_replay_predictions(dataset, saved_predictions, metric_key_prefix)
                # Match Trainer.evaluation_loop's inference preparation and
                # mixed precision, even though its generation loop is skipped.
                model = self._wrap_model(self.model, training=False)
                if not self.accelerator._models and model is self.model:
                    model = self.accelerator.prepare_model(model, evaluation_mode=True)
                self.model_wrapped = model
                model.eval()
            else:
                prediction_output = super().predict(
                    dataset,
                    ignore_keys=ignore_keys,
                    metric_key_prefix=metric_key_prefix,
                    **gen_kwargs,
                )
        finally:
            if skip_loss and not previous_do_predict:
                setattr(self.args, "do_predict", False)

        postprocess_metrics = dict(self._collect_interleave_diagnostics(metric_key_prefix))
        if self._should_run_item_ranking_eval() and len(prediction_output.predictions) != len(dataset):
            raise RuntimeError(
                f"Ranking prediction count {len(prediction_output.predictions)} differs from dataset size {len(dataset)}."
            )
        postprocess_metrics.setdefault(f"{metric_key_prefix}_ranking_postprocess_failed", 0.0)
        try:
            ranking_rows, ranking_metrics = self._build_item_ranking_prediction_artifacts(
                dataset, prediction_output, metric_key_prefix
            )
        except Exception as exc:
            logger.warning_rank0(
                "Item ranking post-processing failed after generation. "
                "Raw predictions will still be saved, but ranking artifacts/metrics for this run are incomplete. "
                f"Error: {exc}"
            )
            ranking_rows, ranking_metrics = [], {f"{metric_key_prefix}_ranking_postprocess_failed": 1.0}

        regen_map = getattr(self, "_eval_regenerated_predictions", None) or {}
        if regen_map and prediction_output.predictions is not None:
            pad_id = int(getattr(self.processing_class, "pad_token_id", 0) or 0)
            norm_preds = self._normalize_prediction_tokens(prediction_output.predictions)
            max_len = max(norm_preds.shape[1], max(len(toks) for toks in regen_map.values()))
            updated_preds = np.full((norm_preds.shape[0], max_len), pad_id, dtype=norm_preds.dtype)
            updated_preds[:, : norm_preds.shape[1]] = norm_preds
            for r_idx, toks in regen_map.items():
                if 0 <= int(r_idx) < updated_preds.shape[0]:
                    updated_preds[int(r_idx), :] = pad_id
                    updated_preds[int(r_idx), : len(toks)] = toks
            prediction_output = PredictionOutput(
                predictions=updated_preds,
                label_ids=prediction_output.label_ids,
                metrics=prediction_output.metrics,
            )

        self._save_eval_generation_predictions(dataset, prediction_output, ranking_rows, metric_key_prefix)

        if cache_ranking_rows and ranking_rows:
            self._cached_item_ranking_rows = ranking_rows

        postprocess_metrics.update(ranking_metrics)
        return prediction_output, postprocess_metrics

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: Dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
        **gen_kwargs,
    ) -> Tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""
        Removes the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(
                model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys
            )

        has_labels = "labels" in inputs
        inputs = self._prepare_inputs(inputs)

        if len(gen_kwargs) == 0 and hasattr(self, "_gen_kwargs"):
            gen_kwargs = self._gen_kwargs.copy()
        if "num_beams" in gen_kwargs and gen_kwargs["num_beams"] is None:
            gen_kwargs.pop("num_beams")
        if "max_length" in gen_kwargs and gen_kwargs["max_length"] is None:
            gen_kwargs.pop("max_length")

        default_synced_gpus = is_deepspeed_zero3_enabled() or is_fsdp_managed_module(self.model)
        gen_kwargs["synced_gpus"] = gen_kwargs.get("synced_gpus", default_synced_gpus)

        generation_inputs = inputs.copy()
        if (
            "labels" in generation_inputs
            and "decoder_input_ids" in generation_inputs
            and generation_inputs["labels"].shape == generation_inputs["decoder_input_ids"].shape
        ):
            generation_inputs = {
                k: v for k, v in inputs.items() if k not in ("decoder_input_ids", "decoder_attention_mask")
            }

        for key in (
            "target_item_id",
        ):
            generation_inputs.pop(key, None)

        prompt_length = generation_inputs["input_ids"].shape[-1]
        if self._eval_early_stop_on_query_enabled() and self._should_run_item_ranking_eval():
            host_model = self._get_ranking_host_model()
            anchor_mode = str(getattr(self.finetuning_args, "recommendation_query_anchor", "eos")).lower()
            if host_model is not None and anchor_mode in {"step3_item_name_end", "step3_item_emb"}:
                tracker = _GeneratedReplayQueryCompletionTracker(
                    prompt_length=prompt_length,
                    tokenizer=self.processing_class,
                    anchor_mode=anchor_mode,
                    item_emb_token_id=getattr(host_model, "item_emb_id", None),
                    validate_response=lambda response: self._prepare_response_for_full_replay(host_model, response),
                )
                stopping_criteria = StoppingCriteriaList(list(gen_kwargs.get("stopping_criteria") or []))
                stopping_criteria.append(_GeneratedReplayStopOnQuery(tracker))
                gen_kwargs["stopping_criteria"] = stopping_criteria
                if not getattr(self, "_logged_eval_early_stop_on_query", False):
                    logger.info_rank0(f"EVAL_EARLY_STOP_ON_QUERY=1 active (anchor_mode={anchor_mode})")
                    self._logged_eval_early_stop_on_query = True
        summon_full_params_context = (
            FullyShardedDataParallel.summon_full_params(self.model)
            if isinstance(self.model, FullyShardedDataParallel)
            else contextlib.nullcontext()
        )

        eval_decode_backend = os.environ.get("EVAL_DECODE_BACKEND", "eager").strip().lower()
        eval_cg_host = None
        eval_cg_sentinel = object()
        eval_cg_prev = eval_cg_sentinel
        if eval_decode_backend == "cuda_graph":
            eval_cg_host = self._get_ranking_host_model()
            if eval_cg_host is not None:
                eval_cg_prev = getattr(eval_cg_host, "_generated_replay_decode_backend", eval_cg_sentinel)
                eval_cg_host._generated_replay_decode_backend = "cuda_graph"
                if not getattr(self, "_logged_eval_decode_backend_cg", False):
                    logger.info_rank0("EVAL_DECODE_BACKEND=cuda_graph active")
                    self._logged_eval_decode_backend_cg = True

        try:
            with summon_full_params_context:
                generated_tokens = model.generate(**generation_inputs, **gen_kwargs)
        finally:
            if eval_cg_host is not None:
                pool = getattr(eval_cg_host, "_decode_graph_pool", None)
                if pool is not None:
                    logger.info_rank0(
                        f"EVAL_DECODE_BACKEND=cuda_graph stats: captures={pool.captures} replays={pool.replays} fallbacks={pool.fallbacks}"
                    )
                if eval_cg_prev is eval_cg_sentinel:
                    if hasattr(eval_cg_host, "_generated_replay_decode_backend"):
                        delattr(eval_cg_host, "_generated_replay_decode_backend")
                else:
                    eval_cg_host._generated_replay_decode_backend = eval_cg_prev
        self._clear_interleave_generation_state(model)

        if self.model.generation_config._from_model_config:
            self.model.generation_config._from_model_config = False

        gen_config = self.model.generation_config
        if gen_config.max_length is not None and generated_tokens.shape[-1] < gen_config.max_length:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_config.max_length)
        elif gen_config.max_new_tokens is not None and generated_tokens.shape[-1] < gen_config.max_new_tokens + 1:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_config.max_new_tokens + 1)

        skip_loss_for_predict = bool(getattr(self.args, "do_predict", False))
        with torch.no_grad():
            if has_labels and not skip_loss_for_predict:
                with self.compute_loss_context_manager():
                    outputs = model(**inputs)
                if self.label_smoother is not None:
                    loss = self.label_smoother(outputs, inputs["labels"]).mean().detach()
                else:
                    loss = (outputs["loss"] if isinstance(outputs, dict) else outputs[0]).mean().detach()
            else:
                # Recommendation eval and other predict-only runs do not need LM loss.
                loss = None

        if self.args.prediction_loss_only:
            return loss, None, None

        if has_labels:
            labels = inputs["labels"]
            if gen_config.max_length is not None and labels.shape[-1] < gen_config.max_length:
                labels = self._pad_tensors_to_max_len(labels, gen_config.max_length)
            elif gen_config.max_new_tokens is not None and labels.shape[-1] < gen_config.max_new_tokens + 1:
                labels = self._pad_tensors_to_max_len(labels, gen_config.max_new_tokens + 1)
        else:
            labels = None

        if generated_tokens is not None:
            generated_tokens[:, :prompt_length] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    @override
    def predict(
        self,
        test_dataset: "Dataset",
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "test",
        **gen_kwargs,
    ) -> PredictionOutput:
        prediction_output, ranking_postprocess_metrics = self._run_prediction_with_item_ranking_postprocess(
            test_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
            cache_ranking_rows=True,
            skip_loss=False,
            **gen_kwargs,
        )
        merged_metrics = dict(prediction_output.metrics or {})
        merged_metrics.update(ranking_postprocess_metrics)
        return PredictionOutput(
            predictions=prediction_output.predictions,
            label_ids=prediction_output.label_ids,
            metrics=merged_metrics,
        )

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""
        Saves model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )
        preds = self._normalize_prediction_tokens(preds)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)
        ranking_rows = getattr(self, "_cached_item_ranking_rows", [])

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for idx, (text, pred, label) in enumerate(zip(decoded_inputs, decoded_preds, decoded_labels)):
                payload = {"sample_index": idx, "prompt": text, "predict": pred, "label": label}
                raw_pred = self.processing_class.decode(preds[idx], skip_special_tokens=False)
                payload.update(
                    {
                        "predict_with_special_tokens": raw_pred,
                        "predict_token_ids": [int(token_id) for token_id in preds[idx].tolist()],
                    }
                )
                debug_generation = os.environ.get("GNN_EMB_INJECTION_DEBUG", "").strip().lower() in {
                    "1", "true", "yes", "on"
                }
                if debug_generation:
                    item_emb_token = "<|item_emb|>"
                    user_emb_token = "<|user_emb|>"
                    payload.update(
                        {
                            "generated_item_emb_token_count": raw_pred.count(item_emb_token),
                            "generated_user_emb_token_count": raw_pred.count(user_emb_token),
                        }
                    )
                if idx < len(ranking_rows):
                    payload.update(ranking_rows[idx])
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
