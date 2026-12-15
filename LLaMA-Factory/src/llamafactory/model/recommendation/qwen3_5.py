# Recommendation and interleave extensions migrated from the local MINT-CoT fork.
# The decoder and mixed attention cache are provided by Transformers 5.3.0.
from __future__ import annotations

import json
import hashlib
import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import Cache
from transformers.generation.logits_process import LogitsProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, logging
from .sasrec_gate import SASRecGate
from .prompt_candidates import apply_prompt_candidates, displayed_pool, pool_scores, pool_labels
from .token_stream import IncrementalTokenRows
from .decode_graph import DecodeGraphPool
from .in_batch import build_candidates, masked_bpr_loss, masked_infonce_loss
from .evidence_contrastive import EvidenceContrastiveMixin, evidence_cross_entropy
from .evidence_util import EvidenceUtilMixin, evidence_util_loss

logger = logging.get_logger(__name__)
KwargsForCausalLM = TransformersKwargs


def _supervised_causal_lm_loss(lm_head, hidden_states, labels, num_items_in_batch=None):
    """The causal LM CE on supervised positions, with bounded vocabulary workspace."""
    next_labels = labels[:, 1:].to(hidden_states.device)
    valid = next_labels.ne(-100)
    targets = next_labels[valid]
    if targets.numel() == 0:
        return hidden_states.sum() * 0.0
    states = hidden_states[:, :-1][valid]

    def chunk_sum(h, y):
        return F.cross_entropy(lm_head(h).float(), y, reduction="sum")

    # Checkpoint the CE and projection together so backward recomputes one chunk
    # at a time instead of retaining vocabulary activations for every chunk.
    total = hidden_states.new_zeros((), dtype=torch.float32)
    for h, y in zip(states.split(128), targets.split(128)):
        total = total + checkpoint(chunk_sum, h, y, use_reentrant=False)
    denominator = targets.numel() if num_items_in_batch is None else num_items_in_batch
    return total / torch.as_tensor(denominator, device=total.device)


class _InterleaveWrapperInsertionLogitsProcessor(LogitsProcessor):
    """Force framework-owned interleave wrappers at their generation-time anchors.

    Step 1/2 wrappers follow generated item names. The Step 3 query wrapper precedes
    the generated item name so its hidden state cannot attend to that prediction.
    """

    def __init__(self, model: "Qwen35ForRecommendation", prompt_length: int):
        self.model = model
        self.prompt_length = int(prompt_length)
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Interleave wrapper insertion requires the active tokenizer.")
        model._ensure_special_token_ids()

        self.item_close_ids = tuple(tokenizer.encode("</item_name>", add_special_tokens=False))
        self.item_close_open_ids = tuple(tokenizer.encode("</item_name", add_special_tokens=False))
        self.item_close_completion_ids = tuple(tokenizer.encode(">", add_special_tokens=False))
        self.item_segment_ids = tuple(model._get_auto_interleave_segment_ids("item"))
        self.user_segment_ids = tuple(model._get_auto_interleave_segment_ids("user"))
        self.query_segment_ids = tuple(model._get_auto_interleave_segment_ids("query"))
        self.newline_ids = tuple(tokenizer.encode("\n", add_special_tokens=False))
        self.step3_heading_pattern = re.compile(
            r"Step\s*3(?:\s*\([^\r\n]*\))?\s*:[ \t]*(?:\r?\n[ \t]*)?$",
            flags=re.IGNORECASE,
        )
        if not self.item_close_ids:
            raise RuntimeError("Tokenizer cannot encode </item_name> for interleave generation.")
        if not self.item_close_completion_ids:
            raise RuntimeError("Tokenizer cannot encode the closing `>` for interleave generation.")
        if not self.item_segment_ids or not self.user_segment_ids or not self.query_segment_ids:
            raise RuntimeError("Tokenizer cannot encode interleave wrapper segments.")
        if not self.newline_ids:
            raise RuntimeError("Tokenizer cannot encode a newline for the Step 3 query wrapper.")

        self.pending: List[List[int]] = []
        self.pending_kinds: List[Optional[str]] = []
        self.pending_source_item_ids: List[Optional[int]] = []
        self.inserted_counts: List[Dict[str, int]] = []
        self.last_trigger_end: List[int] = []
        self.token_rows = IncrementalTokenRows()
        self._last_token_text: Dict[int, str] = {}
        self._eval_fast_wrapper_scan = os.environ.get("EVAL_FAST_WRAPPER_SCAN", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.model._begin_interleave_generation_state()
        self.model._interleave_generation_controller_debug = {
            "prompt_length": self.prompt_length,
            "item_close_ids": list(self.item_close_ids),
            "item_close_open_ids": list(self.item_close_open_ids),
            "item_close_completion_ids": list(self.item_close_completion_ids),
            "item_segment_ids": list(self.item_segment_ids),
            "user_segment_ids": list(self.user_segment_ids),
            "query_segment_ids": list(self.query_segment_ids),
            "step3_query_position": "before_item_name",
            "trigger_match_mode": "step3_heading_or_item_name_close",
        }

    @staticmethod
    def _ends_with(sequence: List[int], pattern: Tuple[int, ...]) -> bool:
        return bool(pattern) and len(sequence) >= len(pattern) and tuple(sequence[-len(pattern) :]) == pattern

    def _item_close_suffix(self, row_ids: List[int]) -> Optional[Tuple[str, int]]:
        """Match the closing wrapper across BPE boundaries.

        A standalone ``</item_name>`` can tokenize differently from the same text
        following a title ending in ``)`` (for example ``(1995)</item_name>``).
        Some tokenizers additionally merge the closing ``>`` with the next ``<``
        as ``><``. In that case generation reaches ``</item_name`` first, so the
        missing ``>`` must be completed before inserting the framework wrapper.
        """
        # Prefer token-level suffixes.  The same text can receive different BPE
        # ids depending on the preceding movie title, so decoded-text matching
        # alone is not sufficient for the generation hook.
        if self._ends_with(row_ids, self.item_close_ids):
            text = self.model.tokenizer.decode(row_ids, skip_special_tokens=False)
            close_position = text.rfind("</item_name>")
            if close_position >= 0:
                return "</item_name>", close_position
        if self._ends_with(row_ids, self.item_close_open_ids):
            text = self.model.tokenizer.decode(row_ids, skip_special_tokens=False)
            close_position = text.rfind("</item_name")
            if close_position >= 0:
                return "</item_name", close_position

        text = self.model.tokenizer.decode(row_ids, skip_special_tokens=False)
        if text.endswith("</item_name>"):
            return "</item_name>", len(text) - len("</item_name>")
        if text.endswith("</item_name"):
            return "</item_name", len(text) - len("</item_name")
        if self._ends_with(row_ids, self.item_close_ids):
            close_position = text.rfind("</item_name>")
            if close_position >= 0:
                return "</item_name>", close_position
        return None

    def _phase_for_row(self, row_ids: List[int], close_marker: str) -> Optional[int]:
        tokenizer = self.model.tokenizer
        text = tokenizer.decode(row_ids, skip_special_tokens=False)
        close_position = text.rfind(close_marker)
        if close_position < 0:
            return None
        return self.model._placeholder_step(text, close_position)

    def _is_step2_owner_item_name(self, row_ids: List[int], close_marker: str) -> bool:
        """Return whether the closing tag belongs to a ``For <item_name>`` owner.

        Step 2 neighbour profiles may mention additional movies with the same
        ``<item_name>`` wrapper.  Those mentions are ordinary text and must not
        trigger a user-embedding insertion.
        """
        text = self.model.tokenizer.decode(row_ids, skip_special_tokens=False)
        close_position = text.rfind(close_marker)
        if close_position < 0:
            return False
        open_position = text.rfind("<item_name>", 0, close_position)
        if open_position < 0:
            return False
        return re.search(
            r"(?:^|[\r\n]|<\|neighbour\|>|Step\s*2(?:\s*\([^\r\n]*\))?\s*:)\s*For\s*$",
            text[:open_position],
            flags=re.IGNORECASE,
        ) is not None

    def _step3_query_prefix_ready(self, generated_row_ids: List[int]) -> Tuple[bool, bool]:
        """Return whether Step 3's heading is complete and whether it already ends in a newline."""
        if not generated_row_ids:
            return False, False
        tail_ids = generated_row_ids[-96:]
        text = self.model.tokenizer.decode(tail_ids, skip_special_tokens=False)
        ready = self.step3_heading_pattern.search(text) is not None
        return bool(ready), text.endswith(("\n", "\r"))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = int(input_ids.shape[0])
        cpu_rows = self.token_rows.update(input_ids)
        if len(self.pending) != batch_size:
            self.pending = [[] for _ in range(batch_size)]
            self.pending_kinds = [None for _ in range(batch_size)]
            self.pending_source_item_ids = [None for _ in range(batch_size)]
            self.inserted_counts = [{"item": 0, "user": 0, "query": 0} for _ in range(batch_size)]
            self.last_trigger_end = [self.prompt_length for _ in range(batch_size)]

        for batch_idx in range(batch_size):
            row_length = int(input_ids.shape[1])
            if not self.pending[batch_idx] and row_length > self.prompt_length:
                query_ready, heading_has_newline = False, False
                if (bool(getattr(self.model, "enable_step3_query_token", False))
                        and self.inserted_counts[batch_idx]["query"] < 1):
                    query_ready, heading_has_newline = self._step3_query_prefix_ready(
                        cpu_rows[batch_idx][self.prompt_length:]
                    )
                if (
                    query_ready
                    and bool(getattr(self.model, "enable_step3_query_token", False))
                    and self.inserted_counts[batch_idx]["query"] < 1
                ):
                    prefix_ids = [] if heading_has_newline else list(self.newline_ids)
                    self.pending[batch_idx] = prefix_ids + list(self.query_segment_ids) + list(self.newline_ids)
                    self.pending_kinds[batch_idx] = "query"
                    self.pending_source_item_ids[batch_idx] = None
                    self.inserted_counts[batch_idx]["query"] += 1
                    self.model._interleave_auto_insert_debug.append(
                        {
                            "batch_idx": batch_idx,
                            "kind": "query",
                            "phase": 3,
                            "trigger": "step3_heading",
                            "insertion_mode": "framework_forced",
                            "query_position": "before_item_name",
                            "prefix_token_count": len(prefix_ids),
                            "segment_token_count": len(self.query_segment_ids),
                            "suffix_token_count": len(self.newline_ids),
                        }
                    )
                    self.last_trigger_end[batch_idx] = row_length + len(self.pending[batch_idx])

                fast_wrapper_scan = (
                    bool(getattr(self.model, "_generated_replay_context_active", False))
                    and bool(getattr(self.model, "_generated_replay_fast_wrapper_scan_active", False))
                ) or self._eval_fast_wrapper_scan
                if self._eval_fast_wrapper_scan and not bool(getattr(self.model, "_logged_eval_fast_wrapper_scan", False)):
                    logger.info("EVAL_FAST_WRAPPER_SCAN=1 active")
                    self.model._logged_eval_fast_wrapper_scan = True
                if fast_wrapper_scan:
                    tail_length = max(
                        32,
                        len(self.item_close_ids) + 8,
                        len(self.item_close_open_ids) + 8,
                    )
                    row_ids = cpu_rows[batch_idx][-tail_length:]
                else:
                    row_ids = cpu_rows[batch_idx]

                close_end = row_length
                if self.pending[batch_idx]:
                    close_match = None
                elif fast_wrapper_scan and row_ids:
                    last_id = int(row_ids[-1])
                    last_txt = self._last_token_text.get(last_id)
                    if last_txt is None:
                        last_txt = self.model.tokenizer.decode([last_id], skip_special_tokens=False)
                        self._last_token_text[last_id] = last_txt
                    if (
                        not last_txt
                        or last_txt[-1] in (">", "e")
                        or self._ends_with(row_ids, self.item_close_ids)
                        or self._ends_with(row_ids, self.item_close_open_ids)
                    ):
                        close_match = self._item_close_suffix(row_ids)
                    else:
                        close_match = None
                else:
                    close_match = self._item_close_suffix(row_ids)
                if close_match is not None and close_end > self.last_trigger_end[batch_idx]:
                    close_marker, _ = close_match
                    if fast_wrapper_scan:
                        # A full decode is only needed after the cheap tail scan has found a closing wrapper.
                        row_ids = cpu_rows[batch_idx]
                    phase = self._phase_for_row(row_ids, close_marker)
                    completion_ids = (
                        list(self.item_close_completion_ids)
                        if close_marker == "</item_name"
                        else []
                    )
                    if phase == 1 and bool(getattr(self.model, "enable_item_token_injection", True)) and self.inserted_counts[batch_idx]["item"] < int(
                        getattr(self.model, "semantic_injection_top_k", 5)
                    ):
                        trigger_text = self.model.tokenizer.decode(row_ids, skip_special_tokens=False)
                        source_item_id = self.model._extract_trigger_item_id(trigger_text)
                        self.pending[batch_idx] = completion_ids + list(self.item_segment_ids)
                        self.pending_kinds[batch_idx] = "item"
                        self.pending_source_item_ids[batch_idx] = source_item_id
                        self.inserted_counts[batch_idx]["item"] += 1
                        self.model._interleave_auto_insert_debug.append(
                            {
                                "batch_idx": batch_idx,
                                "kind": "item",
                                "phase": phase,
                                "trigger": close_marker,
                                "insertion_mode": "framework_forced",
                                "source_item_id": source_item_id,
                                "completion_token_count": len(completion_ids),
                                "segment_token_count": len(self.item_segment_ids),
                            }
                        )
                    elif (
                        phase == 2
                        and bool(getattr(self.model, "enable_user_token_injection", True))
                        and self._is_step2_owner_item_name(row_ids, close_marker)
                        and self.inserted_counts[batch_idx]["user"]
                        < int(getattr(self.model, "semantic_injection_top_k", 5))
                    ):
                        trigger_text = self.model.tokenizer.decode(row_ids, skip_special_tokens=False)
                        source_item_id = self.model._extract_trigger_item_id(trigger_text)
                        self.pending[batch_idx] = completion_ids + list(self.user_segment_ids)
                        self.pending_kinds[batch_idx] = "user"
                        self.pending_source_item_ids[batch_idx] = source_item_id
                        self.inserted_counts[batch_idx]["user"] += 1
                        self.model._interleave_auto_insert_debug.append(
                            {
                                "batch_idx": batch_idx,
                                "kind": "user",
                                "phase": phase,
                                "trigger": close_marker,
                                "insertion_mode": "framework_forced",
                                "source_item_id": source_item_id,
                                "completion_token_count": len(completion_ids),
                                "segment_token_count": len(self.user_segment_ids),
                            }
                        )
                    # Reserve the complete forced segment so the same closing
                    # tag cannot be interpreted as a new trigger while the
                    # framework-owned wrapper is being emitted.
                    self.last_trigger_end[batch_idx] = close_end + len(self.pending[batch_idx])

            if self.pending[batch_idx]:
                forced_token_id = int(self.pending[batch_idx].pop(0))
                scores[batch_idx].fill_(torch.finfo(scores.dtype).min)
                scores[batch_idx, forced_token_id] = 0
                self.model._set_expected_interleave_token(
                    batch_idx,
                    forced_token_id,
                    self.pending_kinds[batch_idx],
                    self.pending_source_item_ids[batch_idx],
                )
                if not self.pending[batch_idx]:
                    self.pending_kinds[batch_idx] = None
                    self.pending_source_item_ids[batch_idx] = None

        return scores


class LightGCNEncoder(nn.Module):
    """
    LightGCN encoder used by graph injection and recommendation losses.
    """
    def __init__(self, num_users, num_items, dim, n_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.dim = dim
        self.n_layers = n_layers
        
        self.embedding_user = nn.Embedding(num_users, dim)
        self.embedding_item = nn.Embedding(num_items, dim)
        
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        nn.init.normal_(self.embedding_item.weight, std=0.1)

    def forward(self, adj_sparse_tensor):
        orig_dtype = self.embedding_user.weight.dtype

        # Run message passing in fp32 for stability, then cast back to the model dtype.
        all_embs = torch.cat([self.embedding_user.weight, self.embedding_item.weight])

        with torch.autocast(device_type='cuda', enabled=False):
            all_embs_fp32 = all_embs.to(torch.float32)
            adj_fp32 = adj_sparse_tensor.to(torch.float32)
            embs = [all_embs_fp32]

            for layer in range(self.n_layers):
                all_embs_fp32 = torch.sparse.mm(adj_fp32, all_embs_fp32)
                embs.append(all_embs_fp32)

            embs = torch.stack(embs, dim=1)
            light_out = torch.mean(embs, dim=1)

        light_out = light_out.to(orig_dtype)

        users_emb, items_emb = torch.split(light_out, [self.num_users, self.num_items])
        
        return users_emb, items_emb


class FrozenCFEncoder(LightGCNEncoder):
    """Frozen CF tables with historical parameter names for PEFT/export."""
    def forward(self, adj_sparse_tensor=None):
        return self.embedding_user.weight, self.embedding_item.weight


@dataclass
class InterleaveCausalLMOutputWithPast(CausalLMOutputWithPast):
    recommendation_util_loss: Optional[torch.FloatTensor] = None
    recommendation_util_loss_weighted: Optional[torch.FloatTensor] = None
    recommendation_util_query_count: Optional[torch.FloatTensor] = None
    evidence_diagnostics: Optional[dict] = None
    interleave_payload_diagnostics: Optional[dict] = None
    sasrec_rank_queries: Optional[torch.Tensor] = None
    num_added_tokens: Optional[int] = None
    new_input_ids: Optional[torch.LongTensor] = None
    new_attention_mask: Optional[torch.Tensor] = None
    interleave_cache: Optional[dict] = None
    generation_logit_indices: Optional[torch.LongTensor] = None
    last_hidden_state: Optional[torch.FloatTensor] = None
    lm_loss: Optional[torch.FloatTensor] = None
    lm_loss_weighted: Optional[torch.FloatTensor] = None
    recommendation_valid_sample_count: Optional[torch.FloatTensor] = None
    recommendation_query_kept_count: Optional[torch.FloatTensor] = None
    recommendation_dummy_zero_flag: Optional[torch.FloatTensor] = None
    recommendation_negative_stats: Optional[dict] = None
    recommendation_bpr_query_count: Optional[torch.FloatTensor] = None
    recommendation_full_item_ce_query_count: Optional[torch.FloatTensor] = None
    recommendation_infonce_query_count: Optional[torch.FloatTensor] = None
    recommendation_bpr_loss: Optional[torch.FloatTensor] = None
    recommendation_bpr_loss_weighted: Optional[torch.FloatTensor] = None
    recommendation_full_item_ce_loss: Optional[torch.FloatTensor] = None
    recommendation_full_item_ce_loss_weighted: Optional[torch.FloatTensor] = None
    recommendation_ce_per_example: Optional[torch.FloatTensor] = None
    recommendation_ce_valid_mask: Optional[torch.BoolTensor] = None
    interleave_payload_rms: Optional[torch.FloatTensor] = None
    recommendation_infonce_loss: Optional[torch.FloatTensor] = None
    recommendation_infonce_loss_weighted: Optional[torch.FloatTensor] = None
    segt_valid_sample_count: Optional[torch.FloatTensor] = None
    segt_infonce_loss: Optional[torch.FloatTensor] = None
    segt_cos_loss: Optional[torch.FloatTensor] = None
    segt_recognition_loss: Optional[torch.FloatTensor] = None
    segt_recognition_loss_weighted: Optional[torch.FloatTensor] = None
    segt_category_loss: Optional[torch.FloatTensor] = None
    segt_category_loss_weighted: Optional[torch.FloatTensor] = None
    segt_total_loss: Optional[torch.FloatTensor] = None
    segt_category_valid_answer_count: Optional[torch.FloatTensor] = None
    generated_replay_cache_hit_count: Optional[torch.FloatTensor] = None
    generated_replay_cache_miss_count: Optional[torch.FloatTensor] = None
    generated_replay_failure_count: Optional[torch.FloatTensor] = None
    generated_replay_hidden_cache_hit_count: Optional[torch.FloatTensor] = None
    generated_replay_hidden_cache_miss_count: Optional[torch.FloatTensor] = None
    generated_replay_hidden_cache_disabled_count: Optional[torch.FloatTensor] = None
    generated_replay_hidden_cache_failure_count: Optional[torch.FloatTensor] = None
    ranking_topk_item_ids: Optional[torch.LongTensor] = None
    ranking_topk_scores: Optional[torch.FloatTensor] = None


class _CollabRMSGate(nn.Module):
    def __init__(self, init_scale: float = 0.05, max_scale: float = 2.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([float(init_scale)], dtype=torch.float32))
        self.max_scale = float(max_scale)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_f = h.float()
        rms = h_f.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        g = self.scale.float().clamp(0.0, self.max_scale)
        return (h_f * (g / rms)).to(dtype=h.dtype)


class Qwen35ForRecommendation(EvidenceUtilMixin, EvidenceContrastiveMixin, Qwen3_5ForCausalLM):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    accepts_loss_kwargs = True
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        """Initialize Qwen3.5 plus graph injection and recommendation components."""
        super().__init__(config)

        import json
        import os
        import torch


        self.interleave_token_number = 1
        self.interleave_token = nn.Parameter(torch.zeros(self.interleave_token_number, config.hidden_size))
        # Step 3 reuses the textual <|item_emb|> id, but its runtime payload is a
        # dedicated global readout vector rather than a target-item graph embedding.
        self.step3_query_token = nn.Embedding(1, config.hidden_size)
        nn.init.zeros_(self.step3_query_token.weight)
        self.enable_step3_query_token = bool(getattr(config, "enable_step3_query_token", False))
        self.train_step3_query_token = False

        self.item_emb_token = "<|item_emb|>"
        self.user_emb_token = "<|user_emb|>"
        self.semantic_emb_token = "<|semantic_emb|>"  # Retained for SEGT only; not used by interleave injection.
        self.collab_emb_token = "<|collab_emb|>"  # Legacy token; not used by interleave injection.
        self.align_pad_token = "<|align_pad|>"
        self.summary_emb_token = "<|summary_emb|>"
        self.item_emb_id = None
        self.user_emb_id = None
        self.semantic_emb_id = None
        self.collab_emb_id = None
        self.align_pad_id = None
        self.summary_emb_id = None
        self._special_token_ids_ready = False
        self.semantic_injection_top_k = int(os.environ.get("SEMANTIC_INJECTION_TOP_K", 5))

        self.disable_collaborative = os.environ.get("DISABLE_COLLABORATIVE", "0") == "1"
        if self.disable_collaborative:
            logger.info("😫 Collaborative injection disabled via DISABLE_COLLABORATIVE=1.")
        else:
            logger.info("🤗 Collaborative injection enabled.")
        self.disable_item_injection = os.environ.get("DISABLE_ITEM_INJECTION", "0") == "1"
        if self.disable_item_injection:
            logger.info("😨 Item embedding injection disabled via DISABLE_ITEM_INJECTION=1.")
        else:
            logger.info("😋 Item embedding injection enabled.")
        self.enable_item_token_injection = os.environ.get("ENABLE_ITEM_TOKEN_INJECTION", "1") != "0"
        self.enable_user_token_injection = os.environ.get("ENABLE_USER_TOKEN_INJECTION", "1") != "0"
        self.zero_item_interleave_payload = os.environ.get("ZERO_ITEM_INTERLEAVE_PAYLOAD", "0") == "1"
        self.zero_user_interleave_payload = os.environ.get("ZERO_USER_INTERLEAVE_PAYLOAD", "0") == "1"
        self.enable_graph_injection = True
        self.auto_interleave_wrapper_insertion = os.environ.get(
            "DISABLE_AUTO_INTERLEAVE_WRAPPER_INSERTION", "0"
        ) != "1"
        self._interleave_generation_active = False
        self._interleave_generation_cache = None
        self._interleave_expected_decode_token_ids = None
        self._interleave_expected_decode_kinds = None
        self._interleave_expected_decode_source_item_ids = None
        self._interleave_generation_controller = None
        self._generated_replay_context_active = False
        self._generated_replay_fast_wrapper_scan_active = False
        self._generated_replay_detailed_debug_enabled = True

        def _load_json_if_exists(path_str):
            import json

            if not path_str or not os.path.exists(path_str):
                return None
            try:
                with open(path_str, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as exc:
                logger.warning("Failed to load graph metadata from %s: %s", path_str, exc)
                return None

        default_graph_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "data_ms")
        )
        current_graph_root = os.environ.get("GRAPH_DATA_ROOT", default_graph_root).strip() or default_graph_root
        graph_export_root = os.environ.get("GRAPH_EXPORT_ROOT", "").strip()
        if graph_export_root:
            normalized_graph_export_root = os.path.normpath(graph_export_root)
            if normalized_graph_export_root.endswith(os.path.normpath("baseline_exports/ml1m/project_rating_ge3_v1")):
                raise ValueError(
                    "GRAPH_EXPORT_ROOT points to deprecated graph export "
                    f"{graph_export_root!r}. Current train/eval must use the LOO graph at "
                    f"{os.path.join(current_graph_root, 'norm_adj.pt')} or set GRAPH_ADJ_PATH explicitly."
                )
        explicit_adj_path = os.environ.get("GRAPH_ADJ_PATH", "").strip()
        explicit_meta_path = os.environ.get("GRAPH_META_PATH", "").strip()

        graph_adj_candidates = []
        if explicit_adj_path:
            graph_adj_candidates.append(explicit_adj_path)
        if graph_export_root:
            graph_adj_candidates.append(os.path.join(graph_export_root, "official_protocol", "norm_adj.pt"))
        graph_adj_candidates.append(os.path.join(current_graph_root, "norm_adj.pt"))

        resolved_adj_path = ""
        for candidate in graph_adj_candidates:
            if candidate and os.path.exists(candidate):
                resolved_adj_path = candidate
                break
        if not resolved_adj_path and explicit_adj_path:
            resolved_adj_path = explicit_adj_path

        graph_meta_candidates = []
        if explicit_meta_path:
            graph_meta_candidates.append(explicit_meta_path)
        if resolved_adj_path:
            graph_meta_candidates.append(os.path.splitext(resolved_adj_path)[0] + ".meta.json")
        if graph_export_root:
            graph_meta_candidates.append(os.path.join(graph_export_root, "official_protocol", "norm_adj.meta.json"))
            graph_meta_candidates.append(os.path.join(graph_export_root, "manifest.json"))

        self.graph_metadata = None
        self.graph_metadata_path = ""
        for candidate in graph_meta_candidates:
            payload = _load_json_if_exists(candidate)
            if isinstance(payload, dict):
                self.graph_metadata = payload
                self.graph_metadata_path = candidate
                break

        default_num_users = 6040
        default_num_items = 3883
        if isinstance(self.graph_metadata, dict):
            default_num_users = int(self.graph_metadata.get("num_user_nodes", default_num_users))
            default_num_items = int(self.graph_metadata.get("num_item_nodes", default_num_items))

        self.num_users = int(os.environ.get("NUM_USERS", default_num_users))
        self.num_items = int(os.environ.get("NUM_ITEMS", default_num_items))
        self.lightgcn_dim = 128
        self.lightgcn_layers = int(os.environ.get("LIGHTGCN_LAYERS", 3))
        self.cf_backend = getattr(config, "cf_backend", "lightgcn")
        self.sasrec_evidence = None
        if self.cf_backend not in ("lightgcn", "bert4rec", "sasrec"):
            raise ValueError(f"Unknown CF backend: {self.cf_backend}")
        encoder_class = LightGCNEncoder if self.cf_backend == "lightgcn" else FrozenCFEncoder
        if getattr(config, "sasrec_gate", False):
            self.recommendation_sasrec_gate = SASRecGate(config.hidden_size, self.lightgcn_dim)
        self.lightgcn_encoder = encoder_class(
            num_users=self.num_users,
            num_items=self.num_items,
            dim=self.lightgcn_dim,
            n_layers=self.lightgcn_layers
        )
        lightgcn_pretrain_path = os.environ.get("LIGHTGCN_PRETRAIN_PATH", "").strip()
        if lightgcn_pretrain_path and self.cf_backend == "lightgcn":
            self.load_lightgcn_pretrain_checkpoint(lightgcn_pretrain_path)

        semantic_item_embs_path = os.environ.get("SEMANTIC_ITEM_EMBS_PATH", "").strip()
        semantic_emb_dim = int(os.environ.get("SEMANTIC_EMB_DIM", 768))
        semantic_item_embs = torch.empty(0, dtype=torch.float32)
        if semantic_item_embs_path:
            if not os.path.exists(semantic_item_embs_path):
                raise FileNotFoundError(f"SEMANTIC_ITEM_EMBS_PATH does not exist: {semantic_item_embs_path}")
            try:
                try:
                    import numpy as np
                    from torch.serialization import safe_globals

                    numpy_safe_globals = [
                        np.core.multiarray._reconstruct,
                        np.ndarray,
                        np.dtype,
                        type(np.dtype(np.float32)),
                        type(np.dtype(np.int64)),
                    ]
                    with safe_globals(numpy_safe_globals):
                        loaded_semantic = torch.load(semantic_item_embs_path, map_location="cpu", weights_only=True)
                except ImportError:
                    loaded_semantic = torch.load(semantic_item_embs_path, map_location="cpu", weights_only=True)
            except Exception as safe_load_exc:
                if os.environ.get("ALLOW_UNSAFE_SEMANTIC_EMB_LOAD", "0") == "1":
                    loaded_semantic = torch.load(semantic_item_embs_path, map_location="cpu", weights_only=False)
                else:
                    raise RuntimeError(
                        "Failed to safely load semantic item embeddings. Convert the file to a weights-only tensor "
                        "or set ALLOW_UNSAFE_SEMANTIC_EMB_LOAD=1 only if this local file is trusted. "
                        f"Path: {semantic_item_embs_path}"
                    ) from safe_load_exc
            if isinstance(loaded_semantic, dict):
                if "semantic_item_embs" in loaded_semantic:
                    loaded_tensor = loaded_semantic["semantic_item_embs"]
                elif "item_embs" in loaded_semantic:
                    loaded_tensor = loaded_semantic["item_embs"]
                elif "embeddings" in loaded_semantic and "ids" in loaded_semantic:
                    ids = [int(item_id) for item_id in loaded_semantic["ids"]]
                    embeddings = torch.as_tensor(loaded_semantic["embeddings"], dtype=torch.float32)
                    if embeddings.dim() != 2 or len(ids) != int(embeddings.shape[0]):
                        raise ValueError(
                            "Semantic embedding dict with ids/embeddings must have matching first dimension."
                        )
                    table = torch.zeros((self.num_items, int(embeddings.shape[1])), dtype=torch.float32)
                    for row_idx, item_id in enumerate(ids):
                        if 0 <= item_id < self.num_items:
                            table[item_id] = embeddings[row_idx]
                    loaded_tensor = table
                else:
                    raise ValueError(
                        "Semantic embedding checkpoint must be a tensor or contain semantic_item_embs/item_embs/ids+embeddings."
                    )
            else:
                loaded_tensor = loaded_semantic
            semantic_item_embs = torch.as_tensor(loaded_tensor, dtype=torch.float32).contiguous()
            if semantic_item_embs.dim() != 2:
                raise ValueError(
                    f"Semantic item embedding table must be 2D, got shape {tuple(semantic_item_embs.shape)}."
                )
            if int(semantic_item_embs.shape[0]) != int(self.num_items):
                raise ValueError(
                    f"Semantic item embedding table first dimension must equal num_items={self.num_items}, "
                    f"got {tuple(semantic_item_embs.shape)}."
                )
            semantic_emb_dim = int(semantic_item_embs.shape[1])
            logger.info(
                "Loaded semantic item embedding table from %s with shape=%s.",
                semantic_item_embs_path,
                tuple(semantic_item_embs.shape),
            )
        self.semantic_item_embs_path = semantic_item_embs_path
        self.semantic_emb_dim = semantic_emb_dim
        self.register_buffer("semantic_item_embs", semantic_item_embs, persistent=False)

        llm_item_embs_path = os.environ.get("SEGT_LLM_ITEM_EMBS_PATH", "").strip()
        llm_item_embs = torch.empty(0, dtype=torch.float32)
        if llm_item_embs_path:
            if not os.path.exists(llm_item_embs_path):
                raise FileNotFoundError(f"SEGT_LLM_ITEM_EMBS_PATH does not exist: {llm_item_embs_path}")
            try:
                loaded_llm_item_embs = torch.load(llm_item_embs_path, map_location="cpu", weights_only=True)
            except TypeError:
                loaded_llm_item_embs = torch.load(llm_item_embs_path, map_location="cpu")
            if isinstance(loaded_llm_item_embs, dict):
                if "llm_item_embs" in loaded_llm_item_embs:
                    loaded_llm_item_embs = loaded_llm_item_embs["llm_item_embs"]
                elif "item_embs" in loaded_llm_item_embs:
                    loaded_llm_item_embs = loaded_llm_item_embs["item_embs"]
                elif "embeddings" in loaded_llm_item_embs:
                    loaded_llm_item_embs = loaded_llm_item_embs["embeddings"]
                else:
                    raise ValueError("SEGT LLM item embedding checkpoint must contain llm_item_embs/item_embs/embeddings.")
            llm_item_embs = torch.as_tensor(loaded_llm_item_embs, dtype=torch.float32).contiguous()
            if llm_item_embs.dim() != 2:
                raise ValueError(f"SEGT LLM item embeddings must be 2D, got shape {tuple(llm_item_embs.shape)}.")
            if int(llm_item_embs.shape[0]) != int(self.num_items):
                raise ValueError(
                    f"SEGT LLM item embeddings first dimension must equal num_items={self.num_items}, "
                    f"got {tuple(llm_item_embs.shape)}."
                )
            if int(llm_item_embs.shape[1]) != int(config.hidden_size):
                raise ValueError(
                    f"SEGT LLM item embeddings hidden dimension must equal hidden_size={config.hidden_size}, "
                    f"got {tuple(llm_item_embs.shape)}."
                )
            logger.info(
                "Loaded SEGT LLM item embeddings from %s with shape=%s.",
                llm_item_embs_path,
                tuple(llm_item_embs.shape),
            )

        self.segt_llm_item_embs_path = llm_item_embs_path
        self.register_buffer("llm_item_embs", llm_item_embs, persistent=False)
        embed_weight_for_summary = self.model.embed_tokens.weight
        if getattr(embed_weight_for_summary, "is_meta", False):
            # During low_cpu_mem_usage/meta initialization, embed tokens have no data yet.
            # Materialize the frozen readout vector lazily after checkpoint weights are loaded.
            summary_emb_vector = torch.empty(0, dtype=torch.float32)
        else:
            summary_emb_vector = embed_weight_for_summary.detach().float().mean(dim=0).contiguous()
        self.register_buffer("summary_emb_vector", summary_emb_vector, persistent=False)
        self._summary_embedding_initialized = False

        self.semantic_proj = nn.Sequential(
            nn.Linear(self.semantic_emb_dim, config.hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
        )
        self.collab_proj = nn.Sequential(
            nn.Linear(self.lightgcn_dim, config.hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
        )
        collab_arch = getattr(config, "collab_proj_arch", "legacy")
        if collab_arch == "ln_rms":
            self.collab_proj = nn.Sequential(OrderedDict([
                ("0", self.collab_proj[0]), ("1", self.collab_proj[1]),
                ("layer_norm", nn.LayerNorm(config.hidden_size)), ("2", self.collab_proj[2]),
            ]))
        elif collab_arch == "linear_ln":
            self.collab_proj = nn.Sequential(OrderedDict([
                ("0", self.collab_proj[0]),
                ("layer_norm", nn.LayerNorm(config.hidden_size)),
            ]))
        elif collab_arch in ("linear_ln_rms_4tok", "linear_ln_rms_8tok"):
            _mult = 8 if collab_arch == "linear_ln_rms_8tok" else 4
            self.collab_proj = nn.Sequential(OrderedDict([
                ("in_norm", nn.LayerNorm(self.lightgcn_dim)),
                ("0", nn.Linear(self.lightgcn_dim, _mult * config.hidden_size, bias=False)),
                ("layer_norm", nn.LayerNorm(_mult * config.hidden_size)),
            ]))
        elif collab_arch == "linear_ln_rms_1tok_repeat4_gated":
            self.collab_proj = nn.Sequential(OrderedDict([
                ("in_norm", nn.LayerNorm(self.lightgcn_dim)),
                ("0", nn.Linear(self.lightgcn_dim, config.hidden_size, bias=False)),
                ("layer_norm", nn.LayerNorm(config.hidden_size)),
                ("rms_gate", _CollabRMSGate(init_scale=0.05, max_scale=2.0)),
            ]))

        # Legacy graph projection retained for old checkpoints. New semantic/collab injection does not use it.
        self.shared_graph_proj = nn.Sequential(
            nn.Linear(self.lightgcn_dim, config.hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size, bias=False),
        )
        self.gnn_injection_mode = os.environ.get("GNN_INJECTION_MODE", "anchor").strip().lower() or "anchor"
        self.graph_injection_scale = float(os.environ.get("GRAPH_INJECTION_SCALE", 1.0))
        self.gnn_bridge_text = ", "
        self._gnn_bridge_token_id = None
        self.gnn_injection_gate_init = float(os.environ.get("GNN_INJECTION_GATE_INIT", -4.0))
        self.graph_injection_gate = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.graph_injection_gate.weight, self.gnn_injection_gate_init)
        # Load the normalized adjacency matrix once and reuse it across steps.
        adj_path = resolved_adj_path or explicit_adj_path or os.path.join(current_graph_root, "norm_adj.pt")
        self.graph_adj_path = adj_path
        # External graph data are runtime attributes, not checkpoint buffers.
        # Accelerate cannot dispatch sparse buffers; meta loading can also
        # replace nonpersistent dense buffers with uninitialized storage.
        # Keep the source on CPU and materialize the graph explicitly below.
        self.norm_adj_matrix = None
        self._norm_adj_indices_cpu = None
        self._norm_adj_values_cpu = None
        self._norm_adj_size = None
        self._norm_adj_device_cache = None
        self._frozen_lightgcn_cache = None
        if os.path.exists(adj_path):
            try:
                # torch.load reconstructs sparse tensors with tensor factories;
                # override from_pretrained's surrounding torch.device("meta").
                with torch.device("cpu"):
                    loaded_norm_adj = torch.load(adj_path, map_location="cpu").coalesce()
                    self._norm_adj_size = tuple(loaded_norm_adj.shape)
                    self._norm_adj_indices_cpu = loaded_norm_adj.indices().detach().to(dtype=torch.long)
                    self._norm_adj_values_cpu = loaded_norm_adj.values().detach().to(dtype=torch.float32)
                empty_indices = torch.empty((2, 0), dtype=torch.long, device="cpu")
                empty_values = torch.empty((0,), dtype=torch.float32, device="cpu")
                self.norm_adj_matrix = torch.sparse_coo_tensor(
                    empty_indices,
                    empty_values,
                    self._norm_adj_size,
                    dtype=torch.float32,
                    device="cpu",
                ).coalesce()
                self.norm_adj_matrix.requires_grad = False
                logger.info(
                    "Loaded normalized adjacency matrix: shape=%s num_users=%s num_items=%s.",
                    tuple(self.norm_adj_matrix.shape),
                    self.num_users,
                    self.num_items,
                )
                if self.graph_metadata_path:
                    logger.info("Loaded graph metadata from %s.", self.graph_metadata_path)
            except Exception as e:
                logger.warning("Failed to load normalized adjacency matrix: %s", e)
        else:
            logger.warning("Normalized adjacency matrix not found at %s.", adj_path)



        self.interleave_token_id = None
        self.selected_token_id = None
        self.im_start_token_id = None
        

        # Load item titles used to materialize the candidate catalog for negative sampling.
        text_file_path = os.environ.get("ITEM_TEXTS_PATH", os.path.join(current_graph_root, "movie_descriptions.dat"))
        self.item_title_dict = {}
        
        if os.path.exists(text_file_path):
            with open(text_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("::")
                    if len(parts) >= 3:
                        item_id = parts[0]
                        title_text = parts[1].strip()
                        self.item_title_dict[item_id] = title_text
                        
            logger.info("Loaded MovieLens titles for %s items.", len(self.item_title_dict))
        else:
            logger.warning("MovieLens description file not found at %s. Item title mapping will be empty.", text_file_path)
        negative_sampling_targets_path = os.environ.get(
            "NEGATIVE_SAMPLING_TARGETS_PATH",
            os.path.join(current_graph_root, "ml1m_loo_train_interleave.json"),
        )
        self.negative_sampling_positives_loaded = False
        self.user_positive_items: Dict[int, set] = {}
        self.item_positive_users: Dict[int, set] = {}
        if os.path.exists(negative_sampling_targets_path):
            try:
                with open(negative_sampling_targets_path, "r", encoding="utf-8") as f:
                    negative_sampling_records = json.load(f)

                def _parse_item_id_from_text(value):
                    value_text = str(value or "").strip()
                    if not value_text:
                        return None
                    match = re.match(r"^\s*(\d+)\s*#", value_text)
                    if match:
                        return int(match.group(1))
                    if value_text.isdigit():
                        return int(value_text)
                    return None

                def _add_user_positive_item(user_id, item_id):
                    if item_id is None:
                        return
                    item_id = int(item_id)
                    if item_id < 0 or item_id >= int(self.num_items):
                        return
                    self.user_positive_items.setdefault(int(user_id), set()).add(item_id)
                    self.item_positive_users.setdefault(item_id, set()).add(int(user_id))

                if isinstance(negative_sampling_records, list):
                    for record in negative_sampling_records:
                        if not isinstance(record, dict):
                            continue

                        user_id_str = str(record.get("user_id", "")).strip()
                        target_item_str = str(record.get("target_item", "")).strip()
                        if not user_id_str:
                            continue

                        try:
                            user_id = int(user_id_str)
                        except (TypeError, ValueError):
                            continue

                        _add_user_positive_item(user_id, _parse_item_id_from_text(record.get("target_item_id")))
                        _add_user_positive_item(user_id, _parse_item_id_from_text(target_item_str))
                        for history_match in re.finditer(r"(?<!\d)(\d+)\s*#", str(record.get("historical_item_seq", ""))):
                            _add_user_positive_item(user_id, int(history_match.group(1)))

                self.negative_sampling_positives_loaded = isinstance(negative_sampling_records, list) and bool(self.user_positive_items)
                logger.info(
                    "Loaded negative sampling and neighbor positives from %s for %s users and %s items.",
                    negative_sampling_targets_path,
                    len(self.user_positive_items),
                    len(self.item_positive_users),
                )
            except Exception as exc:
                logger.warning(
                    "Failed to load negative sampling exclusions from %s: %s. "
                    "Falling back to excluding only the current target item.",
                    negative_sampling_targets_path,
                    exc,
                )
        else:
            logger.warning(
                "Negative sampling exclusions file not found at %s. "
                "Falling back to excluding only the current target item.",
                negative_sampling_targets_path,
            )
        self.all_catalog_item_ids = sorted(int(item_id) for item_id in self.item_title_dict.keys())
                
        # Retain these legacy scalars for compatibility with older checkpoints.
        self.logit_scale_init_value = 2.65926
        self.grad_scaler = 20
        self.logit_scale = nn.Parameter(torch.tensor([self.logit_scale_init_value / self.grad_scaler]))
        self.pos_weight = True
        
        # Single query projection and I-LLMRec-style dual query/item towers.
        self.recommendation_single_query_proj = nn.Sequential(
            OrderedDict(
                [
                    ("0", nn.Linear(config.hidden_size, config.hidden_size, bias=False)),
                    ("1", nn.GELU()),
                    ("layer_norm", nn.LayerNorm(config.hidden_size)),
                    ("2", nn.Linear(config.hidden_size, self.lightgcn_dim, bias=False)),
                ]
            )
        )
        self.recommendation_proj_dim = 512
        self.recommendation_dual_query_proj = nn.Sequential(
            nn.Linear(config.hidden_size, self.recommendation_proj_dim * 2),
            nn.LayerNorm(self.recommendation_proj_dim * 2),
            nn.ReLU(),
            nn.Linear(self.recommendation_proj_dim * 2, self.recommendation_proj_dim),
        )
        self.recommendation_dual_item_proj = nn.Sequential(
            nn.Linear(self.lightgcn_dim, self.recommendation_proj_dim * 2),
            nn.LayerNorm(self.recommendation_proj_dim * 2),
            nn.ReLU(),
            nn.Linear(self.recommendation_proj_dim * 2, self.recommendation_proj_dim),
        )
        self.recommendation_infonce_proj = nn.Sequential(
            OrderedDict(
                [
                    ("0", nn.Linear(config.hidden_size, config.hidden_size, bias=False)),
                    ("1", nn.GELU()),
                    ("layer_norm", nn.LayerNorm(config.hidden_size)),
                    ("2", nn.Linear(config.hidden_size, self.lightgcn_dim, bias=False)),
                ]
            )
        )
        self.enable_recommendation_train = False
        self.prompt_candidate_pool_size = 0
        self.enable_recommendation_eval = False
        self.enable_bpr_loss = False
        self.enable_full_item_ce_loss = False
        self.enable_infonce_loss = False
        self.train_llm_lora = False
        self.train_lightgcn_encoder = True
        self.enable_lm_loss = True
        self.lm_loss_weight = 1.0
        self.enable_segt_train = False
        self.segt_infonce_temperature = float(os.environ.get("SEGT_INFONCE_TEMPERATURE", 0.07))
        self.segt_cos_loss_weight = float(os.environ.get("SEGT_COS_LOSS_WEIGHT", 0.1))
        self.segt_recognition_loss_weight = float(os.environ.get("SEGT_RECOGNITION_LOSS_WEIGHT", 1.0))
        self.segt_category_loss_weight = float(os.environ.get("SEGT_CATEGORY_LOSS_WEIGHT", 1.0))
        try:
            self.segt_yes_token_ids = [int(token_id) for token_id in json.loads(os.environ.get("SEGT_YES_TOKEN_IDS", "[]"))]
        except Exception:
            self.segt_yes_token_ids = []
        try:
            self.segt_no_token_ids = [int(token_id) for token_id in json.loads(os.environ.get("SEGT_NO_TOKEN_IDS", "[]"))]
        except Exception:
            self.segt_no_token_ids = []
        self.recommendation_projection_mode = str(
            getattr(config, "recommendation_projection_mode", getattr(config, "bpr_projection_mode", "dual"))
        ).lower()
        self.recommendation_query_anchor = str(getattr(config, "recommendation_query_anchor", "eos")).lower()
        self.recommendation_train_query_source = str(getattr(config, "recommendation_train_query_source", "teacher_forced_label")).lower()
        self._recommendation_query_anchor_patterns: Optional[Tuple[List[int], List[int]]] = None
        self.bpr_loss_weight = 0.0
        self.full_item_ce_loss_weight = 0.0
        self.full_item_ce_temperature = 0.07
        self.infonce_loss_weight = 0.0
        self.infonce_temperature = 1.0
        self.infonce_projection_mode = str(getattr(config, "infonce_projection_mode", "separate")).lower()
        # Workflow routes runtime options only to modules already owning the
        # attribute. Without these defaults an ECL YAML silently keeps plain CL.
        self.contrastive_loss_mode = "original"
        self.evidence_contrastive_scope = "item_and_user"
        self.evidence_contrastive_interval = 1
        self.recommendation_negative_sampling = "fixed_num"
        self.in_batch_negative_filter = "next_item_only"
        self.in_batch_sampling_strategy = "target_only"
        self.bpr_num_negatives = 1
        self.bpr_negative_chunk_size = 0
        self.infonce_num_negatives = 10
        self._recommendation_item_table_cache: Optional[torch.Tensor] = None
        self._latest_train_recommendation_debug: Dict[str, Dict[str, Union[str, int, bool]]] = {}
        self.interleave_decode_window = max(16, int(os.environ.get("INTERLEAVE_DECODE_WINDOW", 96)))

    def _init_weights(self, module):
        super()._init_weights(module)
        # Direct Parameters added outside the native decoder also need materializing
        # when from_pretrained creates missing recommendation weights on meta.
        if isinstance(module, Qwen35ForRecommendation) and hasattr(module, "interleave_token"):
            nn.init.zeros_(module.interleave_token)
            nn.init.constant_(module.logit_scale, module.logit_scale_init_value / module.grad_scaler)

    def get_input_embeddings(self):
        """Return the input token embedding module used by the decoder."""
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        """Replace the input token embedding module."""
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        """Return the LM head that projects hidden states to vocabulary logits."""
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        """Replace the LM head projection layer."""
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        """Swap the wrapped Qwen decoder module."""
        self.model = decoder

    def get_decoder(self):
        """Return the wrapped Qwen decoder module."""
        return self.model

    def load_lightgcn_pretrain_checkpoint(self, lightgcn_pretrain_path: Optional[str] = None) -> bool:
        """Load pretrained LightGCN weights, including meta-tensor-safe assignment during model init."""
        if self.cf_backend != "lightgcn":
            raise ValueError("Cannot overwrite BERT4Rec CF tables with a LightGCN checkpoint")
        if lightgcn_pretrain_path is None:
            lightgcn_pretrain_path = os.environ.get("LIGHTGCN_PRETRAIN_PATH", "").strip()
        else:
            lightgcn_pretrain_path = str(lightgcn_pretrain_path).strip()

        if not lightgcn_pretrain_path:
            return False
        if not os.path.exists(lightgcn_pretrain_path):
            raise FileNotFoundError(f"LIGHTGCN_PRETRAIN_PATH does not exist: {lightgcn_pretrain_path}")
        if not hasattr(self, "lightgcn_encoder"):
            raise AttributeError("Cannot load LightGCN pretrain checkpoint before lightgcn_encoder is initialized.")

        checkpoint = torch.load(lightgcn_pretrain_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            if isinstance(checkpoint.get("lightgcn_encoder_state_dict"), dict):
                lightgcn_state_dict = checkpoint["lightgcn_encoder_state_dict"]
            elif isinstance(checkpoint.get("model_state_dict"), dict):
                lightgcn_state_dict = checkpoint["model_state_dict"]
            else:
                lightgcn_state_dict = checkpoint
        else:
            raise TypeError(f"Unsupported LightGCN pretrain checkpoint type: {type(checkpoint).__name__}")

        normalized_state_dict = {}
        for key, value in lightgcn_state_dict.items():
            normalized_key = str(key)
            if normalized_key.startswith("lightgcn_encoder."):
                normalized_key = normalized_key[len("lightgcn_encoder.") :]
            if normalized_key == "user_embedding.weight":
                normalized_key = "embedding_user.weight"
            elif normalized_key == "item_embedding.weight":
                normalized_key = "embedding_item.weight"
            normalized_state_dict[normalized_key] = value

        lightgcn_modules = []
        seen_module_ids = set()

        def _append_lightgcn_module(module):
            if module is None:
                return
            # ModulesToSaveWrapper forwards arbitrary attribute lookups to its
            # underlying module. Treating the wrapper itself as a LightGCN
            # encoder makes load_state_dict expect PEFT-prefixed keys such as
            # ``original_module.embedding_user.weight``. Load each concrete
            # module below instead.
            if hasattr(module, "original_module") and hasattr(module, "modules_to_save"):
                return
            module_id = id(module)
            if module_id in seen_module_ids:
                return
            if hasattr(module, "embedding_user") and hasattr(module, "embedding_item"):
                lightgcn_modules.append(module)
                seen_module_ids.add(module_id)

        encoder_module = self.lightgcn_encoder
        _append_lightgcn_module(encoder_module)
        _append_lightgcn_module(getattr(encoder_module, "original_module", None))
        modules_to_save = getattr(encoder_module, "modules_to_save", None)
        active_adapter = getattr(encoder_module, "active_adapter", None)
        if modules_to_save is not None:
            if isinstance(active_adapter, str) and active_adapter in modules_to_save:
                _append_lightgcn_module(modules_to_save[active_adapter])
            for _, saved_module in modules_to_save.items():
                _append_lightgcn_module(saved_module)

        if not lightgcn_modules:
            raise AttributeError(
                "Could not find a concrete LightGCN encoder module under self.lightgcn_encoder. "
                f"Found wrapper type: {type(encoder_module).__name__}."
            )

        shape_reference_module = lightgcn_modules[0]
        expected_shapes = {
            "embedding_user.weight": tuple(shape_reference_module.embedding_user.weight.shape),
            "embedding_item.weight": tuple(shape_reference_module.embedding_item.weight.shape),
        }
        for key, expected_shape in expected_shapes.items():
            if key not in normalized_state_dict:
                raise KeyError(f"LightGCN pretrain checkpoint missing key {key!r}: {lightgcn_pretrain_path}")
            actual_shape = tuple(normalized_state_dict[key].shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"LightGCN pretrain checkpoint shape mismatch for {key}: "
                    f"expected {expected_shape}, got {actual_shape}. Path: {lightgcn_pretrain_path}"
                )

        for target_module in lightgcn_modules:
            has_meta_params = any(getattr(param, "is_meta", False) for param in target_module.parameters())
            try:
                target_module.load_state_dict(
                    normalized_state_dict,
                    strict=True,
                    assign=has_meta_params,
                )
            except TypeError:
                if has_meta_params:
                    logger.info(
                        "Deferring pretrained LightGCN encoder load until parameters are materialized: %s.",
                        lightgcn_pretrain_path,
                    )
                    return False
                target_module.load_state_dict(normalized_state_dict, strict=True)

        remaining_meta_params = []
        for module_idx, target_module in enumerate(lightgcn_modules):
            for name, param in target_module.named_parameters():
                if getattr(param, "is_meta", False):
                    remaining_meta_params.append(f"module{module_idx}.{name}")
        if remaining_meta_params:
            logger.info(
                "Deferring pretrained LightGCN encoder load because parameters are still meta: %s. Path: %s.",
                remaining_meta_params,
                lightgcn_pretrain_path,
            )
            return False

        logger.info(
            "Loaded pretrained LightGCN encoder from %s into %s module(s).",
            lightgcn_pretrain_path,
            len(lightgcn_modules),
        )
        self._frozen_lightgcn_cache = None
        self._recommendation_item_table_cache = None
        return True

    def _ensure_special_token_ids(self):
        """Resolve recommendation-specific placeholder token ids from the active tokenizer once."""
        if getattr(self, "_special_token_ids_ready", False):
            return

        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None:
            return

        if not self._summary_embedding_initialized:
            embedding_weight = self.get_input_embeddings().weight
            if embedding_weight.device.type != "meta":
                # First use may occur during generated replay's inference_mode.
                # This registered buffer is later broadcast in DDP training,
                # so it must remain a normal tensor that supports in-place sync.
                with torch.inference_mode(False), torch.no_grad():
                    self.summary_emb_vector = embedding_weight.detach().float().mean(dim=0).contiguous()
                self._summary_embedding_initialized = True

        def _resolve_token_id(token: str) -> int:
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is None:
                raise ValueError(f"Tokenizer failed to resolve token: {token}")

            unk_token_id = getattr(tokenizer, "unk_token_id", None)
            if unk_token_id is not None and token_id == unk_token_id and token != tokenizer.unk_token:
                raise ValueError(f"Tokenizer has not registered special token: {token}")

            return int(token_id)

        try:
            self.item_emb_id = _resolve_token_id(self.item_emb_token)
        except ValueError:
            self.item_emb_id = None
        try:
            self.user_emb_id = _resolve_token_id(self.user_emb_token)
        except ValueError:
            self.user_emb_id = None
        try:
            self.semantic_emb_id = _resolve_token_id(self.semantic_emb_token)
        except ValueError:
            self.semantic_emb_id = None
        try:
            self.collab_emb_id = _resolve_token_id(self.collab_emb_token)
        except ValueError:
            self.collab_emb_id = None
        self.align_pad_id = _resolve_token_id(self.align_pad_token)
        try:
            self.summary_emb_id = _resolve_token_id(self.summary_emb_token)
        except ValueError:
            self.summary_emb_id = None
        self.im_start_token_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self._special_token_ids_ready = True

    def _get_align_pad_embedding(self, device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        """Fetch the embedding vector for the alignment padding token on the target device and dtype."""
        self._ensure_special_token_ids()
        return self.model.embed_tokens(
            torch.tensor([self.align_pad_id], dtype=torch.long, device=device)
        ).to(device=device, dtype=target_dtype)

    def _summary_emb_placeholder_mask(self, input_ids: torch.LongTensor) -> torch.Tensor:
        self._ensure_special_token_ids()
        if self.summary_emb_id is None:
            return torch.zeros_like(input_ids, dtype=torch.bool)
        return input_ids == int(self.summary_emb_id)

    def _get_summary_emb_vector(self, device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        summary_vector = getattr(self, "summary_emb_vector", None)
        if (
            not torch.is_tensor(summary_vector)
            or summary_vector.numel() == 0
            or getattr(summary_vector, "is_meta", False)
        ):
            embed_weight = self.model.embed_tokens.weight
            if getattr(embed_weight, "is_meta", False):
                raise RuntimeError("Cannot initialize <|summary_emb|> readout vector while embed_tokens is still meta.")
            with torch.inference_mode(False), torch.no_grad():
                summary_vector = embed_weight.detach().float().mean(dim=0).contiguous()
                self.summary_emb_vector = summary_vector.cpu()
        return summary_vector.to(device=device, dtype=target_dtype).view(1, -1)

    def initialize_step3_query_token(self, tokenizer=None) -> None:
        """Initialize the Step 3 readout from the ordinary item-token embedding once."""
        if tokenizer is not None:
            self.tokenizer = tokenizer
        if bool(getattr(self.config, "step3_query_token_initialized", False)):
            return

        self._ensure_special_token_ids()
        if self.item_emb_id is None:
            raise RuntimeError("Cannot initialize Step 3 query token because <|item_emb|> is unresolved.")
        source = self.model.embed_tokens.weight[int(self.item_emb_id)].detach().float()
        module = self.step3_query_token
        candidate_modules = []
        if isinstance(module, nn.Embedding):
            candidate_modules.append(module)
        original_module = getattr(module, "original_module", None)
        if isinstance(original_module, nn.Embedding):
            candidate_modules.append(original_module)
        modules_to_save = getattr(module, "modules_to_save", None)
        if modules_to_save is not None:
            candidate_modules.extend(saved for saved in modules_to_save.values() if isinstance(saved, nn.Embedding))
        if not candidate_modules:
            raise RuntimeError("Step 3 query token is not backed by an nn.Embedding module.")
        with torch.no_grad():
            for candidate in candidate_modules:
                candidate.weight[0].copy_(source.to(device=candidate.weight.device, dtype=candidate.weight.dtype))
        self.config.step3_query_token_initialized = True
        self.config.enable_step3_query_token = bool(getattr(self, "enable_step3_query_token", False))

    def _get_step3_query_payload(self, device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        module = self._resolve_runtime_forward_module(self.step3_query_token)
        if not isinstance(module, nn.Embedding):
            raise RuntimeError("Step 3 query token runtime module is not nn.Embedding.")
        index = torch.zeros(1, dtype=torch.long, device=module.weight.device)
        return module(index).to(device=device, dtype=target_dtype)

    def _get_gnn_injection_mode(self) -> str:
        """Return the active graph injection mode."""
        mode = str(getattr(self, "gnn_injection_mode", "anchor")).strip().lower() or "anchor"
        if mode not in {"anchor", "bridge", "direct", "zero"}:
            raise ValueError("`gnn_injection_mode` must be one of `anchor`, `bridge`, `direct`, or `zero`.")
        if mode == "zero":
            raise ValueError("Payload-zero ablations are retired; remove disabled wrappers and tokens.")
        return mode

    def _is_interleave_payload_zeroed(self, kind: Optional[str] = None) -> bool:
        """Return whether a graph payload kind is ablated to an exact zero vector."""
        if kind == "query":
            return False
        if self._get_gnn_injection_mode() == "zero":
            return kind in {None, "item", "user"}
        if kind == "item":
            if bool(getattr(self, "zero_item_interleave_payload", False)):
                raise ValueError("zero_item_interleave_payload is retired; remove item wrappers instead.")
        if kind == "user":
            if bool(getattr(self, "zero_user_interleave_payload", False)):
                raise ValueError("zero_user_interleave_payload is retired; remove user wrappers instead.")
        return False

    def _apply_interleave_payload_mode(
        self, payload_embs: torch.Tensor, kind: Optional[str] = None
    ) -> torch.Tensor:
        """Apply item/user ablation after projection without changing token positions."""
        if self._is_interleave_payload_zeroed(kind):
            return payload_embs * 0.0
        return payload_embs

    def _annotate_interleave_payload_mode(
        self, debug_record: Dict[str, object], payload_embs: torch.Tensor, kind: str
    ) -> None:
        """Attach per-payload ablation facts used by train/eval injection audits."""
        zeroed = self._is_interleave_payload_zeroed(kind)
        debug_record["payload_zeroed"] = bool(zeroed)
        debug_record["payload_mode"] = "zero" if zeroed else self._get_gnn_injection_mode()
        debug_record["payload_abs_max_after_mode"] = (
            0.0 if payload_embs.numel() == 0 else float(payload_embs.detach().abs().max().item())
        )

    def _get_recommendation_projection_mode(self) -> str:
        """Return the active recommendation projection architecture."""
        mode = str(getattr(self, "recommendation_projection_mode", "dual")).strip().lower() or "dual"
        if mode not in {"single", "dual"}:
            raise ValueError("`recommendation_projection_mode` must be one of `single` or `dual`.")
        return mode

    def _get_infonce_projection_mode(self) -> str:
        """Return whether InfoNCE uses its own query head or the ranking query head."""
        mode = str(getattr(self, "infonce_projection_mode", "separate")).strip().lower() or "separate"
        if mode not in {"separate", "shared"}:
            raise ValueError("`infonce_projection_mode` must be one of `separate` or `shared`.")
        return mode

    def _get_recommendation_query_projection(self) -> nn.Module:
        """Select the query projection used by both training and ranking evaluation."""
        if self._get_recommendation_projection_mode() == "single":
            return self.recommendation_single_query_proj
        return self.recommendation_dual_query_proj

    def _project_query_features_for_ranking(
        self, hidden_states: torch.Tensor, target_dtype: torch.dtype
    ) -> torch.Tensor:
        return self._forward_float_module_with_aligned_dtype(
            self._get_recommendation_query_projection(), hidden_states.to(dtype=target_dtype)
        )

    def _get_bridge_token_id(self) -> int:
        """Resolve the real token used as both ANCHOR reference and BRIDGE token."""
        cached_id = getattr(self, "_gnn_bridge_token_id", None)
        if cached_id is not None:
            return int(cached_id)

        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None:
            self._gnn_bridge_token_id = 11
            return int(self._gnn_bridge_token_id)

        bridge_text = str(getattr(self, "gnn_bridge_text", ", "))
        bridge_ids = tokenizer.encode(bridge_text, add_special_tokens=False)
        if not bridge_ids:
            raise ValueError(f"Tokenizer failed to encode bridge token text: {bridge_text!r}")

        self._gnn_bridge_token_id = int(bridge_ids[0])
        return int(self._gnn_bridge_token_id)

    def _get_bridge_token_embedding(self, device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        """Fetch the real bridge/anchor token embedding on the requested device and dtype."""
        bridge_id = self._get_bridge_token_id()
        return self.model.embed_tokens(
            torch.tensor([bridge_id], dtype=torch.long, device=device)
        ).to(device=device, dtype=target_dtype)

    def _get_graph_injection_gate(self, device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        """Return the scalar ANCHOR residual gate."""
        gate_module = self._resolve_runtime_forward_module(self.graph_injection_gate)
        try:
            gate_weight = next(gate_module.parameters())
        except StopIteration:
            gate_weight = torch.tensor(
                float(getattr(self, "gnn_injection_gate_init", -4.0)),
                device=device,
                dtype=torch.float32,
            )

        return torch.sigmoid(gate_weight.reshape(()).to(device=device, dtype=torch.float32)).to(dtype=target_dtype)

    def _get_graph_injection_scale(self, device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        """Return the fixed multiplier applied to the projected graph residual."""
        scale = float(getattr(self, "graph_injection_scale", 1.0))
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError("`graph_injection_scale` must be finite and non-negative.")
        return torch.tensor(scale, device=device, dtype=target_dtype)

    def _build_graph_injection_payload(self, graph_embs: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        """Project graph embeddings and apply the configured injection mode."""
        projected_embs = self._project_graph_features_for_llm(graph_embs, target_dtype).contiguous()
        mode = self._get_gnn_injection_mode()
        if mode == "zero":
            return projected_embs * 0.0
        if mode in {"direct", "bridge"} or projected_embs.numel() == 0:
            return projected_embs

        anchor_emb = self._get_bridge_token_embedding(projected_embs.device, projected_embs.dtype)
        anchor_emb = anchor_emb.to(device=projected_embs.device, dtype=projected_embs.dtype).expand(projected_embs.shape[0], -1)
        gate = self._get_graph_injection_gate(projected_embs.device, projected_embs.dtype)
        scale = self._get_graph_injection_scale(projected_embs.device, projected_embs.dtype)
        return anchor_emb + gate * scale * projected_embs

    def _insert_bridge_tokens_after_placeholders(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        labels: Optional[torch.LongTensor],
        query_labels: Optional[torch.LongTensor],
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
    ) -> Tuple[
        torch.LongTensor,
        torch.Tensor,
        Optional[torch.LongTensor],
        Optional[torch.LongTensor],
        Optional[torch.Tensor],
        Optional[torch.LongTensor],
    ]:
        """Insert a real bridge token after each graph placeholder for BRIDGE training."""
        self._ensure_special_token_ids()
        bridge_id = self._get_bridge_token_id()
        batch_size, sequence_length = input_ids.shape
        device = input_ids.device
        embed_device = inputs_embeds.device
        embed_dtype = inputs_embeds.dtype

        tokenizer = getattr(self, "tokenizer", None)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = self.align_pad_id if self.align_pad_id is not None else 0

        bridge_embed = self._get_bridge_token_embedding(embed_device, embed_dtype).squeeze(0)
        pad_embed = self.model.embed_tokens(
            torch.tensor([int(pad_token_id)], dtype=input_ids.dtype, device=embed_device)
        ).to(device=embed_device, dtype=embed_dtype).squeeze(0)

        expanded_ids: List[torch.Tensor] = []
        expanded_embeds: List[torch.Tensor] = []
        expanded_labels: List[torch.Tensor] = []
        expanded_query_labels: List[torch.Tensor] = []
        expanded_masks: List[torch.Tensor] = []
        max_length = sequence_length

        for batch_idx in range(batch_size):
            row_ids: List[torch.Tensor] = []
            row_embeds: List[torch.Tensor] = []
            row_labels: List[torch.Tensor] = []
            row_query_labels: List[torch.Tensor] = []
            row_mask: List[torch.Tensor] = []

            for pos_idx in range(sequence_length):
                row_ids.append(input_ids[batch_idx, pos_idx])
                row_embeds.append(inputs_embeds[batch_idx, pos_idx])
                if labels is not None:
                    row_labels.append(labels[batch_idx, pos_idx])
                if query_labels is not None:
                    row_query_labels.append(query_labels[batch_idx, pos_idx])
                if attention_mask is not None:
                    row_mask.append(attention_mask[batch_idx, pos_idx])

                if int(input_ids[batch_idx, pos_idx].item()) != int(self.item_emb_id):
                    continue

                next_is_bridge = (
                    pos_idx + 1 < sequence_length
                    and int(input_ids[batch_idx, pos_idx + 1].item()) == int(bridge_id)
                )
                if next_is_bridge:
                    continue

                row_ids.append(torch.tensor(int(bridge_id), dtype=input_ids.dtype, device=device))
                row_embeds.append(bridge_embed)
                if labels is not None:
                    next_supervised = (
                        pos_idx + 1 < sequence_length
                        and int(labels[batch_idx, pos_idx + 1].detach().item()) != -100
                    )
                    row_labels.append(
                        torch.tensor(int(bridge_id) if next_supervised else -100, dtype=labels.dtype, device=labels.device)
                    )
                if query_labels is not None:
                    next_query_supervised = (
                        pos_idx + 1 < sequence_length
                        and int(query_labels[batch_idx, pos_idx + 1].detach().item()) != -100
                    )
                    row_query_labels.append(
                        torch.tensor(
                            int(bridge_id) if next_query_supervised else -100,
                            dtype=query_labels.dtype,
                            device=query_labels.device,
                        )
                    )
                if attention_mask is not None:
                    row_mask.append(torch.ones((), dtype=attention_mask.dtype, device=attention_mask.device))

            row_id_tensor = torch.stack(row_ids, dim=0)
            row_embed_tensor = torch.stack(row_embeds, dim=0)
            expanded_ids.append(row_id_tensor)
            expanded_embeds.append(row_embed_tensor)
            if labels is not None:
                expanded_labels.append(torch.stack(row_labels, dim=0))
            if query_labels is not None:
                expanded_query_labels.append(torch.stack(row_query_labels, dim=0))
            if attention_mask is not None:
                expanded_masks.append(torch.stack(row_mask, dim=0))
            max_length = max(max_length, int(row_id_tensor.shape[0]))

        padded_ids: List[torch.Tensor] = []
        padded_embeds: List[torch.Tensor] = []
        padded_labels: List[torch.Tensor] = []
        padded_query_labels: List[torch.Tensor] = []
        padded_masks: List[torch.Tensor] = []
        for batch_idx in range(batch_size):
            pad_length = max_length - int(expanded_ids[batch_idx].shape[0])
            padded_ids.append(
                nn.functional.pad(expanded_ids[batch_idx], (0, pad_length), value=int(pad_token_id))
            )
            if pad_length > 0:
                padded_embeds.append(
                    torch.cat(
                        [
                            expanded_embeds[batch_idx],
                            pad_embed.expand(pad_length, -1),
                        ],
                        dim=0,
                    )
                )
            else:
                padded_embeds.append(expanded_embeds[batch_idx])

            if labels is not None:
                padded_labels.append(nn.functional.pad(expanded_labels[batch_idx], (0, pad_length), value=-100))
            if query_labels is not None:
                padded_query_labels.append(
                    nn.functional.pad(expanded_query_labels[batch_idx], (0, pad_length), value=-100)
                )
            if attention_mask is not None:
                padded_masks.append(nn.functional.pad(expanded_masks[batch_idx], (0, pad_length), value=0))

        input_ids = torch.stack(padded_ids, dim=0)
        inputs_embeds = torch.stack(padded_embeds, dim=0)
        labels = torch.stack(padded_labels, dim=0) if labels is not None else None
        query_labels = torch.stack(padded_query_labels, dim=0) if query_labels is not None else None
        attention_mask = torch.stack(padded_masks, dim=0) if attention_mask is not None else None

        if position_ids is not None:
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
            else:
                position_ids = torch.arange(max_length, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)

        return input_ids, inputs_embeds, labels, query_labels, attention_mask, position_ids

    def _get_module_device(self, module: Optional[nn.Module], fallback: Optional[torch.device] = None) -> torch.device:
        """Infer the device of a module from its parameters or buffers."""
        if module is not None:
            try:
                return next(module.parameters()).device
            except StopIteration:
                try:
                    return next(module.buffers()).device
                except StopIteration:
                    pass

        if fallback is not None:
            return fallback

        return self.device

    def _get_module_dtype(self, module: Optional[nn.Module], fallback: torch.dtype) -> torch.dtype:
        """Infer the dtype of a module from its parameters or buffers."""
        if module is not None:
            try:
                return next(module.parameters()).dtype
            except StopIteration:
                try:
                    return next(module.buffers()).dtype
                except StopIteration:
                    pass

        return fallback

    def _resolve_runtime_forward_module(self, module: nn.Module) -> nn.Module:
        """Unwrap adapter wrappers so dtype alignment follows the module that actually runs."""
        current_module = module
        visited_module_ids = set()

        while isinstance(current_module, nn.Module):
            module_id = id(current_module)
            if module_id in visited_module_ids:
                break

            visited_module_ids.add(module_id)

            disable_adapters = bool(getattr(current_module, "disable_adapters", False))
            active_adapter = getattr(current_module, "active_adapter", None)
            modules_to_save = getattr(current_module, "modules_to_save", None)
            if (
                not disable_adapters
                and active_adapter is not None
                and isinstance(modules_to_save, nn.ModuleDict)
                and active_adapter in modules_to_save
            ):
                current_module = modules_to_save[active_adapter]
                continue

            original_module = getattr(current_module, "original_module", None)
            if disable_adapters and isinstance(original_module, nn.Module):
                current_module = original_module
                continue

            break

        return current_module

    def _forward_float_module_with_aligned_dtype(self, module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run a float projection module while aligning input dtype/device to each sub-layer."""
        runtime_module = self._resolve_runtime_forward_module(module)
        if isinstance(runtime_module, nn.Sequential):
            output = hidden_states
            for submodule in runtime_module:
                sub_device = self._get_module_device(submodule, fallback=output.device)
                sub_dtype = self._get_module_dtype(submodule, fallback=output.dtype)
                output = submodule(output.to(device=sub_device, dtype=sub_dtype))
            return output

        module_device = self._get_module_device(runtime_module, fallback=hidden_states.device)
        module_dtype = self._get_module_dtype(runtime_module, fallback=hidden_states.dtype)
        return runtime_module(hidden_states.to(device=module_device, dtype=module_dtype))

    @staticmethod
    def _require_finite(name: str, tensor: torch.Tensor) -> None:
        """Stop recommendation training immediately when a non-finite intermediate appears."""
        if torch.isfinite(tensor).all().item():
            return

        detached = tensor.detach().float()
        finite_mask = torch.isfinite(detached)
        finite_values = detached[finite_mask]
        finite_range = (
            f"min={finite_values.min().item():.6g}, max={finite_values.max().item():.6g}"
            if finite_values.numel() > 0
            else "no finite values"
        )
        raise FloatingPointError(
            f"Non-finite values detected in {name}: shape={tuple(tensor.shape)}, "
            f"dtype={tensor.dtype}, device={tensor.device}, "
            f"nonfinite_count={(~finite_mask).sum().item()}, {finite_range}."
        )

    def _get_embed_tokens_device(self) -> torch.device:
        """Return the device hosting the base token embedding table."""
        return self._get_module_device(self.model.embed_tokens, fallback=self.device)

    def _get_graph_device(self) -> torch.device:
        """Return the preferred device for LightGCN computation and graph feature usage."""
        return self._get_module_device(getattr(self, "lightgcn_encoder", None), fallback=self._get_embed_tokens_device())

    @torch.no_grad()
    def validate_graph_data(self) -> Dict[str, object]:
        """Fail before training/evaluation if runtime adjacency differs from disk."""
        path = Path(self.graph_adj_path)
        if not path.is_file():
            raise RuntimeError(f"Graph integrity check failed: missing adjacency {path}")
        with torch.device("cpu"):
            reference = torch.load(path, map_location="cpu").coalesce()
        expected_size = (self.num_users + self.num_items,) * 2
        if tuple(reference.shape) != expected_size or reference._nnz() == 0:
            raise RuntimeError(f"Graph integrity check failed: invalid shape/empty graph in {path}")
        expected_indices = reference.indices().to(dtype=torch.long)
        expected_values = reference.values().to(dtype=torch.float32)
        if not torch.isfinite(expected_values).all() or not expected_values.count_nonzero():
            raise RuntimeError(f"Graph integrity check failed: nonfinite/all-zero adjacency in {path}")
        for name, expected in (("_norm_adj_indices_cpu", expected_indices),
                               ("_norm_adj_values_cpu", expected_values)):
            actual = getattr(self, name, None)
            if (not torch.is_tensor(actual) or actual.is_meta or actual.device.type != "cpu"
                    or actual.dtype != expected.dtype or not torch.equal(actual, expected)):
                raise RuntimeError(f"Graph integrity check failed: {name} does not match {path}")
            if name in self._buffers:
                raise RuntimeError(f"Graph integrity check failed: external graph data registered as buffer: {name}")
        if self._norm_adj_size != expected_size or self.norm_adj_matrix is None:
            raise RuntimeError("Graph integrity check failed: inconsistent graph metadata")
        graph_device = self._get_graph_device()
        adjacency = self._get_norm_adj_for_lightgcn(graph_device).coalesce().cpu()
        if (tuple(adjacency.shape) != expected_size
                or not torch.equal(adjacency.indices(), expected_indices)
                or not torch.equal(adjacency.values(), expected_values)):
            raise RuntimeError("Graph integrity check failed: materialized adjacency differs from source")
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                sha.update(chunk)
        return {
            "policy": "qwen35_graph_integrity_v1", "validated": True,
            "path": str(path.resolve()), "source_sha256": sha.hexdigest(),
            "shape": list(expected_size), "nnz": reference._nnz(),
            "nonzero_values": int(expected_values.count_nonzero()),
            "indices_sha256": hashlib.sha256(expected_indices.numpy().tobytes()).hexdigest(),
            "values_sha256": hashlib.sha256(expected_values.numpy().tobytes()).hexdigest(),
            "graph_device": str(graph_device), "exact_match": True,
        }

    def _get_norm_adj_for_lightgcn(self, graph_device: torch.device) -> Optional[torch.Tensor]:
        """Return a fp32 sparse adjacency tensor for LightGCN without relying on runtime-cast state."""
        cached_adj = self._norm_adj_device_cache
        if torch.is_tensor(cached_adj) and cached_adj.device == graph_device:
            return cached_adj

        if (
            self._norm_adj_indices_cpu is not None
            and self._norm_adj_values_cpu is not None
            and self._norm_adj_size is not None
        ):
            indices = self._norm_adj_indices_cpu.to(device=graph_device, dtype=torch.long)
            values = self._norm_adj_values_cpu.to(device=graph_device, dtype=torch.float32)
            cached_adj = torch.sparse_coo_tensor(
                indices,
                values,
                self._norm_adj_size,
                device=graph_device,
                dtype=torch.float32,
            ).coalesce()
            self._norm_adj_device_cache = cached_adj
            return cached_adj

        if self.norm_adj_matrix is None:
            return None

        cached_adj = self.norm_adj_matrix.coalesce().to(device=graph_device, dtype=torch.float32)
        self._norm_adj_device_cache = cached_adj
        return cached_adj

    def _get_lightgcn_embeddings(
        self, graph_device: torch.device, *, allow_frozen_cache: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run LightGCN, caching its output only when every encoder parameter is frozen."""
        encoder_trainable = any(parameter.requires_grad for parameter in self.lightgcn_encoder.parameters())
        if encoder_trainable:
            self._frozen_lightgcn_cache = None
        if allow_frozen_cache and not encoder_trainable and self._frozen_lightgcn_cache is not None:
            cached_users, cached_items = self._frozen_lightgcn_cache
            if cached_users.device == graph_device and cached_items.device == graph_device:
                return cached_users, cached_items

        norm_adj = self._get_norm_adj_for_lightgcn(graph_device) if self.cf_backend == "lightgcn" else None
        if norm_adj is None and self.cf_backend == "lightgcn":
            raise RuntimeError("LightGCN adjacency is unavailable; cannot build recommendation embeddings.")
        if self.cf_backend != "lightgcn" and encoder_trainable:
            raise RuntimeError("External CF tables must remain frozen")

        if allow_frozen_cache and not encoder_trainable:
            with torch.no_grad():
                user_embs, item_embs = self.lightgcn_encoder(norm_adj)
            self._frozen_lightgcn_cache = (user_embs.detach(), item_embs.detach())
            return self._frozen_lightgcn_cache

        return self.lightgcn_encoder(norm_adj)

    def _decode_recent_texts(self, input_ids: torch.LongTensor) -> List[str]:
        """Decode only a short suffix of each sequence for lightweight trigger detection."""
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None or input_ids is None:
            return []

        window = max(1, int(getattr(self, "interleave_decode_window", 96)))
        recent_input_ids = input_ids[:, -window:] if input_ids.shape[1] > window else input_ids
        return tokenizer.batch_decode(recent_input_ids, skip_special_tokens=False)

    def _replace_placeholder_embeddings(
        self,
        inputs_embeds: torch.Tensor,
        placeholder_mask: torch.Tensor,
        payload_embs: torch.Tensor,
    ) -> torch.Tensor:
        """Replace placeholder token embeddings with graph payloads while preserving source gradients."""
        payload_embs = payload_embs.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype).contiguous()
        flat_embeds = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
        flat_mask = placeholder_mask.reshape(-1).to(dtype=torch.bool, device=inputs_embeds.device)
        flat_indices = flat_mask.nonzero(as_tuple=False).squeeze(-1)
        flat_payload = torch.zeros_like(flat_embeds).index_copy(0, flat_indices, payload_embs)
        flat_output = torch.where(flat_mask.unsqueeze(-1), flat_payload, flat_embeds)
        return flat_output.view_as(inputs_embeds)

    def reset_latest_train_recommendation_debug(self) -> None:
        """Clear the per-step recommendation sample diagnostics."""
        self._latest_train_recommendation_debug = {}

    def _set_latest_train_recommendation_debug(
        self, branch_name: str, debug_info: Dict[str, Union[str, int, bool]]
    ) -> None:
        """Store the latest recommendation sample diagnostics for trainer-side logging."""
        self._latest_train_recommendation_debug[str(branch_name)] = dict(debug_info)

    def get_latest_train_recommendation_debug(
        self, reset: bool = False
    ) -> Dict[str, Dict[str, Union[str, int, bool]]]:
        """Return the latest per-step recommendation sample diagnostics."""
        debug_info = {key: dict(value) for key, value in self._latest_train_recommendation_debug.items()}
        if reset:
            self.reset_latest_train_recommendation_debug()

        return debug_info

    @staticmethod
    def _add_token_id_values(token_ids: set, value) -> None:
        """Normalize a tokenizer/config token id field into an integer set."""
        if value is None:
            return

        if isinstance(value, (list, tuple, set)):
            for item in value:
                Qwen35ForRecommendation._add_token_id_values(token_ids, item)
            return

        if torch.is_tensor(value):
            if value.numel() == 0:
                return
            if value.numel() == 1:
                Qwen35ForRecommendation._add_token_id_values(token_ids, int(value.item()))
                return
            for item in value.detach().cpu().reshape(-1).tolist():
                Qwen35ForRecommendation._add_token_id_values(token_ids, item)
            return

        try:
            token_ids.add(int(value))
        except (TypeError, ValueError):
            return

    def _get_query_stop_token_ids(self) -> set:
        """Return configured EOS token ids."""
        stop_token_ids = set()
        self._add_token_id_values(stop_token_ids, getattr(self.config, "eos_token_id", None))

        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is not None:
            self._add_token_id_values(stop_token_ids, getattr(tokenizer, "eos_token_id", None))

        return stop_token_ids

    @staticmethod
    def _find_token_subsequence(token_ids: List[int], pattern: List[int], start: int = 0) -> List[int]:
        """Return all starts of an exact token subsequence."""
        if len(pattern) == 0 or len(token_ids) < len(pattern):
            return []

        return [
            idx
            for idx in range(max(int(start), 0), len(token_ids) - len(pattern) + 1)
            if token_ids[idx : idx + len(pattern)] == pattern
        ]

    def _get_recommendation_query_anchor_patterns(self) -> Optional[Tuple[List[int], List[int]]]:
        if self._recommendation_query_anchor_patterns is not None:
            return self._recommendation_query_anchor_patterns

        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None:
            return None

        step3_pattern = [int(token_id) for token_id in tokenizer.encode("Step 3", add_special_tokens=False)]
        item_name_pattern = [int(token_id) for token_id in tokenizer.encode("<item_name>", add_special_tokens=False)]
        if len(step3_pattern) == 0 or len(item_name_pattern) == 0:
            return None

        self._recommendation_query_anchor_patterns = (step3_pattern, item_name_pattern)
        return self._recommendation_query_anchor_patterns

    def find_recommendation_query_anchor(
        self, response_token_ids: List[int]
    ) -> Tuple[Optional[int], Optional[str]]:
        """Locate the configured recommendation query anchor in response-relative token coordinates."""
        if len(response_token_ids) == 0:
            return None, "empty_generation"

        anchor_mode = str(getattr(self, "recommendation_query_anchor", "eos")).lower()
        if anchor_mode == "eos":
            stop_token_ids = self._get_query_stop_token_ids()
            for token_idx, token_id in enumerate(response_token_ids):
                if int(token_id) in stop_token_ids:
                    return int(token_idx), None

            return None, "generation_not_finished"

        if anchor_mode not in {"step3_item_name_end", "step3_item_emb"}:
            return None, "unsupported_query_anchor"

        patterns = self._get_recommendation_query_anchor_patterns()
        if patterns is None:
            return None, "query_anchor_tokenizer_missing"

        step3_pattern, item_name_pattern = patterns
        step3_positions = self._find_token_subsequence(response_token_ids, step3_pattern)
        if len(step3_positions) == 0:
            return None, "step3_marker_not_found"

        step3_start = int(step3_positions[-1])
        if anchor_mode == "step3_item_emb":
            self._ensure_special_token_ids()
            if self.item_emb_id is None:
                return None, "step3_item_emb_token_unresolved"
            for token_idx in range(step3_start + len(step3_pattern), len(response_token_ids)):
                if int(response_token_ids[token_idx]) == int(self.item_emb_id):
                    return int(token_idx), None
            return None, "step3_item_emb_anchor_not_found"

        item_name_positions = self._find_token_subsequence(
            response_token_ids,
            item_name_pattern,
            start=step3_start + len(step3_pattern),
        )
        if len(item_name_positions) == 0:
            return None, "step3_item_name_anchor_not_found"

        return int(item_name_positions[0] + len(item_name_pattern) - 1), None

    def _get_full_recommendation_item_embedding_table(
        self,
        device: torch.device,
        target_dtype: torch.dtype,
        lightgcn_item_embs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Materialize the full item table in the shared recommendation space."""
        if lightgcn_item_embs is not None:
            item_table = self._normalize_item_table_for_ranking(
                self._project_item_features_for_ranking(lightgcn_item_embs, target_dtype)
            )
            self._require_finite("ranking_item_table", item_table)
            valid_mask = torch.ones(item_table.shape[0], dtype=torch.bool, device=item_table.device)
            return item_table, valid_mask

        if self._recommendation_item_table_cache is None:
            graph_ready = hasattr(self, "lightgcn_encoder") and self.norm_adj_matrix is not None
            if not graph_ready:
                table_size = max(int(self.num_items), 1)
                table_dim = (
                    self.lightgcn_dim
                    if self._get_recommendation_projection_mode() == "single"
                    else self.recommendation_proj_dim
                )
                self._recommendation_item_table_cache = torch.zeros((table_size, table_dim), dtype=torch.float32)
            else:
                graph_device = self._get_graph_device()
                with torch.no_grad():
                    _, cached_item_embs = self._get_lightgcn_embeddings(
                        graph_device, allow_frozen_cache=True
                    )
                    cached_item_table = self._normalize_item_table_for_ranking(
                        self._project_item_features_for_ranking(cached_item_embs, self.lm_head.weight.dtype)
                    )
                    self._require_finite("ranking_item_table", cached_item_table)
                self._recommendation_item_table_cache = cached_item_table.detach().cpu()

        item_table = self._recommendation_item_table_cache.to(device=device, dtype=target_dtype)
        valid_mask = torch.ones(item_table.shape[0], dtype=torch.bool, device=device)
        return item_table, valid_mask

    def _compute_topk_from_item_table(
        self,
        query_states: torch.Tensor,
        item_table: torch.Tensor,
        valid_item_mask: Optional[torch.Tensor] = None,
        history_item_ids: Optional[Union[List[int], List[List[int]]]] = None,
        top_k: int = 20,
    ) -> Tuple[torch.LongTensor, torch.FloatTensor]:
        """Score a query against a candidate item table and return history-filtered top-k items."""
        query_states = query_states.to(device=item_table.device, dtype=item_table.dtype)
        if valid_item_mask is not None:
            valid_item_mask = valid_item_mask.to(device=item_table.device, dtype=torch.bool)

        scores = torch.matmul(query_states, item_table.transpose(0, 1))
        self._require_finite("ranking_scores", scores)
        score_floor = torch.finfo(scores.dtype).min

        if valid_item_mask is not None:
            invalid_item_mask = ~valid_item_mask.unsqueeze(0)
            scores = scores.masked_fill(invalid_item_mask, score_floor)

        normalized_history_ids: List[List[int]] = [[] for _ in range(scores.shape[0])]
        if isinstance(history_item_ids, list):
            if len(history_item_ids) > 0 and isinstance(history_item_ids[0], list):
                normalized_history_ids = history_item_ids[: scores.shape[0]]
            else:
                normalized_history_ids = [history_item_ids] + [[] for _ in range(max(0, scores.shape[0] - 1))]

        for batch_idx, row_history_ids in enumerate(normalized_history_ids):
            valid_history_ids = sorted(
                {int(item_id) for item_id in row_history_ids if 0 <= int(item_id) < scores.shape[1]}
            )
            if len(valid_history_ids) == 0:
                continue

            history_tensor = torch.tensor(valid_history_ids, device=scores.device, dtype=torch.long)
            scores[batch_idx, history_tensor] = score_floor

        actual_top_k = max(1, min(int(top_k), scores.shape[1]))
        topk_scores, topk_item_ids = torch.topk(scores, k=actual_top_k, dim=-1, largest=True, sorted=True)
        return topk_item_ids, topk_scores

    def _build_response_last_hidden_from_labels(
        self,
        hidden_states: torch.Tensor,
        labels: torch.LongTensor,
        valid_mask: torch.Tensor,
        input_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[Optional[torch.Tensor], List[int], Dict[str, Union[str, int, bool]]]:
        """Build training-time query states from the configured teacher-forced response anchor."""
        if not torch.is_tensor(hidden_states) or hidden_states.ndim != 3:
            return None, [], {
                "sample_found": False,
                "batch_idx": -1,
                "generated_token_count": 0,
                "query_kept": False,
                "failure_reason": "hidden_states_missing",
                "reached_eos": False,
                "generated_text_preview": "",
            }

        self._ensure_special_token_ids()
        stop_token_ids = set(self._get_query_stop_token_ids())

        sequence_length = min(int(hidden_states.shape[1]), int(labels.shape[1]))
        last_hidden_state_tensor: List[torch.Tensor] = []
        kept_batch_indices: List[int] = []
        sample_debug: Dict[str, Union[str, int, bool]] = {
            "sample_found": False,
            "batch_idx": -1,
            "generated_token_count": 0,
            "query_kept": False,
            "failure_reason": "no_valid_sample",
            "reached_eos": False,
            "generated_text_preview": "",
        }
        tokenizer = getattr(self, "tokenizer", None)
        step3_query_mask = None
        if (
            str(getattr(self, "recommendation_query_anchor", "eos")).lower() == "step3_item_emb"
            and torch.is_tensor(input_ids)
        ):
            response_starts = self._resolve_interleave_response_start_positions(input_ids, labels=labels)
            step3_query_mask = self._step3_query_placeholder_mask(input_ids, response_starts)

        for batch_idx in range(labels.shape[0]):
            if batch_idx >= hidden_states.shape[0] or not bool(valid_mask[batch_idx].item()):
                continue

            row_labels = labels[batch_idx, :sequence_length]
            all_label_token_ids: List[int] = []
            all_label_positions: List[int] = []
            eos_pos: Optional[int] = None
            for pos_idx, token_id in enumerate(row_labels.detach().cpu().tolist()):
                token_id = int(token_id)
                if token_id == -100:
                    continue
                all_label_token_ids.append(token_id)
                all_label_positions.append(int(pos_idx))
                if eos_pos is None and token_id in stop_token_ids:
                    eos_pos = int(pos_idx)

            if step3_query_mask is not None and batch_idx < int(step3_query_mask.shape[0]):
                query_positions = step3_query_mask[batch_idx].nonzero(as_tuple=False).reshape(-1)
                selected_pos = int(query_positions[0].item()) if int(query_positions.numel()) == 1 else None
                anchor_failure_reason = (
                    None if selected_pos is not None else "step3_item_emb_anchor_not_found"
                )
            else:
                anchor_response_idx, anchor_failure_reason = self.find_recommendation_query_anchor(all_label_token_ids)
                selected_pos = (
                    all_label_positions[int(anchor_response_idx)]
                    if anchor_response_idx is not None and int(anchor_response_idx) < len(all_label_positions)
                    else None
                )
            failure_reason = "kept" if selected_pos is not None else str(anchor_failure_reason or "query_anchor_not_found")

            if not bool(sample_debug["sample_found"]):
                preview_text = ""
                preview_token_ids = all_label_token_ids
                if tokenizer is not None and len(preview_token_ids) > 0:
                    try:
                        preview_text = tokenizer.decode(
                            preview_token_ids,
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        )
                    except TypeError:
                        preview_text = tokenizer.decode(preview_token_ids, skip_special_tokens=False)
                preview_text = preview_text.replace("\n", "\\n")
                sample_debug = {
                    "sample_found": True,
                    "batch_idx": int(batch_idx),
                    "generated_token_count": int(len(all_label_token_ids)),
                    "query_kept": selected_pos is not None,
                    "failure_reason": failure_reason,
                    "reached_eos": eos_pos is not None,
                    "query_anchor": str(getattr(self, "recommendation_query_anchor", "eos")),
                    "generated_text_preview": preview_text[:240],
                }

            if selected_pos is None:
                continue

            last_hidden_state_tensor.append(hidden_states[batch_idx, int(selected_pos), :])
            kept_batch_indices.append(int(batch_idx))

        if not last_hidden_state_tensor:
            return None, [], sample_debug

        last_hidden_state_tensor = torch.stack(last_hidden_state_tensor, dim=0).to(dtype=self.lm_head.weight.dtype)
        return last_hidden_state_tensor, kept_batch_indices, sample_debug

    def _build_response_last_hidden_from_positions(
        self,
        hidden_states: torch.Tensor,
        query_positions: torch.LongTensor,
        valid_mask: torch.Tensor,
        recommendation_mode: str,
    ) -> Tuple[Optional[torch.Tensor], List[int], Dict[str, Union[str, int, bool]]]:
        """Build training-time query states from explicit replay positions."""
        if not torch.is_tensor(hidden_states) or hidden_states.ndim != 3:
            return None, [], {
                "sample_found": False,
                "batch_idx": -1,
                "generated_token_count": 0,
                "query_kept": False,
                "failure_reason": "hidden_states_missing",
                "recommendation_mode": str(recommendation_mode),
                "generated_text_preview": "",
            }

        query_positions = query_positions.to(device=hidden_states.device, dtype=torch.long).reshape(-1)
        last_hidden_state_tensor: List[torch.Tensor] = []
        kept_batch_indices: List[int] = []
        sample_debug: Dict[str, Union[str, int, bool]] = {
            "sample_found": False,
            "batch_idx": -1,
            "generated_token_count": int(hidden_states.shape[1]),
            "query_kept": False,
            "failure_reason": "no_valid_sample",
            "recommendation_mode": str(recommendation_mode),
            "generated_text_preview": "",
        }

        batch_size = min(int(hidden_states.shape[0]), int(query_positions.shape[0]))
        sequence_length = int(hidden_states.shape[1])
        for batch_idx in range(batch_size):
            if batch_idx >= valid_mask.shape[0] or not bool(valid_mask[batch_idx].item()):
                continue

            selected_pos = int(query_positions[batch_idx].item())
            query_kept = 0 <= selected_pos < sequence_length
            failure_reason = "kept" if query_kept else "query_position_out_of_range"
            if not bool(sample_debug["sample_found"]):
                sample_debug = {
                    "sample_found": True,
                    "batch_idx": int(batch_idx),
                    "generated_token_count": int(sequence_length),
                    "query_kept": bool(query_kept),
                    "failure_reason": failure_reason,
                    "recommendation_mode": str(recommendation_mode),
                    "query_position": int(selected_pos),
                    "generated_text_preview": "",
                }

            if not query_kept:
                continue

            last_hidden_state_tensor.append(hidden_states[batch_idx, selected_pos, :])
            kept_batch_indices.append(int(batch_idx))

        if not last_hidden_state_tensor:
            return None, [], sample_debug

        last_hidden_state_tensor = torch.stack(last_hidden_state_tensor, dim=0).to(dtype=self.lm_head.weight.dtype)
        return last_hidden_state_tensor, kept_batch_indices, sample_debug

    def _compute_recommendation_losses(
        self,
        hidden_states: torch.Tensor,
        labels: Optional[torch.LongTensor],
        input_ids: Optional[torch.LongTensor],
        user_ids: torch.LongTensor,
        target_item_ids: torch.LongTensor,
        lightgcn_user_embs: Optional[torch.Tensor],
        lightgcn_item_embs: Optional[torch.Tensor],
        prefix_valid_mask: Optional[torch.Tensor] = None,
        negative_sample_indices: Optional[torch.LongTensor] = None,
        negative_chunk_indices: Optional[torch.LongTensor] = None,
        negative_epoch: int = 0,
        negative_seed: int = 0,
        query_positions: Optional[torch.LongTensor] = None,
        recommendation_mode: str = "label_teacher_forced",
        ce_only: bool = False,
        return_per_example_ce: bool = False,
        sasrec_gate_events: Optional[list] = None,
        negative_candidate_pairs: Optional[torch.LongTensor] = None,
        negative_history_pool: Optional[torch.LongTensor] = None,
        negative_sampling_seed: int = 0,
        evidence_negative_query: Optional[torch.Tensor] = None,
        evidence_pair_mask: Optional[torch.BoolTensor] = None,
        recommendation_negative_item_ids: Optional[torch.LongTensor] = None,
        evidence_util_negative_margins: Optional[torch.Tensor] = None,
        evidence_util_pair_mask: Optional[torch.BoolTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Union[int, float]]]:
        """Compute enabled recommendation losses in the shared retrieval space."""
        diagnostics = {
            "valid_sample_count": 0,
            "query_kept_count": 0,
            "dummy_zero_flag": 0,
            "bpr_query_count": 0,
            "full_item_ce_query_count": 0,
            "infonce_query_count": 0,
        }
        in_batch = not ce_only and getattr(self, "recommendation_negative_sampling", "fixed_num") == "in_batch"
        if in_batch:
            if negative_candidate_pairs is None:
                raise ValueError("in_batch recommendation loss requires the complete optimizer-window candidate pool.")
            if self.in_batch_negative_filter == "all_positives" and not self.negative_sampling_positives_loaded:
                raise RuntimeError("in_batch all_positives requires successfully loaded training positive exclusions.")
            candidate_options = dict(strategy=self.in_batch_sampling_strategy,
                                     history_pool=negative_history_pool, num_users=self.num_users,
                                     sampling_seed=negative_sampling_seed)
            diagnostics["negative_stats"] = build_candidates(
                [], [], negative_candidate_pairs, self.in_batch_negative_filter,
                self.user_positive_items, self.item_positive_users, **candidate_options).stats
        if return_per_example_ce:
            diagnostics["ce_per_example"] = hidden_states.sum(dim=tuple(range(1, hidden_states.ndim))) * 0.0
            diagnostics["ce_valid_mask"] = torch.zeros(hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device)
        infonce_enabled = bool(getattr(self, "enable_infonce_loss", False)) and not ce_only
        infonce_projection_mode = self._get_infonce_projection_mode()
        dummy_recommendation = self._forward_float_module_with_aligned_dtype(
            self._get_recommendation_query_projection(),
            torch.zeros(1, self.config.hidden_size, device=hidden_states.device, dtype=self.lm_head.weight.dtype),
        ).sum() * 0.0
        if getattr(self.config, "sasrec_gate", False):
            gate_hidden = hidden_states.new_zeros(1, self.config.hidden_size)
            gate_query = gate_hidden.new_zeros(1, self.lightgcn_dim)
            dummy_recommendation = dummy_recommendation + self._fuse_sasrec_query(
                gate_hidden, gate_query, [[]], [0], [0]
            ).sum() * 0.0
        if self._get_recommendation_projection_mode() == "dual":
            dummy_recommendation = dummy_recommendation + self._forward_float_module_with_aligned_dtype(
                self.recommendation_dual_item_proj,
                torch.zeros(1, self.lightgcn_dim, device=hidden_states.device, dtype=self.lm_head.weight.dtype),
            ).sum() * 0.0
        if infonce_enabled and infonce_projection_mode == "separate":
            dummy_infonce_query = self._forward_float_module_with_aligned_dtype(
                self.recommendation_infonce_proj,
                torch.zeros(1, self.config.hidden_size, device=hidden_states.device, dtype=self.lm_head.weight.dtype),
            ).sum() * 0.0
        elif infonce_enabled:
            dummy_infonce_query = dummy_recommendation
        else:
            dummy_infonce_query = torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype)
        if lightgcn_item_embs is not None:
            dummy_recommendation = dummy_recommendation + lightgcn_item_embs.sum() * 0.0
        if lightgcn_user_embs is not None:
            dummy_infonce_query = dummy_infonce_query + lightgcn_user_embs.sum() * 0.0
        if (
            lightgcn_item_embs is None
            or lightgcn_item_embs.shape[0] == 0
            or (
                infonce_enabled
                and (lightgcn_user_embs is None or lightgcn_user_embs.shape[0] == 0)
            )
        ):
            raise RuntimeError(
                "Recommendation training is enabled, but the required LightGCN embedding table is unavailable. "
                f"graph_adj_path={self.graph_adj_path!r}."
            )

        if prefix_valid_mask is None:
            prefix_valid_mask = target_item_ids.ge(0)

        valid_mask = prefix_valid_mask.to(dtype=torch.bool, device=target_item_ids.device) & target_item_ids.ge(0)
        diagnostics["valid_sample_count"] = int(valid_mask.sum().item())
        if not bool(valid_mask.any()):
            diagnostics["dummy_zero_flag"] = 1
            self._set_latest_train_recommendation_debug(
                "recommendation",
                {
                    "sample_found": False,
                    "batch_idx": -1,
                    "generated_token_count": 0,
                    "query_kept": False,
                    "failure_reason": "no_valid_sample",
                    "recommendation_mode": str(recommendation_mode),
                    "generated_text_preview": "",
                },
            )
            return dummy_recommendation, dummy_recommendation, dummy_infonce_query, diagnostics

        if query_positions is not None:
            last_hidden_state_tensor, kept_batch_indices, sample_debug = self._build_response_last_hidden_from_positions(
                hidden_states=hidden_states,
                query_positions=query_positions,
                valid_mask=valid_mask,
                recommendation_mode=recommendation_mode,
            )
        else:
            if labels is None:
                raise ValueError("labels are required for teacher-forced recommendation query construction.")
            last_hidden_state_tensor, kept_batch_indices, sample_debug = self._build_response_last_hidden_from_labels(
                hidden_states=hidden_states,
                labels=labels,
                valid_mask=valid_mask,
                input_ids=input_ids,
            )
            sample_debug["recommendation_mode"] = str(recommendation_mode)

        self._set_latest_train_recommendation_debug("recommendation", sample_debug)
        diagnostics["query_kept_count"] = len(kept_batch_indices)
        if last_hidden_state_tensor is None or len(kept_batch_indices) == 0:
            diagnostics["dummy_zero_flag"] = 1
            return dummy_recommendation, dummy_recommendation, dummy_infonce_query, diagnostics

        # A frozen LLM does not imply that the query representation can be detached.
        # In projection-tuning stages, recommendation loss must still backpropagate
        # through the frozen transformer to the trainable injected embedding projector.
        recommendation_input_path_trainable = any(
            any(parameter.requires_grad for parameter in module.parameters())
            for module_name in ("collab_proj", "semantic_proj", "lightgcn_encoder", "step3_query_token")
            if (module := getattr(self, module_name, None)) is not None
        )
        if (
            not bool(getattr(self, "train_llm_lora", False))
            and not recommendation_input_path_trainable
        ):
            last_hidden_state_tensor = last_hidden_state_tensor.detach()
        self._require_finite("recommendation_query_hidden", last_hidden_state_tensor)

        graph_device = lightgcn_item_embs.device
        graph_dtype = lightgcn_item_embs.dtype
        recommendation_query_tensor = F.normalize(
            self._project_query_features_for_ranking(
                last_hidden_state_tensor.to(device=graph_device), graph_dtype
            ),
            dim=-1,
        )
        if sasrec_gate_events is not None:
            if query_positions is None:
                raise ValueError("SASRec gated training requires explicit replay query positions")
            indices = torch.as_tensor(kept_batch_indices, device=query_positions.device)
            recommendation_query_tensor = self._fuse_sasrec_query(
                last_hidden_state_tensor, recommendation_query_tensor, sasrec_gate_events,
                kept_batch_indices, query_positions.index_select(0, indices).tolist(),
            )
        self._require_finite("recommendation_query_projection", recommendation_query_tensor)
        infonce_query_tensor = None
        if infonce_enabled:
            if infonce_projection_mode == "shared":
                infonce_query_tensor = recommendation_query_tensor
            else:
                infonce_query_tensor = F.normalize(
                    self._forward_float_module_with_aligned_dtype(
                        self.recommendation_infonce_proj,
                        last_hidden_state_tensor.to(device=graph_device, dtype=graph_dtype),
                    ),
                    dim=-1,
                )

        kept_index_tensor = torch.tensor(kept_batch_indices, device=target_item_ids.device, dtype=torch.long)
        user_id_list = user_ids.index_select(0, kept_index_tensor).detach().cpu().tolist()
        target_item_id_list = target_item_ids.index_select(0, kept_index_tensor).detach().cpu().tolist()
        kept_sample_indices = (
            negative_sample_indices.to(kept_index_tensor.device).index_select(0, kept_index_tensor).detach().cpu().tolist()
            if torch.is_tensor(negative_sample_indices)
            else None
        )
        kept_chunk_indices = (
            negative_chunk_indices.to(kept_index_tensor.device).index_select(0, kept_index_tensor).detach().cpu().tolist()
            if torch.is_tensor(negative_chunk_indices)
            else None
        )
        pos_item_tensor = torch.tensor(target_item_id_list, device=graph_device, dtype=torch.long)
        if bool(((pos_item_tensor < 0) | (pos_item_tensor >= lightgcn_item_embs.shape[0])).any().item()):
            raise ValueError("Target item ID is outside the LightGCN item table.")

        candidates = None
        if in_batch:
            candidates = build_candidates(user_id_list, target_item_id_list,
                negative_candidate_pairs.to(graph_device), self.in_batch_negative_filter,
                self.user_positive_items, self.item_positive_users, **candidate_options)
            diagnostics["negative_stats"] = candidates.stats

        bpr_loss = dummy_recommendation
        if bool(getattr(self, "enable_bpr_loss", False)) and in_batch:
            item_table = self._normalize_item_table_for_ranking(
                self._project_item_features_for_ranking(lightgcn_item_embs, graph_dtype)
            )
            pos_scores = (recommendation_query_tensor * item_table.index_select(0, pos_item_tensor)).sum(-1).float()
            neg_scores = recommendation_query_tensor.float() @ item_table.index_select(0, candidates.item_ids).float().T
            bpr_loss, diagnostics["bpr_query_count"] = masked_bpr_loss(pos_scores, neg_scores, candidates.bpr_mask)
            self._require_finite("recommendation_bpr_loss", bpr_loss)
        elif bool(getattr(self, "enable_bpr_loss", False)) and not ce_only:
            if getattr(self, 'recommendation_negative_sampling', 'fixed_num') == 'mixed_hard' and recommendation_negative_item_ids is None:
                raise ValueError('mixed_hard requires frozen epoch negative IDs')
            if recommendation_negative_item_ids is not None:
                supplied = recommendation_negative_item_ids.index_select(0, kept_index_tensor.to(recommendation_negative_item_ids.device))
                if supplied.ndim != 2 or supplied.shape[1] != int(self.bpr_num_negatives):
                    raise ValueError('Shared negative IDs must have shape [batch, bpr_num_negatives]')
                negative_item_id_groups = supplied.detach().cpu().tolist()
                for uid,target,group in zip(user_id_list,target_item_id_list,negative_item_id_groups):
                    if len(set(group)) != len(group) or any(i not in self.all_catalog_item_ids or i==target or i in self.user_positive_items.get(uid,set()) for i in group):
                        raise ValueError('Shared negatives violate catalog/positive/uniqueness constraints')
            else:
                negative_item_id_groups = self._sample_negative_item_ids(
                user_id_list,
                target_item_id_list,
                num_negatives=int(self.bpr_num_negatives),
                sample_indices=kept_sample_indices,
                chunk_indices=kept_chunk_indices,
                epoch=int(negative_epoch),
                seed=int(negative_seed),
                chunk_size=int(getattr(self, "bpr_negative_chunk_size", 0)),
            )
            neg_item_tensor = torch.tensor(negative_item_id_groups, device=graph_device, dtype=torch.long)
            bpr_item_table = self._normalize_item_table_for_ranking(
                self._project_item_features_for_ranking(lightgcn_item_embs, graph_dtype)
            )
            neg_embs = bpr_item_table.index_select(0, neg_item_tensor.reshape(-1)).view(
                len(user_id_list), neg_item_tensor.shape[1], -1
            )
            pos_embs = bpr_item_table.index_select(0, pos_item_tensor)
            pos_scores = (recommendation_query_tensor * pos_embs).sum(dim=-1, keepdim=True)
            neg_scores = (recommendation_query_tensor.unsqueeze(1) * neg_embs).sum(dim=-1)
            self._require_finite("bpr_positive_scores", pos_scores)
            self._require_finite("bpr_negative_scores", neg_scores)
            bpr_loss = (-F.logsigmoid(pos_scores - neg_scores)).mean()
            self._require_finite("recommendation_bpr_loss", bpr_loss)
            diagnostics["bpr_query_count"] = len(user_id_list)
            if evidence_util_negative_margins is not None:
                neg_margin=evidence_util_negative_margins.index_select(0,kept_index_tensor.to(evidence_util_negative_margins.device)).to(pos_scores.device)
                valid=evidence_util_pair_mask.index_select(0,kept_index_tensor.to(evidence_util_pair_mask.device)).to(pos_scores.device).bool()
                plus=(pos_scores-neg_scores).float()
                util=evidence_util_loss(plus,neg_margin,valid,float(self.evidence_util_margin))
                diagnostics['util_loss']=util
                diagnostics['util_query_count']=int(valid.sum().item())
                diagnostics['evidence']={
                    'evidence_util_margin_positive':plus[valid].detach().mean() if valid.any() else plus.detach().sum()*0,
                    'evidence_util_margin_negative':neg_margin[valid].detach().mean() if valid.any() else neg_margin.detach().sum()*0,
                    'evidence_util_margin_gap':(plus-neg_margin)[valid].detach().mean() if valid.any() else plus.detach().sum()*0,
                }


        full_item_ce_loss = dummy_recommendation
        if bool(getattr(self, "enable_full_item_ce_loss", False)):
            ce_row_indices = [
                row_idx
                for row_idx in range(len(user_id_list))
                if kept_chunk_indices is None or int(kept_chunk_indices[row_idx]) == 0
            ]
            if ce_row_indices:
                ce_rows = torch.tensor(ce_row_indices, device=graph_device, dtype=torch.long)
                ce_queries = recommendation_query_tensor.index_select(0, ce_rows).float()
                ce_targets = pos_item_tensor.index_select(0, ce_rows)
                full_item_table = self._normalize_item_table_for_ranking(
                    self._project_item_features_for_ranking(lightgcn_item_embs, graph_dtype)
                ).float()
                if self.prompt_candidate_pool_size:
                    if input_ids is None:
                        raise ValueError("Candidate CE requires the real replay prompt")
                    source_rows = [kept_batch_indices[i] for i in ce_row_indices]
                    chosen = input_ids[source_rows].detach().cpu().tolist()
                    pools = [displayed_pool(self, tokens) for tokens in chosen]
                    ids = torch.tensor(pools, device=ce_queries.device, dtype=torch.long)
                    ce_targets = pool_labels(ids, ce_targets)
                    ce_logits = pool_scores(ce_queries, full_item_table, ids) / float(self.full_item_ce_temperature)
                else:
                    ce_logits = torch.matmul(ce_queries, full_item_table.transpose(0, 1))
                    ce_logits = ce_logits / float(self.full_item_ce_temperature)
                    score_floor = torch.finfo(ce_logits.dtype).min
                    for local_row, source_row in enumerate(ce_row_indices):
                        target_item_id = int(target_item_id_list[source_row])
                        history_ids = [
                            int(item_id)
                            for item_id in self.user_positive_items.get(int(user_id_list[source_row]), set())
                            if 0 <= int(item_id) < ce_logits.shape[1] and int(item_id) != target_item_id
                        ]
                        if history_ids:
                            history_tensor = torch.tensor(history_ids, device=graph_device, dtype=torch.long)
                            ce_logits[local_row, history_tensor] = score_floor
                self._require_finite("full_item_ce_logits", ce_logits)
                full_item_ce_loss = F.cross_entropy(ce_logits, ce_targets)
                if return_per_example_ce:
                    batch_rows = kept_index_tensor.index_select(0, ce_rows.to(kept_index_tensor.device))
                    batch_rows = batch_rows.to(hidden_states.device)
                    per_example = F.cross_entropy(ce_logits, ce_targets, reduction="none")
                    diagnostics["ce_per_example"] = diagnostics["ce_per_example"].index_copy(
                        0, batch_rows, per_example.to(hidden_states.device)
                    )
                    diagnostics["ce_valid_mask"][batch_rows] = True
                self._require_finite("recommendation_full_item_ce_loss", full_item_ce_loss)
                diagnostics["full_item_ce_query_count"] = len(ce_row_indices)

        infonce_loss = dummy_infonce_query
        if infonce_enabled:
            # InfoNCE uses one positive user and k sampled negative users per example.
            if infonce_projection_mode == "shared":
                projected_user_embs = self._project_item_features_for_ranking(
                    lightgcn_user_embs.to(device=graph_device), graph_dtype
                )
            else:
                projected_user_embs = self._project_graph_features(
                    lightgcn_user_embs.to(device=graph_device), graph_dtype
                )
            all_user_embs = F.normalize(
                projected_user_embs,
                dim=-1,
            )
            num_users = int(all_user_embs.shape[0])
            pos_user_tensor = torch.tensor(user_id_list, device=graph_device, dtype=torch.long)
            pos_user_tensor = pos_user_tensor.clamp(min=0, max=max(num_users - 1, 0))
            pos_user_embs = all_user_embs.index_select(0, pos_user_tensor)

            if in_batch:
                pos_user_scores = (infonce_query_tensor * pos_user_embs).sum(-1).float()
                neg_user_scores = infonce_query_tensor.float() @ all_user_embs.index_select(0, candidates.user_ids).float().T
                infonce_loss, diagnostics["infonce_query_count"] = masked_infonce_loss(
                    pos_user_scores, neg_user_scores, candidates.infonce_mask, float(self.infonce_temperature))
                self._require_finite("recommendation_infonce_loss", infonce_loss)
            else:
                negative_user_id_groups = self._sample_negative_user_ids(
                    user_id_list,
                    target_item_id_list,
                    num_negatives=int(self.infonce_num_negatives),
                )
                neg_user_tensor = torch.tensor(negative_user_id_groups, device=graph_device, dtype=torch.long)
                neg_user_tensor = neg_user_tensor.clamp(min=0, max=max(num_users - 1, 0))
                neg_user_embs = all_user_embs.index_select(0, neg_user_tensor.reshape(-1)).view(
                    len(user_id_list), neg_user_tensor.shape[1], -1
                )

                pos_user_scores = (infonce_query_tensor * pos_user_embs).sum(dim=-1, keepdim=True)
                neg_user_scores = (infonce_query_tensor.unsqueeze(1) * neg_user_embs).sum(dim=-1)
                infonce_logits = torch.cat([pos_user_scores, neg_user_scores], dim=1)
                infonce_logits = infonce_logits / float(self.infonce_temperature)
                infonce_labels = torch.zeros(infonce_logits.shape[0], device=graph_device, dtype=torch.long)
                if evidence_negative_query is not None:
                    wrong_hidden = evidence_negative_query.index_select(
                        0, kept_index_tensor.to(evidence_negative_query.device)).to(graph_device)
                    pair_mask = evidence_pair_mask.index_select(
                        0, kept_index_tensor.to(evidence_pair_mask.device)).to(graph_device)
                    if infonce_projection_mode == "shared":
                        wrong_query = self._project_query_features_for_ranking(wrong_hidden, graph_dtype)
                    else:
                        wrong_query = self._forward_float_module_with_aligned_dtype(
                            self.recommendation_infonce_proj, wrong_hidden.to(dtype=graph_dtype))
                    wrong_query = F.normalize(wrong_query, dim=-1)
                    wrong_scores = (wrong_query * pos_user_embs).sum(dim=-1)
                    self._require_finite("evidence_negative_query_scores", wrong_scores)
                    infonce_loss = evidence_cross_entropy(
                        infonce_logits, wrong_scores, pair_mask, float(self.infonce_temperature))
                    right_scores = pos_user_scores.squeeze(-1)
                    gap = right_scores - wrong_scores
                    diagnostics["evidence"] = {
                        "evidence_pair_count": int(pair_mask.sum().item()),
                        "evidence_unpaired_count": int((~pair_mask).sum().item()),
                        "evidence_positive_score_sum": right_scores[pair_mask].detach().sum(),
                        "evidence_negative_score_sum": wrong_scores[pair_mask].detach().sum(),
                        "evidence_score_gap_sum": gap[pair_mask].detach().sum(),
                        "evidence_positive_wins": (gap[pair_mask] > 0).sum().detach(),
                    }
                else:
                    infonce_loss = F.cross_entropy(infonce_logits, infonce_labels)
                self._require_finite("recommendation_infonce_loss", infonce_loss)
                diagnostics["infonce_query_count"] = len(user_id_list)
        return bpr_loss, full_item_ce_loss, infonce_loss, diagnostics

    def _compute_auxiliary_loss(
        self,
        hidden_states: torch.Tensor,
        labels: Optional[torch.LongTensor],
        input_ids: Optional[torch.LongTensor],
        user_ids: torch.LongTensor,
        target_item_ids: torch.LongTensor,
        lightgcn_user_embs: Optional[torch.Tensor],
        lightgcn_item_embs: Optional[torch.Tensor],
        prefix_valid_mask: Optional[torch.Tensor] = None,
        negative_sample_indices: Optional[torch.LongTensor] = None,
        negative_chunk_indices: Optional[torch.LongTensor] = None,
        negative_epoch: int = 0,
        negative_seed: int = 0,
        query_positions: Optional[torch.LongTensor] = None,
        recommendation_mode: str = "label_teacher_forced",
        ce_only: bool = False,
        return_per_example_ce: bool = False,
        sasrec_gate_events: Optional[list] = None,
        negative_candidate_pairs: Optional[torch.LongTensor] = None,
        negative_history_pool: Optional[torch.LongTensor] = None,
        negative_sampling_seed: int = 0,
        evidence_negative_query: Optional[torch.Tensor] = None,
        evidence_pair_mask: Optional[torch.BoolTensor] = None,
        recommendation_negative_item_ids: Optional[torch.LongTensor] = None,
        evidence_util_negative_margins: Optional[torch.Tensor] = None,
        evidence_util_pair_mask: Optional[torch.BoolTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Union[int, float]]]:
        """Compute the configured recommendation objectives."""
        bpr_loss, full_item_ce_loss, infonce_loss, diagnostics = self._compute_recommendation_losses(
            hidden_states=hidden_states,
            labels=labels,
            input_ids=input_ids,
            user_ids=user_ids,
            target_item_ids=target_item_ids,
            lightgcn_user_embs=lightgcn_user_embs,
            lightgcn_item_embs=lightgcn_item_embs,
            prefix_valid_mask=prefix_valid_mask,
            negative_sample_indices=negative_sample_indices,
            negative_chunk_indices=negative_chunk_indices,
            negative_epoch=negative_epoch,
            negative_seed=negative_seed,
            query_positions=query_positions,
            recommendation_mode=recommendation_mode,
            ce_only=ce_only,
            return_per_example_ce=return_per_example_ce,
            sasrec_gate_events=sasrec_gate_events,
            negative_candidate_pairs=negative_candidate_pairs,
            negative_history_pool=negative_history_pool,
            negative_sampling_seed=negative_sampling_seed,
            evidence_negative_query=evidence_negative_query,
            evidence_pair_mask=evidence_pair_mask,
            recommendation_negative_item_ids=recommendation_negative_item_ids,
            evidence_util_negative_margins=evidence_util_negative_margins,
            evidence_util_pair_mask=evidence_util_pair_mask,
        )
        return bpr_loss, full_item_ce_loss, infonce_loss, diagnostics

    def _forward_precomputed_recommendation_query_hidden_states(
        self,
        precomputed_query_hidden_states: torch.Tensor,
        precomputed_query_hidden_mask: Optional[torch.Tensor],
        user_ids,
        target_item_ids,
        bpr_negative_sample_indices: Optional[torch.LongTensor],
        bpr_negative_chunk_indices: Optional[torch.LongTensor],
        bpr_negative_epoch: int,
        bpr_negative_seed: int,
        recommendation_query_mode: str,
    ) -> InterleaveCausalLMOutputWithPast:
        """Compute recommendation losses from cached raw query hidden states without running the decoder."""
        if user_ids is None or target_item_ids is None:
            raise ValueError("precomputed recommendation query hidden states require `user_id` and `target_item_id`.")
        if not torch.is_tensor(precomputed_query_hidden_states):
            raise ValueError("`precomputed_recommendation_query_hidden_states` must be a tensor.")

        hidden_states = precomputed_query_hidden_states
        if hidden_states.ndim == 2:
            hidden_states = hidden_states.unsqueeze(1)
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.config.hidden_size:
            raise ValueError(
                "`precomputed_recommendation_query_hidden_states` must have shape [batch, hidden] "
                "or [batch, 1, hidden]."
            )

        query_device = self._get_embed_tokens_device()
        hidden_states = hidden_states.to(device=query_device, dtype=self.lm_head.weight.dtype)
        batch_size = int(hidden_states.shape[0])
        query_positions = torch.zeros(batch_size, device=query_device, dtype=torch.long)
        if precomputed_query_hidden_mask is None:
            prefix_valid_mask = torch.ones(batch_size, device=query_device, dtype=torch.bool)
        else:
            prefix_valid_mask = precomputed_query_hidden_mask.to(device=query_device, dtype=torch.bool).reshape(-1)
            if prefix_valid_mask.shape[0] != batch_size:
                raise ValueError("precomputed recommendation query hidden mask batch size mismatch.")

        user_ids_for_loss = user_ids.to(query_device) if torch.is_tensor(user_ids) else torch.tensor(user_ids, device=query_device, dtype=torch.long)
        target_item_ids_for_loss = target_item_ids.to(query_device) if torch.is_tensor(target_item_ids) else torch.tensor(target_item_ids, device=query_device, dtype=torch.long)

        graph_device = self._get_graph_device()
        lightgcn_user_embs = None
        lightgcn_item_embs = None
        if hasattr(self, "lightgcn_encoder") and self.norm_adj_matrix is not None:
            lightgcn_user_embs, lightgcn_item_embs = self._get_lightgcn_embeddings(graph_device, allow_frozen_cache=True)

        zero = hidden_states.sum() * 0.0
        lm_loss = zero
        lm_loss_weighted = lm_loss * float(getattr(self, "lm_loss_weight", 1.0))
        recommendation_bpr_loss, recommendation_full_item_ce_loss, recommendation_infonce_loss, diagnostics = self._compute_auxiliary_loss(
            hidden_states=hidden_states,
            labels=None,
            input_ids=None,
            user_ids=user_ids_for_loss,
            target_item_ids=target_item_ids_for_loss,
            lightgcn_user_embs=lightgcn_user_embs,
            lightgcn_item_embs=lightgcn_item_embs,
            prefix_valid_mask=prefix_valid_mask,
            negative_sample_indices=bpr_negative_sample_indices,
            negative_chunk_indices=bpr_negative_chunk_indices,
            negative_epoch=bpr_negative_epoch,
            negative_seed=bpr_negative_seed,
            query_positions=query_positions,
            recommendation_mode=recommendation_query_mode,
        )
        recommendation_valid_sample_count = float(diagnostics.get("valid_sample_count", 0))
        recommendation_query_kept_count = float(diagnostics.get("query_kept_count", 0))
        recommendation_dummy_zero_flag = float(diagnostics.get("dummy_zero_flag", 0))
        recommendation_bpr_query_count = float(diagnostics.get("bpr_query_count", 0))
        recommendation_full_item_ce_query_count = float(diagnostics.get("full_item_ce_query_count", 0))
        recommendation_infonce_query_count = float(diagnostics.get("infonce_query_count", 0))
        recommendation_bpr_loss_weighted = recommendation_bpr_loss * float(self.bpr_loss_weight)
        recommendation_full_item_ce_loss_weighted = recommendation_full_item_ce_loss * float(self.full_item_ce_loss_weight)
        recommendation_infonce_loss_weighted = recommendation_infonce_loss * float(self.infonce_loss_weight)
        loss = lm_loss_weighted + recommendation_bpr_loss_weighted + recommendation_full_item_ce_loss_weighted + recommendation_infonce_loss_weighted

        return InterleaveCausalLMOutputWithPast(
            loss=loss,
            lm_loss=lm_loss,
            lm_loss_weighted=lm_loss_weighted,
            recommendation_valid_sample_count=recommendation_valid_sample_count,
            recommendation_query_kept_count=recommendation_query_kept_count,
            recommendation_dummy_zero_flag=recommendation_dummy_zero_flag,
            recommendation_bpr_query_count=recommendation_bpr_query_count,
            recommendation_full_item_ce_query_count=recommendation_full_item_ce_query_count,
            recommendation_infonce_query_count=recommendation_infonce_query_count,
            recommendation_bpr_loss=recommendation_bpr_loss,
            recommendation_bpr_loss_weighted=recommendation_bpr_loss_weighted,
            recommendation_full_item_ce_loss=recommendation_full_item_ce_loss,
            recommendation_full_item_ce_loss_weighted=recommendation_full_item_ce_loss_weighted,
            recommendation_infonce_loss=recommendation_infonce_loss,
            recommendation_infonce_loss_weighted=recommendation_infonce_loss_weighted,
            logits=None,
            past_key_values=None,
            last_hidden_state=hidden_states.detach().contiguous(),
            hidden_states=None,
            attentions=None,
        )

    def _fuse_sasrec_query(self, hidden, base_query, events, rows, positions):
        kept = [[value for key_pos, value in events[row] if key_pos < query_pos]
                for row, query_pos in zip(rows, positions, strict=True)]
        width = max(1, max(map(len, kept)))
        evidence = base_query.new_zeros((len(kept), width, self.lightgcn_dim))
        mask = torch.zeros(evidence.shape[:2], device=evidence.device, dtype=torch.bool)
        for row, values in enumerate(kept):
            if values:
                evidence[row, :len(values)] = torch.stack(values).to(evidence)
                mask[row, :len(values)] = True
        return self.recommendation_sasrec_gate(hidden, base_query, evidence, mask)

    @torch.no_grad()
    def _build_eval_query_states_from_response_last_hidden(
        self,
        response_token_ids: List[int],
        *,
        eval_query_hidden_state: Optional[torch.Tensor] = None,
        forced_query_failure_reason: Optional[str] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[str]]:
        """Build the eval-time query from the answer's last hidden state."""
        if len(response_token_ids) == 0:
            return None, forced_query_failure_reason or "empty_generation"

        if eval_query_hidden_state is None:
            return None, forced_query_failure_reason or "full_replay_hidden_missing"

        if not torch.is_tensor(eval_query_hidden_state) or eval_query_hidden_state.ndim != 1:
            return None, forced_query_failure_reason or "full_replay_hidden_missing"

        projected_query = self._project_query_features_for_ranking(
            eval_query_hidden_state.unsqueeze(0), self.lm_head.weight.dtype
        )
        self._require_finite("eval_query_projection", projected_query)
        query_states = F.normalize(projected_query, dim=-1)
        self._require_finite("eval_query_normalized", query_states)
        return query_states, None

    @torch.no_grad()
    def compute_item_ranking_topk_from_token_ids(
        self,
        prompt_token_ids: List[int],
        response_token_ids: List[int],
        history_item_ids: Optional[List[int]] = None,
        top_k: int = 20,
        eval_query_hidden_state: Optional[torch.Tensor] = None,
        forced_query_failure_reason: Optional[str] = None,
        target_item_id: Optional[int] = None,
        sasrec_rank_query: Optional[torch.Tensor] = None,
    ) -> Dict[str, Union[bool, List[int], List[float], Optional[str]]]:
        """Build eval-time ranking outputs from the generated answer's last hidden state."""
        if len(prompt_token_ids) == 0 or len(response_token_ids) == 0:
            return {
                "available": False,
                "topk_item_ids": [],
                "topk_scores": [],
                "query_failure_reason": forced_query_failure_reason or "empty_generation",
            }

        query_states, failure_reason = self._build_eval_query_states_from_response_last_hidden(
            response_token_ids=response_token_ids,
            eval_query_hidden_state=eval_query_hidden_state,
            forced_query_failure_reason=forced_query_failure_reason,
        )
        if query_states is None:
            return {
                "available": False,
                "topk_item_ids": [],
                "topk_scores": [],
                "query_failure_reason": failure_reason,
            }

        if getattr(self.config, "sasrec_gate", False):
            if sasrec_rank_query is None or sasrec_rank_query.shape != (self.lightgcn_dim,):
                raise ValueError("Missing gated query from the matching self-generated replay")
            query_states = sasrec_rank_query.unsqueeze(0).to(query_states)
        query_device = query_states.device
        query_dtype = query_states.dtype
        item_table, valid_item_mask = self._get_full_recommendation_item_embedding_table(
            device=query_device,
            target_dtype=query_dtype,
        )

        if self.prompt_candidate_pool_size:
            pool = displayed_pool(self, prompt_token_ids)
            if set(pool).intersection(history_item_ids or []):
                raise ValueError("Candidate pool contains a history item")
            # Score FP32 dots; stable descending sort after sorting IDs resolves ties by movie ID.
            ids = torch.tensor([sorted(pool)], device=query_device, dtype=torch.long)
            if valid_item_mask is not None and not valid_item_mask[ids].all():
                raise ValueError("Invalid LightGCN candidate")
            scores = pool_scores(query_states, item_table, ids)
            self._require_finite("candidate_ranking_scores", scores)
            order = torch.argsort(scores[0], descending=True, stable=True)
            ranked = ids[0, order].tolist()
            k = min(top_k, len(ranked))
            result = dict(available=True, topk_item_ids=ranked[:k],
                          topk_scores=scores[0, order[:k]].tolist(), query_failure_reason=None)
            if target_item_id is not None:
                position = pool_labels(ids, ids.new_tensor([target_item_id]))
                result.update(target_item_rank=ranked.index(target_item_id)+1,
                              target_item_score=float(scores[0, position.item()]))
            return result

        ranking_topk_item_ids, ranking_topk_scores = self._compute_topk_from_item_table(
            query_states=query_states,
            item_table=item_table,
            valid_item_mask=valid_item_mask,
            history_item_ids=[history_item_ids or []],
            top_k=top_k,
        )

        result = {
            "available": True,
            "topk_item_ids": [int(item_id) for item_id in ranking_topk_item_ids[0].detach().cpu().tolist()],
            "topk_scores": [float(score) for score in ranking_topk_scores[0].detach().cpu().tolist()],
            "query_failure_reason": None,
        }
        if target_item_id is not None and 0 <= int(target_item_id) < int(item_table.shape[0]):
            target_item_id = int(target_item_id)
            all_scores = torch.matmul(query_states.to(item_table), item_table.transpose(0, 1))[0]
            target_score = all_scores[target_item_id]
            eligible = valid_item_mask.clone() if valid_item_mask is not None else torch.ones_like(
                all_scores, dtype=torch.bool
            )
            valid_history = sorted({int(item_id) for item_id in (history_item_ids or [])
                                    if 0 <= int(item_id) < int(item_table.shape[0])})
            if valid_history:
                eligible[torch.tensor(valid_history, device=eligible.device, dtype=torch.long)] = False
            eligible[target_item_id] = True
            ahead = (all_scores > target_score) & eligible
            tied_before = (all_scores == target_score) & eligible
            tied_before[target_item_id:] = False
            result["target_item_score"] = float(target_score.detach().float().cpu())
            result["target_item_rank"] = int(1 + ahead.sum().item() + tied_before.sum().item())
        return result

    @staticmethod
    def _sample_random_candidates(
        candidates: List[int], num_negatives: int, generator: Optional[torch.Generator] = None
    ) -> List[int]:
        """Sample random candidate IDs without replacement when enough candidates exist."""
        num_negatives = max(int(num_negatives), 1)
        if len(candidates) == 0:
            raise ValueError("Cannot sample negatives because no valid candidates remain after positive exclusion.")

        candidate_tensor = torch.tensor(candidates, dtype=torch.long)
        if len(candidates) >= num_negatives:
            sampled_indices = torch.randperm(len(candidates), generator=generator)[:num_negatives]
            return [int(value) for value in candidate_tensor.index_select(0, sampled_indices).tolist()]

        shuffled_indices = torch.randperm(len(candidates), generator=generator)
        sampled_ids = [int(value) for value in candidate_tensor.index_select(0, shuffled_indices).tolist()]
        extra_indices = torch.randint(
            len(candidates), (num_negatives - len(sampled_ids),), generator=generator
        )
        sampled_ids.extend(int(value) for value in candidate_tensor.index_select(0, extra_indices).tolist())
        return sampled_ids

    def _sample_negative_item_ids(
        self,
        user_ids: List[int],
        target_item_ids: List[int],
        num_negatives: int = 1,
        sample_indices: Optional[List[int]] = None,
        chunk_indices: Optional[List[int]] = None,
        epoch: int = 0,
        seed: int = 0,
        chunk_size: int = 0,
    ) -> List[List[int]]:
        """Sample random negative items while excluding every known positive item for each user."""
        num_negatives = max(int(num_negatives), 1)
        if len(self.all_catalog_item_ids) == 0:
            raise ValueError("Cannot sample negative items because the item catalog is empty.")

        use_chunking = chunk_size > 0 and sample_indices is not None and chunk_indices is not None
        sampled_item_id_groups: List[List[int]] = []
        for row_idx, (user_id, target_item_id) in enumerate(zip(user_ids, target_item_ids)):
            positive_items = self.user_positive_items.get(int(user_id), set())
            candidates = [
                item_id for item_id in self.all_catalog_item_ids if item_id != int(target_item_id) and item_id not in positive_items
            ]
            if not use_chunking:
                sampled_item_id_groups.append(self._sample_random_candidates(candidates, num_negatives))
                continue

            if len(candidates) < num_negatives:
                raise ValueError(
                    f"Cannot create {num_negatives} non-overlapping BPR negatives for user {user_id}: "
                    f"only {len(candidates)} candidates remain."
                )

            mixed_seed = int(seed) & 0x7FFFFFFFFFFFFFFF
            for value in (
                int(epoch),
                int(sample_indices[row_idx]),
                int(user_id),
                int(target_item_id),
            ):
                mixed_seed = (
                    mixed_seed * 6364136223846793005 + (value & 0x7FFFFFFFFFFFFFFF) + 1442695040888963407
                ) & 0x7FFFFFFFFFFFFFFF

            generator = torch.Generator(device="cpu")
            generator.manual_seed(mixed_seed)
            negative_pool = self._sample_random_candidates(candidates, num_negatives, generator=generator)
            chunk_index = int(chunk_indices[row_idx])
            chunk_start = chunk_index * chunk_size
            chunk_end = chunk_start + chunk_size
            if chunk_start < 0 or chunk_end > num_negatives:
                raise ValueError(
                    f"Invalid BPR negative chunk {chunk_index}: slice [{chunk_start}:{chunk_end}] "
                    f"is outside the {num_negatives}-item pool."
                )
            sampled_item_id_groups.append(negative_pool[chunk_start:chunk_end])

        return sampled_item_id_groups

    def _sample_negative_user_ids(
        self,
        user_ids: List[int],
        target_item_ids: List[int],
        num_negatives: int = 10,
    ) -> List[List[int]]:
        """Sample random negative users that did not interact with the target item."""
        num_negatives = max(int(num_negatives), 1)
        if int(self.num_users) <= 0:
            raise ValueError("Cannot sample negative users because the user table is empty.")

        sampled_user_id_groups: List[List[int]] = []
        for user_id, target_item_id in zip(user_ids, target_item_ids):
            positive_users = self.item_positive_users.get(int(target_item_id), set())
            candidates = [
                candidate_user_id
                for candidate_user_id in range(int(self.num_users))
                if candidate_user_id != int(user_id) and candidate_user_id not in positive_users
            ]
            sampled_user_id_groups.append(self._sample_random_candidates(candidates, num_negatives))

        return sampled_user_id_groups

    def _project_graph_features(self, graph_embs: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        """Cast raw LightGCN embeddings into the requested dtype while staying in graph space."""
        return graph_embs.to(dtype=target_dtype)

    def _project_item_features_for_ranking(
        self, graph_embs: torch.Tensor, target_dtype: torch.dtype
    ) -> torch.Tensor:
        """Project LightGCN item embeddings into the shared recommendation space."""
        if self._get_recommendation_projection_mode() == "single":
            return graph_embs.to(dtype=target_dtype)
        return self._forward_float_module_with_aligned_dtype(self.recommendation_dual_item_proj, graph_embs)

    def _get_recommendation_item_norm_mode(self) -> str:
        """Return item-table normalization mode for ranking ('l2', 'mean_norm', or 'none')."""
        env_mode = os.environ.get("RECOMMENDATION_ITEM_NORM_MODE", "").strip().lower()
        if env_mode:
            mode = env_mode
        else:
            mode = str(getattr(self.config, "recommendation_item_norm_mode", "l2") or "l2").strip().lower()
        if mode not in {"l2", "mean_norm", "none"}:
            raise ValueError(
                f"Invalid RECOMMENDATION_ITEM_NORM_MODE={mode!r}; expected one of 'l2', 'mean_norm', 'none'."
            )
        return mode

    def _normalize_item_table_for_ranking(self, projected_item_embs: torch.Tensor) -> torch.Tensor:
        """Normalize or globally scale the item table according to the active ranking norm mode."""
        mode = self._get_recommendation_item_norm_mode()
        if getattr(self, "_logged_item_norm_mode", None) != mode:
            norms = projected_item_embs.float().norm(dim=-1)
            logger.info_rank0(
                f"RECOMMENDATION_ITEM_NORM_MODE={mode} "
                f"(raw_item_norm mean={norms.mean().item():.4f}, std={norms.std().item():.4f})"
            )
            self._logged_item_norm_mode = mode
        if mode == "l2":
            return F.normalize(projected_item_embs, dim=-1)
        if mode == "mean_norm":
            item_norms = projected_item_embs.float().norm(dim=-1)
            mean_norm = item_norms.mean().clamp_min(1e-6)
            return (projected_item_embs.float() / mean_norm).to(dtype=projected_item_embs.dtype)
        return projected_item_embs

    def _project_graph_features_for_llm(self, graph_embs: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        """Project raw graph embeddings into Qwen hidden space for legacy special-token injection."""
        projected_embs = self._forward_float_module_with_aligned_dtype(self.shared_graph_proj, graph_embs)
        return projected_embs.to(dtype=target_dtype)

    def _project_semantic_features_for_llm(self, semantic_embs: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        """Project pretrained text-encoder item embeddings into Qwen hidden space."""
        projected_embs = self._forward_float_module_with_aligned_dtype(self.semantic_proj, semantic_embs)
        return projected_embs.to(dtype=target_dtype)

    def _compute_segt_loss(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.LongTensor,
        target_item_ids: torch.LongTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Align semantic-token readout hidden states to frozen LLM text-summary item embeddings."""
        llm_item_embs = getattr(self, "llm_item_embs", None)
        if not torch.is_tensor(llm_item_embs) or llm_item_embs.numel() == 0:
            raise RuntimeError(
                "SEGT training is enabled, but llm_item_embs is unavailable. "
                "Set `segt_llm_item_embs_path`/SEGT_LLM_ITEM_EMBS_PATH."
            )
        if int(llm_item_embs.shape[-1]) != int(hidden_states.shape[-1]):
            raise RuntimeError(
                f"SEGT teacher hidden dim mismatch: teacher={tuple(llm_item_embs.shape)}, "
                f"student_hidden={tuple(hidden_states.shape)}."
            )

        summary_mask = self._summary_emb_placeholder_mask(input_ids).to(device=hidden_states.device)
        target_item_ids = target_item_ids.to(device=hidden_states.device, dtype=torch.long)
        summary_count = summary_mask.sum(dim=1)
        valid_mask = summary_count.eq(1) & target_item_ids.ge(0) & target_item_ids.lt(int(llm_item_embs.shape[0]))
        valid_count = int(valid_mask.sum().detach().item())
        zero = hidden_states.sum() * 0.0
        if valid_count <= 0:
            return zero, zero, zero, {"valid_sample_count": 0.0}

        row_indices = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        summary_positions = summary_mask.to(dtype=torch.long).argmax(dim=1).index_select(0, row_indices)
        student_hidden = hidden_states[row_indices, summary_positions, :].float()
        teacher_hidden = llm_item_embs.to(device=hidden_states.device, dtype=torch.float32).index_select(
            0, target_item_ids.index_select(0, row_indices)
        ).detach()

        student_hidden = F.normalize(student_hidden, dim=-1)
        teacher_hidden = F.normalize(teacher_hidden, dim=-1)
        temperature = float(getattr(self, "segt_infonce_temperature", 0.07))
        if temperature <= 0:
            raise ValueError("`segt_infonce_temperature` must be greater than 0.")
        logits = torch.matmul(student_hidden, teacher_hidden.transpose(0, 1)) / temperature
        targets = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
        infonce_loss = F.cross_entropy(logits, targets)
        cos_loss = (1.0 - F.cosine_similarity(student_hidden, teacher_hidden, dim=-1)).mean()
        recognition_loss = infonce_loss + float(getattr(self, "segt_cos_loss_weight", 0.1)) * cos_loss
        return infonce_loss, cos_loss, recognition_loss, {"valid_sample_count": float(valid_count)}

    def _compute_segt_category_loss(
        self,
        logits: torch.Tensor,
        labels: torch.LongTensor,
        segt_category_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute 18-way MovieLens category BCE from Yes/No answer logits."""
        zero = logits.sum() * 0.0
        yes_token_ids = [int(token_id) for token_id in getattr(self, "segt_yes_token_ids", [])]
        no_token_ids = [int(token_id) for token_id in getattr(self, "segt_no_token_ids", [])]
        yes_token_ids = [token_id for token_id in yes_token_ids if 0 <= token_id < int(logits.shape[-1])]
        no_token_ids = [token_id for token_id in no_token_ids if 0 <= token_id < int(logits.shape[-1])]
        if not yes_token_ids or not no_token_ids:
            raise RuntimeError(
                "SEGT category BCE requires resolved Yes/No token ids. "
                f"yes={yes_token_ids}, no={no_token_ids}."
            )

        labels = labels.to(device=logits.device, dtype=torch.long)
        category_labels = segt_category_labels.to(device=logits.device, dtype=torch.float32)
        if category_labels.dim() == 1:
            category_labels = category_labels.unsqueeze(0)
        if category_labels.shape[0] != labels.shape[0]:
            raise RuntimeError(
                f"SEGT category label batch mismatch: labels={tuple(category_labels.shape)}, "
                f"input={tuple(labels.shape)}."
            )
        num_categories = int(category_labels.shape[1])
        if num_categories <= 0:
            return zero, {"valid_sample_count": 0.0, "valid_answer_count": 0.0}

        answer_mask = torch.zeros_like(labels, dtype=torch.bool)
        for token_id in yes_token_ids + no_token_ids:
            answer_mask |= labels.eq(int(token_id))

        yes_token_tensor = torch.tensor(yes_token_ids, device=logits.device, dtype=torch.long)
        no_token_tensor = torch.tensor(no_token_ids, device=logits.device, dtype=torch.long)
        score_rows = []
        target_rows = []
        valid_sample_count = 0
        valid_answer_count = 0
        for row_idx in range(int(labels.shape[0])):
            answer_positions = answer_mask[row_idx].nonzero(as_tuple=False).squeeze(-1)
            if int(answer_positions.numel()) < num_categories:
                continue
            answer_positions = answer_positions[:num_categories]
            if bool(answer_positions.le(0).any().item()):
                continue
            answer_logits = logits[row_idx, answer_positions - 1, :].float()
            yes_scores = torch.logsumexp(answer_logits.index_select(-1, yes_token_tensor), dim=-1)
            no_scores = torch.logsumexp(answer_logits.index_select(-1, no_token_tensor), dim=-1)
            score_rows.append(yes_scores - no_scores)
            target_rows.append(category_labels[row_idx, :num_categories])
            valid_sample_count += 1
            valid_answer_count += num_categories

        if not score_rows:
            return zero, {"valid_sample_count": 0.0, "valid_answer_count": 0.0}

        scores = torch.stack(score_rows, dim=0)
        targets = torch.stack(target_rows, dim=0)
        category_loss = F.binary_cross_entropy_with_logits(scores, targets)
        return category_loss, {
            "valid_sample_count": float(valid_sample_count),
            "valid_answer_count": float(valid_answer_count),
        }

    def _project_collab_features_for_llm(
        self, collab_embs: torch.Tensor, target_dtype: torch.dtype, num_tokens: int = 1
    ) -> torch.Tensor:
        """Project LightGCN/SASRec collaborative embeddings into Qwen hidden space."""
        arch = getattr(self.config, "collab_proj_arch", "legacy")
        projected_embs = self._forward_float_module_with_aligned_dtype(self.collab_proj, collab_embs)
        if arch == "linear_ln_rms_1tok_repeat4_gated":
            base_rms = getattr(self.config, "collab_proj_target_rms", None)
            if base_rms is None or base_rms <= 0:
                raise RuntimeError("Initialize collab output RMS after loading the model weights.")
            h = projected_embs.float() * float(base_rms)
            if int(num_tokens) == 4:
                projected_embs = h.repeat_interleave(4, dim=0)
            elif int(num_tokens) == 1:
                projected_embs = h
            else:
                raise ValueError(f"Unsupported num_tokens={num_tokens} for {arch}")
            return projected_embs.to(dtype=target_dtype)
        if arch in ("linear_ln_rms_4tok", "linear_ln_rms_8tok"):
            _mult = 8 if arch == "linear_ln_rms_8tok" else 4
            scale = getattr(self.config, "collab_proj_target_rms", None)
            if scale is None or scale <= 0:
                raise RuntimeError("Initialize collab output RMS after loading the model weights.")
            h = projected_embs.float().view(collab_embs.shape[0], _mult, self.config.hidden_size)
            h = h * (float(scale) / h.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt())
            if int(num_tokens) == _mult:
                projected_embs = h.reshape(collab_embs.shape[0] * _mult, self.config.hidden_size)
            elif int(num_tokens) == 1:
                h_avg = h.mean(dim=1)
                projected_embs = h_avg * (float(scale) / h_avg.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt())
            else:
                raise ValueError(f"Unsupported num_tokens={num_tokens} for {arch}")
            return projected_embs.to(dtype=target_dtype)
        if arch == "ln_rms":
            scale = getattr(self.config, "collab_proj_target_rms", None)
            if scale is None or scale <= 0:
                raise RuntimeError("Initialize collab output RMS after loading the model weights.")
            projected_embs = projected_embs.float()
            projected_embs = projected_embs * (
                float(scale) / projected_embs.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            )
        return projected_embs.to(dtype=target_dtype)

    @torch.no_grad()
    def initialize_collab_output_rms(self):
        if getattr(self.config, "collab_proj_arch", "legacy") not in ("ln_rms", "linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated"):
            return
        if getattr(self.config, "collab_proj_target_rms", None) is not None:
            if not math.isfinite(self.config.collab_proj_target_rms) or self.config.collab_proj_target_rms <= 0:
                raise ValueError("Invalid saved collab_proj_target_rms.")
            return
        weight = self.get_input_embeddings().weight
        if weight.is_meta:
            raise RuntimeError("Cannot calibrate collab projection from meta embeddings.")
        square_sum = sum(chunk.float().square().sum(dtype=torch.float64).item() for chunk in weight.split(1024))
        self.config.collab_proj_target_rms = math.sqrt(square_sum / weight.numel())
        if getattr(self.config, "collab_proj_arch", "legacy") == "linear_ln_rms_1tok_repeat4_gated":
            if hasattr(self.collab_proj, "rms_gate"):
                self.collab_proj.rms_gate.scale.fill_(0.05)
                logger.info("Initialized collab_proj.rms_gate.scale = %.4f", float(self.collab_proj.rms_gate.scale.item()))
        logger.info("Calibrated collab output RMS: %.8f", self.config.collab_proj_target_rms)

    def _get_special_token_embedding_by_id(
        self, token_id: Optional[int], device: torch.device, target_dtype: torch.dtype
    ) -> torch.Tensor:
        if token_id is None:
            raise ValueError("Cannot fetch embedding for an unresolved special token id.")
        return self.model.embed_tokens(
            torch.tensor([int(token_id)], dtype=torch.long, device=device)
        ).to(device=device, dtype=target_dtype)

    def _interleave_placeholder_mask(self, input_ids: torch.LongTensor) -> torch.Tensor:
        self._ensure_special_token_ids()
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for token_id in (self.item_emb_id, self.user_emb_id):
            if token_id is not None:
                mask |= input_ids == int(token_id)
        return mask

    def _step3_query_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        response_start_positions: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Locate the single Step 3 <|item_emb|> readout without matching prompt examples."""
        self._ensure_special_token_ids()
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        if (
            not bool(getattr(self, "enable_step3_query_token", False))
            or self.item_emb_id is None
        ):
            return mask
        patterns = self._get_recommendation_query_anchor_patterns()
        if patterns is None:
            return mask
        step3_pattern, _ = patterns
        starts = response_start_positions or [0 for _ in range(int(input_ids.shape[0]))]
        for batch_idx in range(int(input_ids.shape[0])):
            row_ids = [int(token_id) for token_id in input_ids[batch_idx].detach().cpu().tolist()]
            start = int(starts[batch_idx]) if batch_idx < len(starts) else 0
            step3_positions = self._find_token_subsequence(row_ids, step3_pattern, start=max(0, start))
            if not step3_positions:
                continue
            step3_start = int(step3_positions[-1] + len(step3_pattern))
            for token_idx in range(step3_start, len(row_ids)):
                if row_ids[token_idx] == int(self.item_emb_id):
                    mask[batch_idx, token_idx] = True
                    break
        return mask

    def _resolve_interleave_response_start_positions(
        self,
        input_ids: torch.LongTensor,
        labels: Optional[torch.LongTensor] = None,
        explicit_positions=None,
    ) -> List[int]:
        """Resolve the first response position for each row.

        Training batches can derive the boundary from the first non-ignored label.
        Full replay passes the prompt length explicitly because it has no labels.
        """
        batch_size = int(input_ids.shape[0])
        sequence_length = int(input_ids.shape[1])
        if explicit_positions is not None:
            if torch.is_tensor(explicit_positions):
                raw_positions = explicit_positions.detach().cpu().reshape(-1).tolist()
            elif isinstance(explicit_positions, (list, tuple)):
                raw_positions = list(explicit_positions)
            else:
                raw_positions = [explicit_positions]
            positions = []
            for batch_idx in range(batch_size):
                value = raw_positions[batch_idx] if batch_idx < len(raw_positions) else sequence_length
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    value = sequence_length
                positions.append(max(0, min(value, sequence_length)))
            return positions

        if torch.is_tensor(labels) and labels.ndim == 2:
            positions = []
            for batch_idx in range(batch_size):
                valid_positions = (labels[batch_idx, :sequence_length] != -100).nonzero(as_tuple=False)
                if valid_positions.numel() == 0:
                    positions.append(sequence_length)
                else:
                    positions.append(int(valid_positions[0].item()))
            return positions

        return [sequence_length for _ in range(batch_size)]

    @staticmethod
    def _interleave_response_scope_mask(input_ids: torch.LongTensor, response_start_positions: List[int]) -> torch.Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        starts = torch.tensor(response_start_positions, device=input_ids.device, dtype=positions.dtype).unsqueeze(1)
        return positions >= starts

    def _target_user_id_list_from_user_ids(self, user_ids) -> List[int]:
        if torch.is_tensor(user_ids):
            return [int(user_id) for user_id in user_ids.detach().cpu().reshape(-1).tolist()]
        if isinstance(user_ids, (list, tuple)):
            return [int(user_id) for user_id in user_ids]
        return []

    def _placeholder_step(self, text: str, char_pos: int) -> Optional[int]:
        last_step = None
        for step_match in re.finditer(r"Step\s*([123])", text[:char_pos], flags=re.IGNORECASE):
            try:
                last_step = int(step_match.group(1))
            except (TypeError, ValueError):
                continue
        return last_step

    def _zero_graph_emb(
        self,
        reference_embs: Optional[torch.Tensor],
        fallback_device: Optional[torch.device] = None,
        fallback_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if reference_embs is not None:
            return reference_embs.new_zeros((1, self.lightgcn_dim))
        return torch.zeros(
            1,
            self.lightgcn_dim,
            device=fallback_device if fallback_device is not None else self.device,
            dtype=fallback_dtype if fallback_dtype is not None else torch.float32,
        )

    def _select_step2_user_graph_emb(
        self,
        batch_idx: int,
        item_id: Optional[int],
        target_user_id_list: List[int],
        lightgcn_item_embs: Optional[torch.Tensor],
        lightgcn_user_embs: Optional[torch.Tensor],
        fallback_device: Optional[torch.device] = None,
        fallback_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        reference_embs = lightgcn_user_embs if lightgcn_user_embs is not None else lightgcn_item_embs
        debug_record = {
            "step": 2,
            "embedding_type": "neighbor_user",
            "batch_idx": batch_idx,
            "item_id": item_id,
            "source_item_id": item_id,
            "target_user_id": None,
            "selected_user_id": None,
            "embedding_id": None,
            "embedding_id_valid": False,
            "status": "fallback_zero",
            "reason": None,
            "neighbor_count": 0,
        }
        if item_id is None:
            debug_record["reason"] = "missing_item_id"
            return self._zero_graph_emb(reference_embs, fallback_device, fallback_dtype), debug_record
        if lightgcn_user_embs is None:
            debug_record["reason"] = "missing_user_embs"
            return self._zero_graph_emb(reference_embs, fallback_device, fallback_dtype), debug_record
        if batch_idx >= len(target_user_id_list):
            debug_record["reason"] = "missing_target_user_id"
            return self._zero_graph_emb(reference_embs, fallback_device, fallback_dtype), debug_record

        target_user_id = int(target_user_id_list[batch_idx])
        debug_record["target_user_id"] = target_user_id
        if not (0 <= target_user_id < lightgcn_user_embs.shape[0]):
            debug_record["reason"] = "invalid_target_user"
            return self._zero_graph_emb(reference_embs, fallback_device, fallback_dtype), debug_record

        neighbor_user_ids = [
            int(user_id)
            for user_id in self.item_positive_users.get(int(item_id), set())
            if 0 <= int(user_id) < lightgcn_user_embs.shape[0] and int(user_id) != target_user_id
        ]
        debug_record["neighbor_count"] = len(neighbor_user_ids)
        if len(neighbor_user_ids) == 0:
            debug_record["reason"] = "no_neighbor_users"
            return self._zero_graph_emb(lightgcn_user_embs, fallback_device, fallback_dtype), debug_record

        neighbor_index = torch.tensor(neighbor_user_ids, dtype=torch.long, device=lightgcn_user_embs.device)
        neighbor_embs = lightgcn_user_embs.index_select(0, neighbor_index)
        target_emb = lightgcn_user_embs[target_user_id : target_user_id + 1]
        similarity = (F.normalize(neighbor_embs, dim=-1) * F.normalize(target_emb, dim=-1)).sum(dim=-1)
        best_idx = int(torch.argmax(similarity).item())
        debug_record["selected_user_id"] = int(neighbor_user_ids[best_idx])
        debug_record["embedding_id"] = int(neighbor_user_ids[best_idx])
        debug_record["embedding_id_valid"] = True
        debug_record["status"] = "success_user"
        return neighbor_embs[best_idx : best_idx + 1], debug_record

    def _extract_history_item_ids_from_text(self, text: str) -> List[int]:
        """Extract ordered item ids from the user history line in the rendered prompt."""
        if not text:
            return []

        start = 0
        history_marker = 'Each interacted item is represented in the format "item_id#item_name":'
        marker_pos = text.find(history_marker)
        if marker_pos >= 0:
            line_start = text.find("\n", marker_pos)
            if line_start >= 0:
                start = line_start + 1

        end_candidates = []
        for marker in ("\n\nPlease reason", "\n\nStep 1", "Step 1 (User History):"):
            marker_index = text.find(marker, start)
            if marker_index >= 0:
                end_candidates.append(marker_index)
        end = min(end_candidates) if end_candidates else len(text)
        history_text = text[start:end]

        item_ids: List[int] = []
        seen_item_ids = set()
        for match in re.finditer(r"(?<!\d)(\d+)\s*#", history_text):
            item_id = int(match.group(1))
            if item_id in seen_item_ids:
                continue
            seen_item_ids.add(item_id)
            item_ids.append(item_id)
        return item_ids

    def _extract_response_step_section(self, text: str, step: int) -> str:
        # The prompt contains format examples with the same Step markers.  The
        # generated/teacher-forced response is the last occurrence in the sequence.
        marker_pattern = re.compile(
            rf"Step\s*{int(step)}(?:\s*\([^\r\n]*\))?\s*:",
            flags=re.IGNORECASE,
        )
        marker_matches = list(marker_pattern.finditer(text))
        if not marker_matches:
            return ""
        marker_match = marker_matches[-1]
        start = int(marker_match.start())
        next_positions = []
        separator_position = text.find("###", marker_match.end())
        if separator_position >= 0:
            next_positions.append(separator_position)
        next_step_match = re.search(
            rf"Step\s*{int(step) + 1}(?:\s*\([^\r\n]*\))?\s*:",
            text[marker_match.end() :],
            flags=re.IGNORECASE,
        )
        if next_step_match is not None:
            next_positions.append(int(marker_match.end() + next_step_match.start()))
        end = min(next_positions) if next_positions else len(text)
        return text[start:end]

    def _extract_explicit_interleave_item_ids(self, text: str, step: int) -> List[int]:
        section = self._extract_response_step_section(text, step)
        if not section:
            return []
        item_ids = []
        for match in re.finditer(
            r"<item_name>(?P<content>(?:(?!</item_name>).)*)</item_name>"
            r"(?:\s*<item_id>\s*(?P<legacy_id>\d+)\s*</item_id>)?",
            section,
            flags=re.DOTALL,
        ):
            content = match.group("content").strip()
            id_name = re.fullmatch(r"(\d+)\s*#(.*)", content, flags=re.DOTALL)
            if id_name is not None:
                item_ids.append(self._canonicalize_interleave_item_id(int(id_name.group(1)), id_name.group(2)))
            elif match.group("legacy_id") is not None:
                item_ids.append(int(match.group("legacy_id")))
            elif re.fullmatch(r"\d+", content):
                item_ids.append(int(content))
        return item_ids

    def _extract_trigger_item_id(self, text: str) -> Optional[int]:
        """Read the item ID from the item-name wrapper that triggered insertion."""
        match = re.search(
            r"<item_name>\s*(\d+)\s*#(?P<name>(?:(?!</item_name).)*)</item_name>?\s*$",
            text,
            flags=re.DOTALL,
        )
        if match is not None:
            return self._canonicalize_interleave_item_id(int(match.group(1)), str(match.group("name")))

        id_only_match = re.search(
            r"<item_name>\s*(\d+)\s*</item_name>?\s*$",
            text,
            flags=re.DOTALL,
        )
        return int(id_only_match.group(1)) if id_only_match is not None else None

    def _extract_step2_owner_item_ids(self, text: str) -> List[int]:
        """Read only Step 2 ``For <item_name>...`` owner IDs.

        Neighbour profiles may mention other wrapped movies. Those auxiliary
        mentions do not own a ``<|user_emb|>`` payload and must not shift the
        occurrence-to-item alignment during generation decode.
        """
        section = self._extract_response_step_section(text, step=2)
        if not section:
            return []
        no_miss = os.environ.get("EVAL_NO_MISS_RECOVERY", "0").strip().lower() in {"1", "true", "yes", "on"}
        item_sep = r"(?:(?:#|\s*)(?P<name>(?:(?!</item_name>).)*))?" if no_miss else r"(?:#(?P<name>(?:(?!</item_name>).)*))?"
        owner_ids: List[int] = []
        for match in re.finditer(
            r"(?:^|[\r\n]|<\|neighbour\|>|Step\s*2(?:\s*\([^\r\n]*\))?\s*:)\s*For\s+"
            r"<item_name>\s*(\d+)\s*" + item_sep + r"</item_name>\s*"
            r"<neighbor_emb>",
            section,
            flags=re.DOTALL | re.IGNORECASE,
        ):
            name_val = (match.group("name") or "").strip()
            owner_ids.append(
                self._canonicalize_interleave_item_id(int(match.group(1)), name_val)
                if name_val else int(match.group(1))
            )
        return owner_ids

    def _select_top_semantic_item_ids(
        self,
        batch_idx: int,
        text: str,
        target_user_id_list: List[int],
        lightgcn_item_embs: Optional[torch.Tensor],
        lightgcn_user_embs: Optional[torch.Tensor],
    ) -> Tuple[List[int], Dict[str, object]]:
        """Select top-k history items by cosine(target user GNN emb, item GNN emb)."""
        debug_record: Dict[str, object] = {
            "batch_idx": batch_idx,
            "target_user_id": None,
            "history_count": 0,
            "candidate_count": 0,
            "selected_item_ids": [],
            "reason": None,
        }
        explicit_item_ids = self._extract_adjacent_interleave_item_ids(text, step=1, kind="item")
        if not explicit_item_ids:
            explicit_item_ids = self._extract_explicit_interleave_item_ids(text, step=1)
        if explicit_item_ids:
            valid_item_ids = [
                int(item_id)
                for item_id in explicit_item_ids[: int(getattr(self, "semantic_injection_top_k", 5))]
                if lightgcn_item_embs is None or 0 <= int(item_id) < int(lightgcn_item_embs.shape[0])
            ]
            debug_record["history_count"] = len(explicit_item_ids)
            debug_record["candidate_count"] = len(valid_item_ids)
            debug_record["selected_item_ids"] = valid_item_ids
            debug_record["reason"] = "explicit_step1_item_ids"
            return valid_item_ids, debug_record

        history_item_ids = self._extract_history_item_ids_from_text(text)
        debug_record["history_count"] = len(history_item_ids)
        if batch_idx >= len(target_user_id_list):
            debug_record["reason"] = "missing_target_user_id"
            return [], debug_record
        target_user_id = int(target_user_id_list[batch_idx])
        debug_record["target_user_id"] = target_user_id
        if lightgcn_item_embs is None or lightgcn_user_embs is None:
            debug_record["reason"] = "missing_lightgcn_embs"
            return [], debug_record
        if not (0 <= target_user_id < lightgcn_user_embs.shape[0]):
            debug_record["reason"] = "invalid_target_user"
            return [], debug_record

        positive_items = self.user_positive_items.get(target_user_id, set())
        candidate_item_ids = [
            int(item_id)
            for item_id in history_item_ids
            if 0 <= int(item_id) < lightgcn_item_embs.shape[0] and int(item_id) in positive_items
        ]
        debug_record["candidate_count"] = len(candidate_item_ids)
        if not candidate_item_ids:
            debug_record["reason"] = "no_history_positive_intersection"
            return [], debug_record

        candidate_index = torch.tensor(candidate_item_ids, dtype=torch.long, device=lightgcn_item_embs.device)
        candidate_embs = lightgcn_item_embs.index_select(0, candidate_index)
        target_emb = lightgcn_user_embs[target_user_id : target_user_id + 1].to(device=candidate_embs.device)
        similarity = (F.normalize(candidate_embs, dim=-1) * F.normalize(target_emb, dim=-1)).sum(dim=-1)
        top_k = min(max(1, int(getattr(self, "semantic_injection_top_k", 5))), len(candidate_item_ids))
        top_indices = torch.topk(similarity, k=top_k, largest=True).indices.detach().cpu().tolist()
        selected_item_ids = [int(candidate_item_ids[index]) for index in top_indices]
        debug_record["selected_item_ids"] = selected_item_ids
        return selected_item_ids, debug_record

    def _select_step2_item_ids(self, text: str, fallback_item_ids: List[int]) -> List[int]:
        step2_items = self._extract_adjacent_interleave_items(text, step=2, kind="user")
        if step2_items:
            explicit_item_ids = [item_id for item_id, _ in step2_items]
        else:
            explicit_item_ids = self._extract_step2_owner_item_ids(text)
        if explicit_item_ids:
            return explicit_item_ids[: int(getattr(self, "semantic_injection_top_k", 5))]
        return fallback_item_ids

    @staticmethod
    def _normalize_interleave_item_name(item_name: str) -> str:
        normalized = re.sub(r"\s+", " ", str(item_name)).strip()
        normalized = re.sub(r"\s*\(\d{4}\)\s*$", "", normalized).strip()
        trailing_article = re.match(r"^(?P<title>.+),\s*(?P<article>The|A|An)$", normalized, flags=re.IGNORECASE)
        if trailing_article is not None:
            normalized = f"{trailing_article.group('article')} {trailing_article.group('title')}"
        return normalized.casefold()

    def _canonicalize_interleave_item_id(self, item_id: int, item_name: str) -> int:
        """Resolve a unique catalog title to its internal ID, retaining ambiguous IDs."""
        title_lookup = getattr(self, "_interleave_item_title_lookup", None)
        if title_lookup is None:
            title_lookup = {}
            for catalog_item_id, catalog_title in getattr(self, "item_title_dict", {}).items():
                try:
                    catalog_item_id = int(catalog_item_id)
                except (TypeError, ValueError):
                    continue
                key = self._normalize_interleave_item_name(catalog_title)
                if key:
                    title_lookup.setdefault(key, set()).add(catalog_item_id)
            self._interleave_item_title_lookup = title_lookup

        candidates = title_lookup.get(self._normalize_interleave_item_name(item_name), set())
        if len(candidates) == 1:
            return int(next(iter(candidates)))
        return int(item_id)

    def _extract_adjacent_interleave_items(
        self,
        text: str,
        step: int,
        kind: str,
        canonicalize: bool = True,
        recovered_owners: Optional[List[Dict[str, object]]] = None,
    ) -> List[Tuple[int, str]]:
        """Read ``(item_id, normalized_name)`` from payload-owning wrapper pairs."""
        section = self._extract_response_step_section(text, step)
        if not section:
            return []
        if kind == "item":
            wrapper_open, token, wrapper_close = "<item_emb>", "<|item_emb|>", "</item_emb>"
        elif kind == "user":
            wrapper_open, token, wrapper_close = "<neighbor_emb>", "<|user_emb|>", "</neighbor_emb>"
        else:
            return []
        pattern = re.compile(
            r"<item_name>(?P<content>(?:(?!</item_name>).)*)</item_name>\s*"
            + re.escape(wrapper_open)
            + r"\s*"
            + re.escape(token)
            + r"\s*"
            + re.escape(wrapper_close),
            flags=re.DOTALL,
        )
        no_miss = os.environ.get("EVAL_NO_MISS_RECOVERY", "0").strip().lower() in {"1", "true", "yes", "on"}
        explicit_pat = r"(\d+)\s*(?:(?:#|\s*)(?P<name>.*))?" if no_miss else r"(\d+)\s*(?:#(?P<name>.*))?"
        items = []
        for match in pattern.finditer(section):
            content = match.group("content").strip()
            explicit = re.fullmatch(explicit_pat, content, flags=re.DOTALL)
            if explicit is None:
                # Repair only the payload lookup, never the input text or LM labels.
                # A stray closing tag is tolerated only with an unambiguous catalog title.
                item_name = re.sub(r"</[A-Za-z_][A-Za-z0-9_]*\s*>", "", content).strip()
                item_id = self._canonicalize_interleave_item_id(-1, item_name)
                if item_id < 0:
                    continue
                if recovered_owners is not None:
                    recovered_owners.append({"step": step, "kind": kind, "raw_content": content,
                                             "item_id": item_id, "reason": "unique_catalog_title"})
            else:
                item_id = int(explicit.group(1))
                item_name = (explicit.group("name") or "").strip() if no_miss else (explicit.group("name") or "")
            if canonicalize and item_name:
                item_id = self._canonicalize_interleave_item_id(item_id, item_name)
            items.append((item_id, self._normalize_interleave_item_name(item_name)))
        return items

    def _extract_adjacent_interleave_item_ids(self, text: str, step: int, kind: str) -> List[int]:
        """Read item IDs from the item-name/wrapper pairs that own each payload token."""
        return [item_id for item_id, _ in self._extract_adjacent_interleave_items(text, step, kind)]

    def _get_semantic_item_table(self) -> torch.Tensor:
        semantic_item_embs = getattr(self, "semantic_item_embs", None)
        if not torch.is_tensor(semantic_item_embs) or semantic_item_embs.numel() == 0:
            raise RuntimeError(
                "Semantic item embedding table is unavailable. Set `semantic_item_embs_path`/SEMANTIC_ITEM_EMBS_PATH "
                "to a precomputed [num_items, semantic_dim] tensor before enabling <|semantic_emb|> injection."
            )
        if semantic_item_embs.dim() != 2 or int(semantic_item_embs.shape[0]) != int(self.num_items):
            raise RuntimeError(
                f"Invalid semantic item embedding table shape={tuple(semantic_item_embs.shape)}; "
                f"expected first dimension num_items={self.num_items}."
            )
        return semantic_item_embs

    def _build_special_token_fallback_payload(
        self, token_id: Optional[int], device: torch.device, target_dtype: torch.dtype
    ) -> torch.Tensor:
        return self._get_special_token_embedding_by_id(token_id, device, target_dtype)

    def _build_item_payload_for_item(
        self,
        item_id: int,
        lightgcn_item_embs: Optional[torch.Tensor],
        target_dtype: torch.dtype,
        fallback_device: torch.device,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        debug_record: Dict[str, object] = {
            "step": 1,
            "embedding_type": "item",
            "item_id": int(item_id),
            "source_item_id": int(item_id),
            "embedding_id": int(item_id),
            "embedding_id_valid": False,
            "status": "fallback_token",
            "reason": None,
        }
        if lightgcn_item_embs is None:
            debug_record["reason"] = "missing_item_embs"
            return self._build_special_token_fallback_payload(self.item_emb_id, fallback_device, target_dtype), debug_record
        if not (0 <= int(item_id) < int(lightgcn_item_embs.shape[0])):
            debug_record["reason"] = "invalid_item_id"
            return self._build_special_token_fallback_payload(self.item_emb_id, fallback_device, target_dtype), debug_record
        raw_item_emb = lightgcn_item_embs[int(item_id) : int(item_id) + 1]
        payload = self._project_collab_features_for_llm(raw_item_emb, target_dtype).to(
            device=fallback_device, dtype=target_dtype
        )
        debug_record["status"] = "success_item"
        debug_record["embedding_id_valid"] = True
        return payload, debug_record

    def _build_semantic_payload_for_item(
        self, item_id: int, target_dtype: torch.dtype, fallback_device: torch.device
    ) -> torch.Tensor:
        semantic_item_embs = self._get_semantic_item_table()
        if not (0 <= int(item_id) < int(semantic_item_embs.shape[0])):
            raise IndexError(f"Semantic item id out of range: {item_id}")
        raw_semantic_emb = semantic_item_embs[int(item_id) : int(item_id) + 1]
        return self._project_semantic_features_for_llm(raw_semantic_emb, target_dtype).to(
            device=fallback_device, dtype=target_dtype
        )

    def _build_collab_payload_for_item(
        self,
        batch_idx: int,
        item_id: int,
        target_user_id_list: List[int],
        lightgcn_item_embs: Optional[torch.Tensor],
        lightgcn_user_embs: Optional[torch.Tensor],
        target_dtype: torch.dtype,
        fallback_device: torch.device,
        fallback_token_id: Optional[int],
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        raw_collab_emb, debug_record = self._select_step2_user_graph_emb(
            batch_idx,
            int(item_id),
            target_user_id_list,
            lightgcn_item_embs,
            lightgcn_user_embs,
            fallback_device,
            target_dtype,
        )
        if str(debug_record.get("status")) != "success_user":
            fallback_payload = self._build_special_token_fallback_payload(fallback_token_id, fallback_device, target_dtype)
            return fallback_payload, debug_record
        collab_payload = self._project_collab_features_for_llm(raw_collab_emb, target_dtype).to(
            device=fallback_device, dtype=target_dtype
        )
        return collab_payload, debug_record

    @staticmethod
    def _annotate_interleave_id_validation(
        debug_record: Dict[str, object], expected_source_item_id: Optional[int]
    ) -> Dict[str, object]:
        """Attach auditable source/embedding IDs to one injected payload."""
        if expected_source_item_id is not None:
            expected_source_item_id = int(expected_source_item_id)
        source_item_id = debug_record.get("source_item_id", debug_record.get("item_id"))
        if source_item_id is not None:
            source_item_id = int(source_item_id)
        debug_record["expected_source_item_id"] = expected_source_item_id
        debug_record["source_item_id"] = source_item_id
        source_match = expected_source_item_id is not None and source_item_id == expected_source_item_id
        debug_record["source_item_id_match"] = bool(source_match)

        status = str(debug_record.get("status", ""))
        embedding_id = debug_record.get("embedding_id")
        if embedding_id is not None:
            embedding_id = int(embedding_id)
        debug_record["embedding_id"] = embedding_id
        embedding_id_valid = bool(debug_record.get("embedding_id_valid", False))
        debug_record["embedding_id_valid"] = embedding_id_valid

        if not status.startswith("success"):
            debug_record["id_validation"] = "fallback"
            debug_record["id_match"] = False
        elif source_match and embedding_id_valid:
            debug_record["id_validation"] = "ok"
            debug_record["id_match"] = True
        else:
            debug_record["id_validation"] = "mismatch"
            debug_record["id_match"] = False
        return debug_record

    @staticmethod
    def _summarize_interleave_id_validation(records: List[Dict[str, object]]) -> Dict[str, object]:
        summary: Dict[str, object] = {
            "total": 0,
            "ok": 0,
            "mismatch": 0,
            "fallback": 0,
            "by_step": {
                "step1_item": {"total": 0, "ok": 0, "mismatch": 0, "fallback": 0, "records": []},
                "step2_user": {"total": 0, "ok": 0, "mismatch": 0, "fallback": 0, "records": []},
            },
        }
        for record in records:
            step = int(record.get("step", 0) or 0)
            key = "step1_item" if step == 1 else "step2_user" if step == 2 else None
            if key is None:
                continue
            validation = str(record.get("id_validation", "fallback"))
            step_summary = summary["by_step"][key]
            summary["total"] += 1
            step_summary["total"] += 1
            if validation not in {"ok", "mismatch", "fallback"}:
                validation = "fallback"
            summary[validation] += 1
            step_summary[validation] += 1
            # Keep the IDs in the event so a run can be audited without
            # reconstructing the selection from the raw token sequence.
            step_summary["records"].append(
                {
                    "batch_idx": record.get("batch_idx"),
                    "occurrence_idx": record.get("occurrence_idx"),
                    "expected_source_item_id": record.get("expected_source_item_id"),
                    "source_item_id": record.get("source_item_id"),
                    "embedding_id": record.get("embedding_id"),
                    "target_user_id": record.get("target_user_id"),
                    "selected_user_id": record.get("selected_user_id"),
                    "neighbor_count": record.get("neighbor_count"),
                    "embedding_type": record.get("embedding_type"),
                    "placeholder_position": record.get("placeholder_position"),
                    "payload_order": record.get("payload_order"),
                    "source_item_id_match": record.get("source_item_id_match"),
                    "embedding_id_valid": record.get("embedding_id_valid"),
                    "id_validation": validation,
                    "id_match": record.get("id_match"),
                    "status": record.get("status"),
                    "reason": record.get("reason"),
                }
            )
        return summary

    def _build_interleave_payload_for_occurrence(
        self,
        kind: str,
        batch_idx: int,
        occurrence_idx: int,
        selected_item_ids: List[int],
        target_user_id_list: List[int],
        lightgcn_item_embs: Optional[torch.Tensor],
        lightgcn_user_embs: Optional[torch.Tensor],
        target_dtype: torch.dtype,
        fallback_device: torch.device,
        expected_source_item_id: Optional[int] = None,
        sasrec_histories: Optional[List[Tuple[int, ...]]] = None,
        sasrec_gate_events: Optional[list] = None,
        num_tokens: int = 1,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        token_id_map = {
            "item": self.item_emb_id,
            "user": self.user_emb_id,
        }
        token_id = token_id_map.get(kind)
        debug_record: Dict[str, object] = {
            "kind": kind,
            "step": 1 if kind == "item" else 2,
            "embedding_type": "item" if kind == "item" else "neighbor_user",
            "batch_idx": batch_idx,
            "occurrence_idx": occurrence_idx,
            "item_id": None,
            "source_item_id": None,
            "embedding_id": None,
            "embedding_id_valid": False,
            "status": "fallback_token",
            "reason": None,
        }
        if expected_source_item_id is None and occurrence_idx < len(selected_item_ids):
            expected_source_item_id = int(selected_item_ids[occurrence_idx])
        if kind == "item" and not bool(getattr(self, "enable_item_token_injection", True)):
            debug_record["reason"] = "enable_item_token_injection_false"
            return (
                self._build_special_token_fallback_payload(token_id, fallback_device, target_dtype),
                self._annotate_interleave_id_validation(debug_record, expected_source_item_id),
            )
        if kind == "user" and not bool(getattr(self, "enable_user_token_injection", True)):
            debug_record["reason"] = "enable_user_token_injection_false"
            return (
                self._build_special_token_fallback_payload(token_id, fallback_device, target_dtype),
                self._annotate_interleave_id_validation(debug_record, expected_source_item_id),
            )
        if occurrence_idx >= len(selected_item_ids):
            debug_record["reason"] = "missing_selected_item"
            return (
                self._build_special_token_fallback_payload(token_id, fallback_device, target_dtype),
                self._annotate_interleave_id_validation(debug_record, expected_source_item_id),
            )

        item_id = int(selected_item_ids[occurrence_idx])
        debug_record["item_id"] = item_id
        if getattr(self, "cf_backend", "lightgcn") == "sasrec":
            if self.sasrec_evidence is None:
                raise RuntimeError("SASRec Evidence bundle was not installed")
            if sasrec_histories is None or batch_idx >= len(target_user_id_list):
                raise ValueError("SASRec Evidence requires the visible user history and ID")
            raw, provenance = self.sasrec_evidence.resolve(
                target_user_id_list[batch_idx], sasrec_histories[batch_idx], item_id, kind,
                self.config.sasrec_evidence_mode,
            )
            debug_record.update(provenance, source_item_id=item_id)
            if raw is None:
                payload = self._build_special_token_fallback_payload(token_id, fallback_device, target_dtype)
                if int(num_tokens) > 1:
                    payload = payload.repeat(int(num_tokens), 1)
            else:
                payload = self._project_collab_features_for_llm(
                    raw.to(device=fallback_device), target_dtype, num_tokens=int(num_tokens),
                )
                debug_record.update(status="success_" + kind, embedding_id_valid=True)
                if sasrec_gate_events is not None:
                    sasrec_gate_events.append(raw.squeeze(0))
            return payload, self._annotate_interleave_id_validation(debug_record, expected_source_item_id)
        if kind == "item":
            payload, item_debug = self._build_item_payload_for_item(
                item_id,
                lightgcn_item_embs,
                target_dtype,
                fallback_device,
            )
            debug_record.update(item_debug)
            debug_record["kind"] = kind
            return payload, self._annotate_interleave_id_validation(debug_record, expected_source_item_id)

        payload, collab_debug = self._build_collab_payload_for_item(
            batch_idx,
            item_id,
            target_user_id_list,
            lightgcn_item_embs,
            lightgcn_user_embs,
            target_dtype,
            fallback_device,
            token_id,
        )
        debug_record.update(collab_debug)
        debug_record["kind"] = kind
        if str(collab_debug.get("status")) == "success_user":
            debug_record["status"] = "success_user"
        else:
            debug_record["status"] = "fallback_token"
        return payload, self._annotate_interleave_id_validation(debug_record, expected_source_item_id)

    def get_batch_interleave_embs(
        self,
        input_ids,
        user_ids,
        lightgcn_item_embs,
        lightgcn_user_embs,
        target_dtype,
        response_start_positions=None,
        strict_response_alignment: bool = False,
        injection_phase: str = "prefill",
        graph_placeholder_mask: Optional[torch.BoolTensor] = None,
        evidence_corruption_seed: Optional[int] = None,
        evidence_state: Optional[dict] = None,
        sasrec_histories: Optional[List[Tuple[int, ...]]] = None,
        sasrec_gate_events: Optional[list] = None,
    ):
        """Build response-only payloads matching item/user token order."""
        self._ensure_special_token_ids()
        texts = self.tokenizer.batch_decode(input_ids, skip_special_tokens=False)
        response_start_positions = self._resolve_interleave_response_start_positions(
            input_ids,
            explicit_positions=response_start_positions,
        )
        target_user_id_list = self._target_user_id_list_from_user_ids(user_ids)
        embed_device = self.model.embed_tokens.weight.device
        if graph_placeholder_mask is None:
            graph_placeholder_mask = self._interleave_placeholder_mask(input_ids)
            graph_placeholder_mask &= self._interleave_response_scope_mask(input_ids, response_start_positions)
            graph_placeholder_mask &= ~self._step3_query_placeholder_mask(input_ids, response_start_positions)
        else:
            graph_placeholder_mask = graph_placeholder_mask.to(device=input_ids.device, dtype=torch.bool)
            if tuple(graph_placeholder_mask.shape) != tuple(input_ids.shape):
                raise ValueError("graph_placeholder_mask must match input_ids shape.")

        step1_items_by_batch: List[List[int]] = []
        step2_items_by_batch: List[List[int]] = []
        adjacent_ids_by_batch: List[Dict[str, List[int]]] = []
        selection_debug_by_batch: List[Dict[str, object]] = []
        for batch_idx, text in enumerate(texts):
            response_start = response_start_positions[batch_idx]
            response_text = self.tokenizer.decode(
                input_ids[batch_idx, response_start:],
                skip_special_tokens=False,
            )
            _arch_resp = getattr(self.config, "collab_proj_arch", "legacy")
            if _arch_resp in ("linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated"):
                _mult_resp = 8 if _arch_resp == "linear_ln_rms_8tok" else 4
                response_text = response_text.replace("<|item_emb|>" * _mult_resp, "<|item_emb|>")
                response_text = response_text.replace("<|user_emb|>" * _mult_resp, "<|user_emb|>")
            selected_item_ids, debug_record = self._select_top_semantic_item_ids(
                batch_idx,
                response_text,
                target_user_id_list,
                lightgcn_item_embs,
                lightgcn_user_embs,
            )
            debug_record["response_start_position"] = int(response_start)
            debug_record["id_source"] = (
                "explicit_response_id" if debug_record.get("reason") == "explicit_step1_item_ids" else "fallback"
            )
            step1_items_by_batch.append(selected_item_ids)
            step2_item_ids = self._select_step2_item_ids(response_text, selected_item_ids)
            step2_items_by_batch.append(step2_item_ids)
            recovered_owners: List[Dict[str, object]] = []
            adjacent_item_ids = [item_id for item_id, _ in self._extract_adjacent_interleave_items(
                response_text, step=1, kind="item", recovered_owners=recovered_owners
            )]
            raw_step2_item_ids = [
                item_id
                for item_id, _ in self._extract_adjacent_interleave_items(
                    response_text,
                    step=2,
                    kind="user",
                    canonicalize=False,
                    recovered_owners=recovered_owners,
                )
            ]
            adjacent_ids_by_batch.append(
                {
                    "item": adjacent_item_ids,
                    # Use title-aligned IDs for payload validation.  Keep raw IDs
                    # in selection debug so source-data corrections remain visible.
                    "user": self._extract_adjacent_interleave_item_ids(response_text, step=2, kind="user"),
                }
            )
            debug_record["step2_selected_item_ids"] = list(step2_item_ids)
            debug_record["recovered_payload_owners"] = recovered_owners
            debug_record["step2_raw_item_ids"] = list(raw_step2_item_ids)
            debug_record["step2_title_aligned_id_count"] = sum(
                int(raw_id != aligned_id)
                for raw_id, aligned_id in zip(raw_step2_item_ids, step2_item_ids)
            )
            selection_debug_by_batch.append(debug_record)

        debug_enabled = os.environ.get("GNN_EMB_INJECTION_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
        debug_records: List[Dict[str, object]] = []
        placeholder_counts_by_batch: List[Dict[str, int]] = []
        payloads: List[torch.Tensor] = []
        _drop_arch = getattr(self.config, "collab_proj_arch", "legacy") == "linear_ln_rms_1tok_repeat4_gated"
        _ev_drop_rows = (
            torch.rand(int(input_ids.shape[0]), device=embed_device) < 0.30
            if (self.training and _drop_arch)
            else None
        )
        for batch_idx in range(int(input_ids.shape[0])):
            occurrence_counts = {"item": 0, "user": 0}
            placeholder_counts = {"item": 0, "user": 0}
            response_start = response_start_positions[batch_idx]
            _arch_run = getattr(self.config, "collab_proj_arch", "legacy")
            multitok_k = 8 if _arch_run == "linear_ln_rms_8tok" else (4 if _arch_run in ("linear_ln_rms_4tok", "linear_ln_rms_1tok_repeat4_gated") else 1)
            seq_len = int(input_ids.shape[1])
            pos_idx = response_start
            while pos_idx < seq_len:
                if not bool(graph_placeholder_mask[batch_idx, pos_idx].item()):
                    pos_idx += 1
                    continue
                token_id = int(input_ids[batch_idx, pos_idx].detach().item())
                kind = None
                if self.item_emb_id is not None and token_id == int(self.item_emb_id):
                    kind = "item"
                elif self.user_emb_id is not None and token_id == int(self.user_emb_id):
                    kind = "user"
                if kind is None:
                    pos_idx += 1
                    continue
                run_tokens = 1
                if multitok_k > 1 and pos_idx + multitok_k <= seq_len:
                    if (
                        bool(graph_placeholder_mask[batch_idx, pos_idx : pos_idx + multitok_k].all().item())
                        and bool((input_ids[batch_idx, pos_idx : pos_idx + multitok_k] == token_id).all().item())
                    ):
                        run_tokens = multitok_k
                placeholder_counts[kind] += 1

                selected_item_ids = step1_items_by_batch[batch_idx] if kind == "item" else step2_items_by_batch[batch_idx]
                captured = [] if sasrec_gate_events is not None else None
                payload, debug_record = self._build_interleave_payload_for_occurrence(
                    kind,
                    batch_idx,
                    occurrence_counts[kind],
                    selected_item_ids,
                    target_user_id_list,
                    lightgcn_item_embs,
                    lightgcn_user_embs,
                    target_dtype,
                    embed_device,
                    expected_source_item_id=(
                        adjacent_ids_by_batch[batch_idx][kind][occurrence_counts[kind]]
                        if occurrence_counts[kind] < len(adjacent_ids_by_batch[batch_idx][kind])
                        else None
                    ),
                    **({"sasrec_histories": sasrec_histories, "sasrec_gate_events": captured}
                       if sasrec_histories is not None else {}),
                    num_tokens=run_tokens,
                )
                if payload.shape[0] != run_tokens:
                    payload = payload.repeat(run_tokens, 1) if payload.shape[0] == 1 else payload[:run_tokens]
                if captured:
                    sasrec_gate_events[batch_idx].append((pos_idx, captured[0]))
                if evidence_corruption_seed is not None:
                    payload = self._corrupt_evidence_payload(
                        payload, debug_record, lightgcn_item_embs, lightgcn_user_embs,
                        target_user_id_list, target_dtype, embed_device,
                        evidence_corruption_seed, evidence_state)
                payload = self._apply_interleave_payload_mode(payload, kind)
                if _ev_drop_rows is not None and bool(_ev_drop_rows[batch_idx].item()):
                    payload = payload * 0.0
                self._annotate_interleave_payload_mode(debug_record, payload, kind)
                if strict_response_alignment and debug_record.get("id_validation") == "mismatch":
                    raise RuntimeError(
                        "Interleave embedding ID validation failed: "
                        f"batch_idx={batch_idx}, kind={kind}, occurrence_idx={occurrence_counts[kind]}, "
                        f"expected_source_item_id={debug_record.get('expected_source_item_id')}, "
                        f"source_item_id={debug_record.get('source_item_id')}, "
                        f"embedding_id={debug_record.get('embedding_id')}."
                    )
                occurrence_counts[kind] += 1
                debug_record["placeholder_position"] = {
                    "batch_idx": int(batch_idx),
                    "sequence_index": int(pos_idx),
                    "token_id": int(token_id),
                    "run_tokens": int(run_tokens),
                }
                debug_record["payload_order"] = int(len(payloads))
                payloads.append(payload)
                if debug_enabled:
                    debug_records.append(debug_record)
                pos_idx += run_tokens
            placeholder_counts_by_batch.append(placeholder_counts)

            selected_counts = {
                "item": len(step1_items_by_batch[batch_idx]) if self.enable_item_token_injection else 0,
                "user": len(step2_items_by_batch[batch_idx]) if self.enable_user_token_injection else 0,
            }
            adjacent_counts = {kind: len(ids) for kind, ids in adjacent_ids_by_batch[batch_idx].items()}
            if strict_response_alignment and (
                placeholder_counts != selected_counts or placeholder_counts != adjacent_counts
            ):
                raise RuntimeError(
                    "Interleave response alignment mismatch: "
                    f"batch_idx={batch_idx}, response_start={response_start}, "
                    f"placeholders={placeholder_counts}, selected_ids={selected_counts}, adjacent_ids={adjacent_counts}. "
                    "Every response special token must have an adjacent payload owner with an explicit ID "
                    "or an unambiguous catalog title."
                )

        if payloads:
            projected_payloads = torch.cat([payload.to(device=embed_device, dtype=target_dtype) for payload in payloads], dim=0)
        else:
            projected_payloads = torch.zeros(0, self.config.hidden_size, device=embed_device, dtype=target_dtype)

        if debug_enabled:
            summary = {
                "item": {"total": 0, "success": 0, "fallback": 0},
                "user": {"total": 0, "success": 0, "fallback": 0},
            }
            reason_counts: Dict[str, int] = {}
            examples = []
            for record in debug_records:
                kind = str(record.get("kind"))
                if kind not in summary:
                    continue
                status = str(record.get("status"))
                summary[kind]["total"] += 1
                if status.startswith("success"):
                    summary[kind]["success"] += 1
                else:
                    summary[kind]["fallback"] += 1
                    reason = str(record.get("reason") or "unknown")
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
                    if len(examples) < 4:
                        examples.append(record)

            # Keep a process-local cumulative counter. A single generation can
            # call this function many times, so one event alone is not enough
            # to audit the complete eval run.
            cumulative = getattr(self, "_interleave_debug_cumulative", None)
            if cumulative is None:
                cumulative = {
                    "calls": 0,
                    "samples": 0,
                    "placeholder_item": 0,
                    "placeholder_user": 0,
                    "payload_item": 0,
                    "payload_user": 0,
                    "item_total": 0,
                    "item_success": 0,
                    "item_fallback": 0,
                    "user_total": 0,
                    "user_success": 0,
                    "user_fallback": 0,
                    "id_validation_total": 0,
                    "id_validation_ok": 0,
                    "id_validation_mismatch": 0,
                    "id_validation_fallback": 0,
                }
                self._interleave_debug_cumulative = cumulative

            id_validation_summary = self._summarize_interleave_id_validation(debug_records)

            cumulative["calls"] += 1
            cumulative["samples"] += int(input_ids.shape[0])
            cumulative["placeholder_item"] += sum(item["item"] for item in placeholder_counts_by_batch)
            cumulative["placeholder_user"] += sum(item["user"] for item in placeholder_counts_by_batch)
            cumulative["payload_item"] += summary["item"]["total"]
            cumulative["payload_user"] += summary["user"]["total"]
            for kind in ("item", "user"):
                for field in ("total", "success", "fallback"):
                    cumulative[f"{kind}_{field}"] += summary[kind][field]
            cumulative["id_validation_total"] += int(id_validation_summary["total"])
            cumulative["id_validation_ok"] += int(id_validation_summary["ok"])
            cumulative["id_validation_mismatch"] += int(id_validation_summary["mismatch"])
            cumulative["id_validation_fallback"] += int(id_validation_summary["fallback"])

            selected_counts_by_batch = [
                {
                    "item": len(step1_items_by_batch[batch_idx]),
                    "user": len(step2_items_by_batch[batch_idx]),
                }
                for batch_idx in range(len(step1_items_by_batch))
            ]
            count_mismatch_by_batch = [
                {
                    "item": placeholder_counts_by_batch[batch_idx]["item"]
                    != selected_counts_by_batch[batch_idx]["item"],
                    "user": placeholder_counts_by_batch[batch_idx]["user"]
                    != selected_counts_by_batch[batch_idx]["user"],
                }
                for batch_idx in range(len(placeholder_counts_by_batch))
            ]

            debug_rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
            debug_log_path = self._resolve_interleave_debug_log_path()
            if not getattr(self, "_interleave_debug_path_logged", False):
                logger.info("Interleave injection debug output: %s", debug_log_path)
                self._interleave_debug_path_logged = True
            debug_payload = {
                "event": "item_user_injection_debug",
                "phase": str(injection_phase),
                "payload_mode": self._get_gnn_injection_mode(),
                "zero_item_interleave_payload": bool(
                    getattr(self, "zero_item_interleave_payload", False)
                ),
                "zero_user_interleave_payload": bool(
                    getattr(self, "zero_user_interleave_payload", False)
                ),
                "payload_zeroed": self._get_gnn_injection_mode() == "zero" or bool(
                    getattr(self, "zero_item_interleave_payload", False)
                    and getattr(self, "zero_user_interleave_payload", False)
                ),
                "payload_zeroed_by_kind": {
                    kind: self._is_interleave_payload_zeroed(kind) for kind in ("item", "user")
                },
                "payload_abs_max_after_mode": (
                    0.0
                    if projected_payloads.numel() == 0
                    else float(projected_payloads.detach().abs().max().item())
                ),
                "payload_abs_max_after_mode_by_kind": {
                    kind: max(
                        (
                            float(record.get("payload_abs_max_after_mode", 0.0))
                            for record in debug_records
                            if record.get("kind") == kind
                        ),
                        default=0.0,
                    )
                    for kind in ("item", "user")
                },
                "rank": debug_rank,
                "pid": os.getpid(),
                "batch_size": int(input_ids.shape[0]),
                "sequence_length": int(input_ids.shape[1]),
                "response_start_positions": response_start_positions,
                "placeholder_counts_by_batch": placeholder_counts_by_batch,
                "selected_item_counts_by_batch": selected_counts_by_batch,
                "count_mismatch_by_batch": count_mismatch_by_batch,
                "selection_examples": selection_debug_by_batch[:4],
                "payload_count": int(projected_payloads.shape[0]),
                "summary": summary,
                "id_validation_summary": id_validation_summary,
                "injection_id_records": debug_records,
                "fallback_reasons": reason_counts,
                "examples": examples,
                "cumulative": dict(cumulative),
            }
            try:
                debug_log_dir = os.path.dirname(debug_log_path)
                if debug_log_dir:
                    os.makedirs(debug_log_dir, exist_ok=True)
                with open(debug_log_path, "a", encoding="utf-8") as debug_file:
                    debug_file.write(json.dumps(debug_payload, ensure_ascii=False) + "\n")
            except Exception as exc:
                logger.warning("Failed to write interleave injection debug to %s: %s", debug_log_path, exc)

        return projected_payloads

    def get_batch_item_embs(self, input_ids, user_ids, lightgcn_item_embs, lightgcn_user_embs, target_dtype):
        """Compatibility wrapper for the item/user interleave payload builder."""
        return self.get_batch_interleave_embs(
            input_ids,
            user_ids,
            lightgcn_item_embs,
            lightgcn_user_embs,
            target_dtype,
        )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        interleave_cache: Optional[dict] = None,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Run the customized Qwen forward pass with optional graph injection and recommendation losses.

        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

            logits_to_keep (`int` or `torch.Tensor`, *optional*):
                If an `int`, compute logits for the last `logits_to_keep` tokens. If `0`, calculate logits for all
                `input_ids` (special case). Only last token logits are needed for generation, and calculating them only for that
                token can save memory, which becomes pretty significant for long sequences or large vocabulary size.
                If a `torch.Tensor`, must be 1D corresponding to the indices to keep in the sequence length dimension.
                This is useful when using packed tensor format (single dimension for batch and sequence length).

        Returns:

        """
        if self._should_pair_util(labels, kwargs):
            return self._forward_util_pair(dict(
                input_ids=input_ids,attention_mask=attention_mask,position_ids=position_ids,
                past_key_values=past_key_values,inputs_embeds=inputs_embeds,labels=labels,
                use_cache=use_cache,output_attentions=output_attentions,output_hidden_states=output_hidden_states,
                return_dict=return_dict,cache_position=cache_position,logits_to_keep=logits_to_keep,
                interleave_cache=interleave_cache,**kwargs))
        kwargs.pop('_evidence_util_child',None)
        evidence_util_donors=kwargs.pop('evidence_util_donors',None)
        recommendation_negative_item_ids=kwargs.pop('recommendation_negative_item_ids',None)
        evidence_util_negative_margins=kwargs.pop('evidence_util_negative_margins',None)
        evidence_util_pair_mask=kwargs.pop('evidence_util_pair_mask',None)
        if self._should_pair_evidence(labels, kwargs):
            return self._forward_evidence_pair(dict(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels,
                use_cache=use_cache, output_attentions=output_attentions,
                output_hidden_states=output_hidden_states, return_dict=return_dict,
                cache_position=cache_position, logits_to_keep=logits_to_keep,
                interleave_cache=interleave_cache, **kwargs))
        kwargs.pop("_evidence_pair_child", None)
        kwargs.pop("evidence_optimizer_step", None)
        evidence_corruption_seed = kwargs.pop("evidence_corruption_seed", None)
        evidence_corruption_kind = kwargs.pop("evidence_corruption_kind", None)
        evidence_corruption_target_item_ids = kwargs.pop("evidence_corruption_target_item_id", None)
        if evidence_corruption_kind not in (None, "item", "user"):
            raise ValueError("evidence_corruption_kind must be item, user or None.")
        if torch.is_tensor(evidence_corruption_target_item_ids):
            evidence_corruption_target_item_ids = evidence_corruption_target_item_ids.detach().cpu().reshape(-1).tolist()
        elif evidence_corruption_target_item_ids is not None:
            evidence_corruption_target_item_ids = [int(value) for value in evidence_corruption_target_item_ids]
        if (evidence_corruption_target_item_ids is not None
                and len(evidence_corruption_target_item_ids) != int(input_ids.shape[0])):
            raise ValueError("evidence_corruption_target_item_id must match the batch size.")
        evidence_negative_query = kwargs.pop("evidence_negative_query", None)
        evidence_pair_mask = kwargs.pop("evidence_pair_mask", None)
        evidence_state = ({"replaced_by_row": [0] * int(input_ids.shape[0]),
                           "target_item_ids": (evidence_corruption_target_item_ids
                                               if evidence_corruption_target_item_ids is not None
                                               else kwargs['target_item_id'].detach().cpu().tolist()
                                               if torch.is_tensor(kwargs.get('target_item_id')) else None),
                           "unavailable_tokens": 0, "records": [],
                           "kind_filter": evidence_corruption_kind, "util_donors": evidence_util_donors}
                          if evidence_corruption_seed is not None else None)
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        user_ids = kwargs.pop("user_id", None)
        target_item_ids = kwargs.pop("target_item_id", None)
        segt_category_labels = kwargs.pop("segt_category_labels", None)
        recommendation_query_labels = kwargs.pop("recommendation_query_labels", None)
        recommendation_query_positions = kwargs.pop("recommendation_query_positions", None)
        sasrec_eval_positions = kwargs.pop("sasrec_eval_positions", None)
        sasrec_gate_events = ([[] for _ in range(input_ids.shape[0])] if input_ids is not None
                              and getattr(self.config, "sasrec_gate", False)
                              and (self.training or sasrec_eval_positions is not None) else None)
        interleave_response_start_positions = kwargs.pop("interleave_response_start_positions", None)
        strict_interleave_response_alignment = kwargs.pop(
            "strict_interleave_response_alignment", None
        )
        recommendation_query_mode = str(kwargs.pop("recommendation_query_mode", "label_teacher_forced"))
        recommendation_ce_only = bool(kwargs.pop("recommendation_ce_only", False))
        return_per_example_ce = bool(kwargs.pop("return_recommendation_per_example_ce", False))
        payload_override = kwargs.pop("interleave_payload_override", None)
        if payload_override not in (None, "shuffle"):
            raise ValueError("Payload-zero ablations are retired; disabled injection must remove wrappers and tokens.")
        if (bool(getattr(self, "zero_item_interleave_payload", False))
                or bool(getattr(self, "zero_user_interleave_payload", False))
                or getattr(self, "gnn_injection_mode", "direct") == "zero"):
            raise ValueError("Payload-zero switches are not permitted; remove disabled wrappers and tokens.")
        compute_recommendation_loss = bool(kwargs.pop("compute_recommendation_loss", True))
        precomputed_recommendation_query_hidden_states = kwargs.pop("precomputed_recommendation_query_hidden_states", None)
        precomputed_recommendation_query_hidden_mask = kwargs.pop("precomputed_recommendation_query_hidden_mask", None)
        negative_candidate_pairs = kwargs.pop("recommendation_negative_candidate_pairs", None)
        negative_history_pool = kwargs.pop("recommendation_negative_history_pool", None)
        negative_sampling_seed = int(kwargs.pop("recommendation_negative_sampling_seed", 0))
        # Dataset metadata is consumed by the trainer; never pass it into Transformers.
        kwargs.pop("recommendation_history_item_ids", None)
        bpr_negative_sample_indices = kwargs.pop("bpr_negative_sample_index", None)
        bpr_negative_chunk_indices = kwargs.pop("bpr_negative_chunk_index", None)
        bpr_negative_epoch = int(kwargs.pop("bpr_negative_epoch", 0))
        bpr_negative_seed = int(kwargs.pop("bpr_negative_seed", 0))
        kwargs.pop("bpr_internal_decode", None)
        return_item_ranking = bool(kwargs.pop("return_item_ranking", False))
        ranking_history_item_ids = kwargs.pop("ranking_history_item_ids", None)
        ranking_top_k = int(kwargs.pop("ranking_top_k", 20))
        ranking_prefix_lengths = kwargs.pop("ranking_prefix_lengths", None)
        if self.training:
            self.reset_latest_train_recommendation_debug()
            self._recommendation_item_table_cache = None
        self._ensure_special_token_ids()

        if precomputed_recommendation_query_hidden_states is not None:
            return self._forward_precomputed_recommendation_query_hidden_states(
                precomputed_query_hidden_states=precomputed_recommendation_query_hidden_states,
                precomputed_query_hidden_mask=precomputed_recommendation_query_hidden_mask,
                user_ids=user_ids,
                target_item_ids=target_item_ids,
                bpr_negative_sample_indices=bpr_negative_sample_indices,
                bpr_negative_chunk_indices=bpr_negative_chunk_indices,
                bpr_negative_epoch=bpr_negative_epoch,
                bpr_negative_seed=bpr_negative_seed,
                recommendation_query_mode=recommendation_query_mode,
            )
        
        # Cache the full textual context so generation-time wrapper insertion can inspect it
        # across the one-token forwards used by `generate()`.
        if interleave_cache is None and bool(getattr(self, "_interleave_generation_active", False)):
            interleave_cache = self._interleave_generation_cache
        interleave_cache = interleave_cache if interleave_cache is not None else {}
        if bool(getattr(self, "_interleave_generation_active", False)):
            self._interleave_generation_cache = interleave_cache
        interleave_debug_enabled = os.environ.get("GNN_EMB_INJECTION_DEBUG", "").strip().lower() in {
            "1", "true", "yes", "on"
        }
        if bool(getattr(self, "_generated_replay_context_active", False)) and not bool(
            getattr(self, "_generated_replay_detailed_debug_enabled", True)
        ):
            interleave_debug_enabled = False
        generation_debug_records: List[Dict[str, object]] = []
        
        if input_ids is not None:
            if input_ids.shape[1] > 1:
                # Prefill step: store the full prompt tokens.
                interleave_cache["cache_input_ids"] = input_ids.clone()
                if bool(getattr(self, "_interleave_generation_active", False)):
                    interleave_cache["prompt_length"] = int(input_ids.shape[1])
            elif input_ids.shape[1] == 1:
                # Decode step: append the newly generated token to the cached context.
                prev_cache = interleave_cache.get("cache_input_ids", None)
                if prev_cache is not None:
                    interleave_cache["cache_input_ids"] = torch.cat([prev_cache, input_ids], dim=1)
                else:
                    interleave_cache["cache_input_ids"] = input_ids.clone()
                    
        # Use the cached full sequence for trigger matching.
        cache_input_ids = interleave_cache.get("cache_input_ids", input_ids)

        num_added_tokens = None
        new_input_ids = None
        new_attention_mask = None
        generation_logit_indices = None
        lightgcn_user_embs = None
        lightgcn_item_embs = None

        if inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.model.embed_tokens(input_ids)
            embed_device = inputs_embeds.device
            response_start_positions = self._resolve_interleave_response_start_positions(
                input_ids,
                labels=labels,
                explicit_positions=interleave_response_start_positions,
            )
            enable_item_injection = bool(getattr(self, "enable_graph_injection", True)) and not getattr(
                self, "disable_item_injection", False
            )
            enable_collaborative = not getattr(self, "disable_collaborative", False)
            sasrec_context = {}
            if self.cf_backend == "sasrec" and enable_item_injection:
                if input_ids.shape[1] > 1:
                    interleave_cache["sasrec_histories"] = [
                        tuple(self._extract_history_item_ids_from_text(
                            self.tokenizer.decode(row[:start], skip_special_tokens=False)
                        ))
                        for row, start in zip(input_ids, response_start_positions)
                    ]
                histories = interleave_cache.get("sasrec_histories")
                if histories is not None:
                    sasrec_context["sasrec_histories"] = histories
            if labels is not None:
                # In predict-with-generate eval, `labels` can be longer than the prompt-only `input_ids`.
                # Only mask the overlapping prefix positions so recommendation placeholders in the prompt
                # are ignored without assuming equal sequence lengths.
                overlap_length = min(int(labels.shape[1]), int(input_ids.shape[1]))
                placeholder_label_mask = self._interleave_placeholder_mask(input_ids[:, :overlap_length])
                placeholder_label_mask |= self._summary_emb_placeholder_mask(input_ids[:, :overlap_length])
                labels[:, :overlap_length].masked_fill_(placeholder_label_mask, -100)
            if recommendation_query_labels is not None:
                query_overlap_length = min(int(recommendation_query_labels.shape[1]), int(input_ids.shape[1]))
                placeholder_query_label_mask = self._interleave_placeholder_mask(input_ids[:, :query_overlap_length])
                placeholder_query_label_mask |= self._summary_emb_placeholder_mask(input_ids[:, :query_overlap_length])
                recommendation_query_labels[:, :query_overlap_length].masked_fill_(placeholder_query_label_mask, -100)

            summary_placeholder_mask = self._summary_emb_placeholder_mask(input_ids)
            if summary_placeholder_mask.any():
                summary_payload = self._get_summary_emb_vector(inputs_embeds.device, inputs_embeds.dtype).expand(
                    int(summary_placeholder_mask.sum().item()), -1
                )
                inputs_embeds = self._replace_placeholder_embeddings(inputs_embeds, summary_placeholder_mask, summary_payload)

            step3_query_placeholder_mask = self._step3_query_placeholder_mask(
                input_ids,
                response_start_positions,
            )
            if getattr(self.config, "replay_query_token", False) and input_ids.shape[1] > 1:
                dedicated = input_ids.eq(self.config.replay_query_token_id)
                audit = os.environ.get("REPLAY_QUERY_PATH_AUDIT")
                if dedicated.any():
                    if labels is not None or interleave_response_start_positions is None:
                        raise ValueError("Dedicated Query tokens are only allowed in label-free ranking replay")
                    if not torch.equal(dedicated, dedicated & self._interleave_response_scope_mask(
                        input_ids, response_start_positions
                    )) or (dedicated.sum(dim=1) > 1).any():
                        raise ValueError("Expected one dedicated Query in the assistant response")
                    if recommendation_query_positions is not None:
                        positions = recommendation_query_positions.reshape(-1).to(input_ids.device)
                        if not torch.equal(dedicated, torch.arange(input_ids.shape[1], device=input_ids.device)
                                           .unsqueeze(0).eq(positions.unsqueeze(1))):
                            raise ValueError("Ranking positions do not select the dedicated Query tokens")
                    step3_query_placeholder_mask |= dedicated
                if audit and (labels is not None or dedicated.any()):
                    with open(f"{audit}/query_path_rank{os.environ.get('RANK', '0')}.jsonl", "a") as stream:
                        stream.write(json.dumps({"lm_labels": labels is not None,
                                                 "query_tokens": int(dedicated.sum())}) + "\n")
            if interleave_response_start_positions is not None:
                response_scope = self._interleave_response_scope_mask(input_ids, response_start_positions)
                response_scope &= ~step3_query_placeholder_mask
                for kind, token_id in (("item", self.item_emb_id), ("user", self.user_emb_id)):
                    active = enable_item_injection and bool(getattr(self, f"enable_{kind}_token_injection", True))
                    if not active and token_id is not None and bool((response_scope & input_ids.eq(int(token_id))).any()):
                        raise ValueError(f"Disabled {kind} injection still contains response payload tokens; remove its wrappers before forward.")
            if step3_query_placeholder_mask.any():
                query_payload = self._get_step3_query_payload(inputs_embeds.device, inputs_embeds.dtype).expand(
                    int(step3_query_placeholder_mask.sum().item()), -1
                )
                inputs_embeds = self._replace_placeholder_embeddings(
                    inputs_embeds,
                    step3_query_placeholder_mask,
                    query_payload,
                )

            segt_semantic_injection = (
                self.training
                and bool(getattr(self, "enable_segt_train", False))
                and target_item_ids is not None
                and self.semantic_emb_id is not None
                and input_ids.shape[1] > 1
            )
            if segt_semantic_injection:
                segt_semantic_mask = input_ids == int(self.semantic_emb_id)
                if segt_semantic_mask.any():
                    semantic_item_embs = getattr(self, "semantic_item_embs", None)
                    if not torch.is_tensor(semantic_item_embs) or semantic_item_embs.numel() == 0:
                        raise RuntimeError(
                            "SEGT training is enabled, but semantic_item_embs is unavailable. "
                            "Set `semantic_item_embs_path`/SEMANTIC_ITEM_EMBS_PATH."
                        )
                    target_item_ids_for_segt = target_item_ids.to(device=inputs_embeds.device, dtype=torch.long)
                    semantic_counts = segt_semantic_mask.sum(dim=1).detach().cpu().tolist()
                    payloads: List[torch.Tensor] = []
                    for row_idx, placeholder_count in enumerate(semantic_counts):
                        placeholder_count = int(placeholder_count)
                        if placeholder_count <= 0:
                            continue
                        item_id = int(target_item_ids_for_segt[row_idx].detach().item())
                        if item_id < 0 or item_id >= int(semantic_item_embs.shape[0]):
                            raise RuntimeError(f"Invalid SEGT target_item_id={item_id} for semantic embedding table.")
                        semantic_row = semantic_item_embs[item_id : item_id + 1].to(device=inputs_embeds.device)
                        projected = self._project_semantic_features_for_llm(semantic_row, inputs_embeds.dtype).squeeze(0)
                        payloads.extend([projected] * placeholder_count)
                    if payloads:
                        segt_payloads = torch.stack(payloads, dim=0).contiguous()
                        if int(segt_payloads.shape[0]) != int(segt_semantic_mask.sum().item()):
                            raise RuntimeError(
                                f"SEGT semantic payload count mismatch: placeholders={int(segt_semantic_mask.sum().item())}, "
                                f"payloads={int(segt_payloads.shape[0])}."
                            )
                        inputs_embeds = self._replace_placeholder_embeddings(inputs_embeds, segt_semantic_mask, segt_payloads)

            graph_ready = hasattr(self, "lightgcn_encoder") and self.norm_adj_matrix is not None
            lightgcn_user_embs = interleave_cache.get("lightgcn_user_embs", None)
            lightgcn_item_embs = interleave_cache.get("lightgcn_item_embs", None)
            need_graph_embeddings = (
                enable_item_injection
                or enable_collaborative
                or bool(getattr(self, "enable_recommendation_train", False))
            )
            if input_ids.shape[1] > 1 and graph_ready and need_graph_embeddings:
                graph_device = self._get_graph_device()
                if self.training:
                    lightgcn_user_embs, lightgcn_item_embs = self._get_lightgcn_embeddings(
                        graph_device,
                        allow_frozen_cache=True,
                    )
                elif lightgcn_user_embs is None or lightgcn_item_embs is None:
                    with torch.no_grad():
                        lightgcn_user_embs, lightgcn_item_embs = self._get_lightgcn_embeddings(
                            graph_device,
                            allow_frozen_cache=True,
                    )
                    interleave_cache["lightgcn_user_embs"] = lightgcn_user_embs
                    interleave_cache["lightgcn_item_embs"] = lightgcn_item_embs

            if self.prompt_candidate_pool_size and input_ids.shape[1] > 1:
                inputs_embeds = apply_prompt_candidates(
                    self, input_ids, inputs_embeds, response_start_positions, lightgcn_item_embs,
                    enable_item_injection and bool(getattr(self, "enable_item_token_injection", True)),
                )

            # Prefill/training path: replace item/user placeholders already present in the prompt.
            if input_ids.shape[1] > 1:
                # The generation prompt contains literal format examples. They are not real
                # payload positions. Training/full replay use the resolved response boundary;
                # generation prefill disables replacement until a framework-owned wrapper is
                # inserted after a generated item name.
                placeholder_mask = (
                    torch.zeros_like(input_ids, dtype=torch.bool)
                    if bool(getattr(self, "_interleave_generation_active", False))
                    else self._interleave_placeholder_mask(input_ids)
                )
                if not bool(getattr(self, "_interleave_generation_active", False)):
                    placeholder_mask &= self._interleave_response_scope_mask(
                        input_ids,
                        response_start_positions,
                    )
                    placeholder_mask &= ~step3_query_placeholder_mask
                if segt_semantic_injection and self.semantic_emb_id is not None:
                    placeholder_mask &= input_ids != int(self.semantic_emb_id)
                if enable_item_injection and placeholder_mask.any():
                    num_placeholders = int(placeholder_mask.sum().item())
                    if lightgcn_item_embs is not None and lightgcn_user_embs is not None:
                        interleave_embs = self.get_batch_interleave_embs(
                            input_ids,
                            user_ids,
                            lightgcn_item_embs,
                            lightgcn_user_embs,
                            inputs_embeds.dtype,
                            response_start_positions=response_start_positions,
                            strict_response_alignment=(
                                bool(strict_interleave_response_alignment)
                                if strict_interleave_response_alignment is not None
                                else bool(self.training or interleave_response_start_positions is not None)
                            ),
                            injection_phase=(
                                "generated_replay_train"
                                if self.training and str(recommendation_query_mode).startswith("generated_replay")
                                else "train"
                                if self.training
                                else "full_replay"
                                if interleave_response_start_positions is not None
                                else "eval_prefill"
                            ),
                            graph_placeholder_mask=placeholder_mask,
                            evidence_corruption_seed=evidence_corruption_seed,
                            evidence_state=evidence_state,
                            **sasrec_context,
                            sasrec_gate_events=sasrec_gate_events,
                        ).to(inputs_embeds.device)
                    else:
                        fallback_payloads = []
                        flat_input_ids = input_ids.reshape(-1)
                        for index in placeholder_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1):
                            token_id = int(flat_input_ids[index].item())
                            kind = "item" if self.item_emb_id is not None and token_id == int(self.item_emb_id) else "user"
                            fallback_payload = self._build_special_token_fallback_payload(
                                token_id,
                                inputs_embeds.device,
                                inputs_embeds.dtype,
                            )
                            fallback_payloads.append(
                                self._apply_interleave_payload_mode(fallback_payload, kind).squeeze(0)
                            )
                        interleave_embs = torch.stack(fallback_payloads, dim=0) if fallback_payloads else torch.zeros(
                            0, self.config.hidden_size, device=inputs_embeds.device, dtype=inputs_embeds.dtype
                        )
                    if int(interleave_embs.shape[0]) != num_placeholders:
                        raise RuntimeError(
                            f"Interleave payload count mismatch: placeholders={num_placeholders}, "
                            f"payloads={int(interleave_embs.shape[0])}."
                        )
                    interleave_embs = interleave_embs.contiguous()
                    inputs_embeds = self._replace_placeholder_embeddings(inputs_embeds, placeholder_mask, interleave_embs)
                    if self.training:
                        inputs_embeds = inputs_embeds + (interleave_embs.sum() * 0.0)
                elif self.training and enable_item_injection:
                    dummy_terms = []
                    if bool(getattr(self, "enable_item_token_injection", True)) and lightgcn_item_embs is not None:
                        dummy_terms.append(
                            self._project_collab_features_for_llm(lightgcn_item_embs[0:1], inputs_embeds.dtype).sum() * 0.0
                        )
                    if bool(getattr(self, "enable_user_token_injection", True)) and lightgcn_user_embs is not None:
                        dummy_terms.append(
                            self._project_collab_features_for_llm(lightgcn_user_embs[0:1], inputs_embeds.dtype).sum() * 0.0
                        )
                    if dummy_terms:
                        inputs_embeds = inputs_embeds + sum(dummy_terms)

            # Single-token decode path: replace only a framework-inserted special token in-place.
            elif input_ids.shape[1] == 1:
                expected_token_ids = getattr(self, "_interleave_expected_decode_token_ids", None)
                expected_decode_kinds = getattr(self, "_interleave_expected_decode_kinds", None)
                expected_decode_source_item_ids = getattr(
                    self, "_interleave_expected_decode_source_item_ids", None
                )
                placeholder_mask = torch.zeros_like(input_ids, dtype=torch.bool)
                if expected_token_ids is not None:
                    for batch_idx in range(int(input_ids.shape[0])):
                        if batch_idx >= len(expected_token_ids) or expected_token_ids[batch_idx] is None:
                            continue
                        current_token_id = int(input_ids[batch_idx, 0].detach().item())
                        # The controller may force a plain ``>`` first when
                        # the tokenizer emitted ``</item_name`` without the
                        # closing character. That completion token is not an
                        # embedding placeholder and must not consume a graph
                        # payload. Only the registered item/user tokens enter
                        # the replacement mask.
                        if (
                            current_token_id == int(expected_token_ids[batch_idx])
                            and current_token_id in {
                                int(self.item_emb_id) if self.item_emb_id is not None else -1,
                                int(self.user_emb_id) if self.user_emb_id is not None else -1,
                            }
                        ):
                            placeholder_mask[batch_idx, 0] = True
                decode_token_records: List[Dict[str, object]] = []
                if (
                    (enable_item_injection or bool(getattr(self, "enable_step3_query_token", False)))
                    and placeholder_mask.any()
                    and hasattr(self, "tokenizer")
                    and cache_input_ids is not None
                ):
                    lightgcn_user_embs = interleave_cache.get("lightgcn_user_embs", None)
                    lightgcn_item_embs = interleave_cache.get("lightgcn_item_embs", None)
                    if (lightgcn_user_embs is None or lightgcn_item_embs is None) and graph_ready:
                        graph_device = self._get_graph_device()
                        lightgcn_user_embs, lightgcn_item_embs = self._get_lightgcn_embeddings(
                            graph_device,
                            allow_frozen_cache=True,
                        )
                        interleave_cache["lightgcn_user_embs"] = lightgcn_user_embs
                        interleave_cache["lightgcn_item_embs"] = lightgcn_item_embs

                    target_user_id_list = self._target_user_id_list_from_user_ids(user_ids)
                    payloads: List[torch.Tensor] = []
                    for batch_idx in range(int(input_ids.shape[0])):
                        if not bool(placeholder_mask[batch_idx, 0].item()):
                            continue
                        token_id = int(input_ids[batch_idx, 0].detach().item())
                        expected_kind = (
                            expected_decode_kinds[batch_idx]
                            if expected_decode_kinds is not None and batch_idx < len(expected_decode_kinds)
                            else None
                        )
                        if expected_kind == "query":
                            query_payload = self._get_step3_query_payload(inputs_embeds.device, inputs_embeds.dtype)
                            payloads.append(query_payload)
                            if interleave_debug_enabled:
                                decode_token_records.append(
                                    {
                                        "batch_idx": batch_idx,
                                        "kind": "query",
                                        "step": 3,
                                        "phase": "decode",
                                        "status": "success_query",
                                        "generated_token_id": token_id,
                                        "generated_token": self.tokenizer.decode(
                                            [token_id], skip_special_tokens=False
                                        ),
                                        "trigger": "step3_heading",
                                        "id_source": "global_learnable_query",
                                        "payload_mode": "learnable_query",
                                        "payload_zeroed": False,
                                        "payload_abs_max_after_mode": float(
                                            query_payload.detach().abs().max().item()
                                        ),
                                        "placeholder_position": {
                                            "batch_idx": int(batch_idx),
                                            "sequence_index": 0,
                                            "token_id": int(token_id),
                                        },
                                        "payload_order": int(len(payloads) - 1),
                                    }
                                )
                            continue
                        if self.item_emb_id is not None and token_id == int(self.item_emb_id):
                            kind = "item"
                            count_key = "auto_item_counts"
                        elif self.user_emb_id is not None and token_id == int(self.user_emb_id):
                            kind = "user"
                            count_key = "auto_user_counts"
                        else:
                            continue
                        occurrence_counts = interleave_cache.setdefault(
                            count_key, [0 for _ in range(int(input_ids.shape[0]))]
                        )
                        while len(occurrence_counts) <= batch_idx:
                            occurrence_counts.append(0)
                        occurrence_idx = int(occurrence_counts[batch_idx])
                        occurrence_counts[batch_idx] = occurrence_idx + 1
                        trigger_source_item_id = (
                            expected_decode_source_item_ids[batch_idx]
                            if expected_decode_source_item_ids is not None
                            and batch_idx < len(expected_decode_source_item_ids)
                            else None
                        )
                        if trigger_source_item_id is not None:
                            # Bind the model-generated item-name ID directly to
                            # this framework-inserted placeholder. The current
                            # wrapper is not closed yet at this decode forward.
                            selected_item_ids = [int(trigger_source_item_id)]
                            expected_source_item_id = int(trigger_source_item_id)
                            id_source = "wrapper_trigger_item_id"
                        else:
                            selected_item_ids = []
                            expected_source_item_id = None
                            id_source = "wrapper_trigger_item_id_missing"
                        payload, payload_debug = self._build_interleave_payload_for_occurrence(
                            kind,
                            batch_idx,
                            0,
                            selected_item_ids,
                            target_user_id_list,
                            lightgcn_item_embs,
                            lightgcn_user_embs,
                            inputs_embeds.dtype,
                            inputs_embeds.device,
                            expected_source_item_id=expected_source_item_id,
                            **sasrec_context,
                        )
                        payload = self._apply_interleave_payload_mode(payload, kind)
                        self._annotate_interleave_payload_mode(payload_debug, payload, kind)
                        payloads.append(payload)
                        if interleave_debug_enabled:
                            payload_debug.update(
                                {
                                    "batch_idx": batch_idx,
                                    "kind": kind,
                                    "phase": "decode",
                                    "generated_token_id": token_id,
                                    "generated_token": self.tokenizer.decode(
                                        [token_id], skip_special_tokens=False
                                    ) if hasattr(self, "tokenizer") else None,
                                    "occurrence_idx": occurrence_idx,
                                    "trigger": "item_name_wrapper",
                                    "id_source": id_source,
                                    "parsed_response_item_ids": list(selected_item_ids),
                                    "trigger_source_item_id": trigger_source_item_id,
                                    "placeholder_position": {
                                        "batch_idx": int(batch_idx),
                                        "sequence_index": 0,
                                        "token_id": int(token_id),
                                    },
                                    "payload_order": int(len(payloads) - 1),
                                }
                            )
                            decode_token_records.append(payload_debug)
                    if payloads:
                        interleave_embs = torch.cat(
                            [payload.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype) for payload in payloads],
                            dim=0,
                        ).contiguous()
                        if int(interleave_embs.shape[0]) != int(placeholder_mask.sum().item()):
                            raise RuntimeError(
                                f"Decode interleave payload count mismatch: placeholders={int(placeholder_mask.sum().item())}, "
                                f"payloads={int(interleave_embs.shape[0])}."
                            )
                        inputs_embeds = self._replace_placeholder_embeddings(inputs_embeds, placeholder_mask, interleave_embs)

                if interleave_debug_enabled and decode_token_records:
                    generation_debug_records.extend(decode_token_records)
                if expected_token_ids is not None:
                    for batch_idx in range(min(len(expected_token_ids), int(input_ids.shape[0]))):
                        expected_token_ids[batch_idx] = None
                        if expected_decode_kinds is not None and batch_idx < len(expected_decode_kinds):
                            expected_decode_kinds[batch_idx] = None
                        if (
                            expected_decode_source_item_ids is not None
                            and batch_idx < len(expected_decode_source_item_ids)
                        ):
                            expected_decode_source_item_ids[batch_idx] = None


        payload_rms = None
        payload_debug = None
        payload_audit = None
        if payload_override is not None or return_per_example_ce:
            if input_ids is None or interleave_response_start_positions is None:
                raise ValueError("Replay payload controls require input IDs and explicit response boundaries.")
            payload_mask = self._interleave_placeholder_mask(input_ids)
            payload_mask &= self._interleave_response_scope_mask(input_ids, response_start_positions)
            payload_mask &= ~step3_query_placeholder_mask
            payload_values = inputs_embeds[payload_mask]
            if payload_override == "shuffle":
                _arch_sh = getattr(self.config, "collab_proj_arch", "legacy")
                shift = 8 if _arch_sh == "linear_ln_rms_8tok" else (4 if _arch_sh in ("linear_ln_rms_4tok", "linear_ln_rms_1tok_repeat4_gated") else 1)
                for token_id in (self.item_emb_id, self.user_emb_id):
                    kind_mask = payload_mask & input_ids.eq(int(token_id))
                    active_rows = [b for b in range(inputs_embeds.shape[0]) if bool(kind_mask[b].any().item())]
                    if len(active_rows) > 1:
                        row_vals = [inputs_embeds[b][kind_mask[b]].clone() for b in active_rows]
                        new_embeds = inputs_embeds.clone()
                        for idx_r, b in enumerate(active_rows):
                            src_vals = row_vals[(idx_r - 1) % len(active_rows)]
                            dst_n = int(kind_mask[b].sum().item())
                            if src_vals.shape[0] >= dst_n:
                                repl = src_vals[:dst_n]
                            else:
                                repeats = (dst_n + src_vals.shape[0] - 1) // src_vals.shape[0]
                                repl = src_vals.repeat(repeats, 1)[:dst_n]
                            new_embeds[b, kind_mask[b]] = repl
                        inputs_embeds = new_embeds
                    else:
                        values = inputs_embeds[kind_mask]
                        if values.shape[0] > shift:
                            inputs_embeds = self._replace_placeholder_embeddings(inputs_embeds, kind_mask, values.roll(shift, 0))
            applied_values = inputs_embeds[payload_mask]
            payload_rms = applied_values.detach().float().square().mean().sqrt() if applied_values.numel() else inputs_embeds.new_zeros(())
            payload_debug = {
                "event": "interleave_replay_payload_applied", "phase": recommendation_query_mode,
                "override": payload_override or "real", "count": int(payload_mask.sum().item()),
                "source_rms": float(payload_values.detach().float().square().mean().sqrt()) if payload_values.numel() else 0.0,
                "applied_rms": float(payload_rms),
            }
        if not self.training and interleave_response_start_positions is not None:
            audit_scope = self._interleave_response_scope_mask(input_ids, response_start_positions)
            audit_scope &= ~step3_query_placeholder_mask
            payload_audit = {"policy": "remove_wrappers", "rows": []}
            for batch_idx in range(input_ids.shape[0]):
                record = {"batch_idx": batch_idx, "policy": "remove_wrappers", "override": payload_override}
                for kind, token_id in (("item", self.item_emb_id), ("user", self.user_emb_id)):
                    mask = audit_scope[batch_idx] & input_ids[batch_idx].eq(int(token_id))
                    values = inputs_embeds[batch_idx][mask].detach().float()
                    record[kind] = {"count": int(mask.sum().item()),
                                    "applied_abs_max": float(values.abs().max()) if values.numel() else None}
                payload_audit["rows"].append(record)

        decoded = None
        if (getattr(self, "_generated_replay_decode_backend", "eager") == "cuda_graph"
                and not self.training and not torch.is_grad_enabled()
                and use_cache and past_key_values is not None
                and inputs_embeds is not None and inputs_embeds.shape[1] == 1
                and inputs_embeds.is_cuda and labels is None and target_item_ids is None
                and not output_hidden_states and not output_attentions
                and (attention_mask is None or attention_mask.ndim == 2)
                and self.config._attn_implementation in {"sdpa", "eager"}):
            pool = getattr(self, "_decode_graph_pool", None)
            if pool is not None:
                decoded = pool.decode(self, inputs_embeds, past_key_values, position_ids, attention_mask)

        if decoded is None:
            outputs = self.model(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                **kwargs,
            )

        if payload_debug is not None and interleave_debug_enabled:
            debug_path = self._resolve_interleave_debug_log_path()
            os.makedirs(os.path.dirname(os.path.abspath(debug_path)), exist_ok=True)
            with open(debug_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload_debug) + "\n")

        if interleave_debug_enabled and generation_debug_records:
            debug_rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
            debug_log_path = self._resolve_interleave_debug_log_path()
            generation_debug_payload = {
                "event": "interleave_generation_debug",
                "phase": "generation_decode",
                "payload_mode": self._get_gnn_injection_mode(),
                "zero_item_interleave_payload": bool(
                    getattr(self, "zero_item_interleave_payload", False)
                ),
                "zero_user_interleave_payload": bool(
                    getattr(self, "zero_user_interleave_payload", False)
                ),
                "payload_zeroed": self._get_gnn_injection_mode() == "zero" or bool(
                    getattr(self, "zero_item_interleave_payload", False)
                    and getattr(self, "zero_user_interleave_payload", False)
                ),
                "payload_zeroed_by_kind": {
                    kind: self._is_interleave_payload_zeroed(kind) for kind in ("item", "user", "query")
                },
                "payload_abs_max_after_mode_by_kind": {
                    kind: max(
                        (
                            float(record.get("payload_abs_max_after_mode", 0.0))
                            for record in generation_debug_records
                            if record.get("kind") == kind
                        ),
                        default=0.0,
                    )
                    for kind in ("item", "user", "query")
                },
                "rank": debug_rank,
                "pid": os.getpid(),
                "records": generation_debug_records,
                "id_validation_summary": self._summarize_interleave_id_validation(generation_debug_records),
                "injection_id_records": generation_debug_records,
                "generated_item_token_count": sum(
                    record.get("kind") == "item" for record in generation_debug_records
                ),
                "generated_user_token_count": sum(
                    record.get("kind") == "user" for record in generation_debug_records
                ),
                "generated_query_token_count": sum(
                    record.get("kind") == "query" for record in generation_debug_records
                ),
                "generated_success_count": sum(
                    str(record.get("status", "")).startswith("success")
                    for record in generation_debug_records
                ),
                "generated_fallback_count": sum(
                    not str(record.get("status", "")).startswith("success")
                    for record in generation_debug_records
                ),
            }
            try:
                debug_log_dir = os.path.dirname(debug_log_path)
                if debug_log_dir:
                    os.makedirs(debug_log_dir, exist_ok=True)
                with open(debug_log_path, "a", encoding="utf-8") as debug_file:
                    debug_file.write(json.dumps(generation_debug_payload, ensure_ascii=False) + "\n")
            except Exception as exc:
                logger.warning("Failed to write interleave generation debug to %s: %s", debug_log_path, exc)

        if decoded is not None:
            return decoded if return_dict else decoded.to_tuple()

        hidden_states = outputs[0]
        if generation_logit_indices is not None:
            slice_indices = slice(None)
        else:
            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        compact_lm = (
            self.training and self.prompt_candidate_pool_size and labels is not None
            and not compute_recommendation_loss and not getattr(self, "enable_segt_train", False)
            and isinstance(logits_to_keep, int) and logits_to_keep == 0
            and generation_logit_indices is None and kwargs.get("shift_labels") is None
            and kwargs.get("ignore_index", -100) == -100
        )
        if compact_lm:
            # Training already returns just the detached final-token logits.
            with torch.no_grad():
                logits = self.lm_head(hidden_states[:, -1:, :])
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        lm_loss = None
        lm_loss_weighted = None
        recommendation_valid_sample_count = None
        recommendation_query_kept_count = None
        recommendation_dummy_zero_flag = None
        recommendation_bpr_query_count = None
        recommendation_diagnostics = {}
        recommendation_full_item_ce_query_count = None
        recommendation_infonce_query_count = None
        recommendation_bpr_loss = None
        recommendation_bpr_loss_weighted = None
        recommendation_full_item_ce_loss = None
        recommendation_full_item_ce_loss_weighted = None
        recommendation_infonce_loss = None
        recommendation_infonce_loss_weighted = None
        segt_valid_sample_count = None
        segt_infonce_loss = None
        segt_cos_loss = None
        segt_recognition_loss = None
        segt_recognition_loss_weighted = None
        segt_category_loss = None
        segt_category_loss_weighted = None
        segt_total_loss = None
        segt_category_valid_answer_count = None
        ranking_topk_item_ids = None
        ranking_topk_scores = None
        generated_replay_cache_hit_count = None
        generated_replay_cache_miss_count = None
        generated_replay_failure_count = None
        generated_replay_hidden_cache_hit_count = None
        generated_replay_hidden_cache_miss_count = None
        generated_replay_hidden_cache_disabled_count = None
        generated_replay_hidden_cache_failure_count = None
        if labels is not None:
            target_sequence_length = hidden_states.shape[1]
            if labels.shape[1] != target_sequence_length:
                # Interleave injection can append payload embeddings to the model input without
                # creating matching language-model targets. Align the label length here and mark
                # any injected tail positions as ignored so eval/train loss stays well-defined.
                if labels.shape[1] < target_sequence_length:
                    labels = nn.functional.pad(labels, (0, target_sequence_length - labels.shape[1]), value=-100)
                else:
                    labels = labels[:, :target_sequence_length]
            if recommendation_query_labels is None:
                recommendation_query_labels = labels
            elif recommendation_query_labels.shape[1] != target_sequence_length:
                if recommendation_query_labels.shape[1] < target_sequence_length:
                    recommendation_query_labels = nn.functional.pad(
                        recommendation_query_labels,
                        (0, target_sequence_length - recommendation_query_labels.shape[1]),
                        value=-100,
                    )
                else:
                    recommendation_query_labels = recommendation_query_labels[:, :target_sequence_length]

            if bool(getattr(self, "enable_lm_loss", True)) and bool(labels.ne(-100).any().item()):
                if compact_lm:
                    lm_loss = _supervised_causal_lm_loss(
                        self.lm_head, hidden_states, labels, kwargs.get("num_items_in_batch")
                    )
                else:
                    lm_loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
            else:
                lm_loss = hidden_states.sum() * 0.0
            lm_loss_weighted = lm_loss * float(getattr(self, "lm_loss_weight", 1.0))
            loss = lm_loss_weighted
            should_run_segt_train = (
                self.training
                and bool(getattr(self, "enable_segt_train", False))
                and input_ids is not None
                and target_item_ids is not None
                and torch.is_tensor(hidden_states)
            )
            if should_run_segt_train:
                (
                    segt_infonce_loss,
                    segt_cos_loss,
                    segt_recognition_loss,
                    segt_diagnostics,
                ) = self._compute_segt_loss(
                    hidden_states=hidden_states,
                    input_ids=input_ids.to(hidden_states.device),
                    target_item_ids=target_item_ids.to(hidden_states.device),
                )
                segt_valid_sample_count = float(segt_diagnostics.get("valid_sample_count", 0.0))
                segt_recognition_loss_weighted = segt_recognition_loss * float(
                    getattr(self, "segt_recognition_loss_weight", 1.0)
                )
                segt_total_loss = segt_recognition_loss_weighted
                if segt_category_labels is not None:
                    segt_category_loss, segt_category_diagnostics = self._compute_segt_category_loss(
                        logits=logits,
                        labels=labels,
                        segt_category_labels=segt_category_labels,
                    )
                    segt_category_valid_answer_count = float(
                        segt_category_diagnostics.get("valid_answer_count", 0.0)
                    )
                    segt_category_loss_weighted = segt_category_loss * float(
                        getattr(self, "segt_category_loss_weight", 1.0)
                    )
                    segt_total_loss = segt_total_loss + segt_category_loss_weighted
                loss = loss + segt_total_loss

            should_run_recommendation_train = (
                self.training
                and compute_recommendation_loss
                and bool(getattr(self, "enable_recommendation_train", False))
                and (
                    bool(getattr(self, "enable_bpr_loss", False))
                    or bool(getattr(self, "enable_full_item_ce_loss", False))
                    or bool(getattr(self, "enable_infonce_loss", False))
                )
                and labels is not None
                and user_ids is not None
                and target_item_ids is not None
                and torch.is_tensor(hidden_states)
            )
            if should_run_recommendation_train:
                aux_valid_mask = target_item_ids.to(self.device).ge(0)
                (
                    recommendation_bpr_loss,
                    recommendation_full_item_ce_loss,
                    recommendation_infonce_loss,
                    recommendation_diagnostics,
                ) = self._compute_auxiliary_loss(
                    hidden_states=hidden_states,
                    labels=recommendation_query_labels.to(hidden_states.device),
                    input_ids=input_ids.to(hidden_states.device) if input_ids is not None else None,
                    user_ids=user_ids.to(self.device),
                    target_item_ids=target_item_ids.to(self.device),
                    lightgcn_user_embs=lightgcn_user_embs,
                    lightgcn_item_embs=lightgcn_item_embs,
                    prefix_valid_mask=aux_valid_mask,
                    negative_sample_indices=bpr_negative_sample_indices,
                    negative_chunk_indices=bpr_negative_chunk_indices,
                    negative_epoch=bpr_negative_epoch,
                    negative_seed=bpr_negative_seed,
                    sasrec_gate_events=sasrec_gate_events,
                )
                recommendation_valid_sample_count = float(recommendation_diagnostics.get("valid_sample_count", 0))
                recommendation_query_kept_count = float(recommendation_diagnostics.get("query_kept_count", 0))
                recommendation_dummy_zero_flag = float(recommendation_diagnostics.get("dummy_zero_flag", 0))
                recommendation_bpr_query_count = float(recommendation_diagnostics.get("bpr_query_count", 0))
                recommendation_full_item_ce_query_count = float(
                    recommendation_diagnostics.get("full_item_ce_query_count", 0)
                )
                recommendation_infonce_query_count = float(
                    recommendation_diagnostics.get("infonce_query_count", 0)
                )
                recommendation_bpr_loss_weighted = recommendation_bpr_loss * float(self.bpr_loss_weight)
                recommendation_full_item_ce_loss_weighted = (
                    recommendation_full_item_ce_loss * float(self.full_item_ce_loss_weight)
                )
                recommendation_infonce_loss_weighted = (
                    recommendation_infonce_loss * float(self.infonce_loss_weight)
                )
                loss = (
                    loss
                    + recommendation_bpr_loss_weighted
                    + recommendation_full_item_ce_loss_weighted
                    + recommendation_infonce_loss_weighted
                )

        if labels is None and recommendation_query_positions is not None:
            lm_loss = hidden_states.sum() * 0.0
            lm_loss_weighted = lm_loss * float(getattr(self, "lm_loss_weight", 1.0))
            loss = lm_loss_weighted
            should_run_recommendation_train = (
                self.training
                and compute_recommendation_loss
                and bool(getattr(self, "enable_recommendation_train", False))
                and (
                    bool(getattr(self, "enable_bpr_loss", False))
                    or bool(getattr(self, "enable_full_item_ce_loss", False))
                    or bool(getattr(self, "enable_infonce_loss", False))
                )
                and user_ids is not None
                and target_item_ids is not None
                and torch.is_tensor(hidden_states)
            )
            if should_run_recommendation_train:
                aux_valid_mask = target_item_ids.to(self.device).ge(0)
                (
                    recommendation_bpr_loss,
                    recommendation_full_item_ce_loss,
                    recommendation_infonce_loss,
                    recommendation_diagnostics,
                ) = self._compute_auxiliary_loss(
                    hidden_states=hidden_states,
                    labels=None,
                    input_ids=input_ids.to(hidden_states.device) if input_ids is not None else None,
                    user_ids=user_ids.to(self.device),
                    target_item_ids=target_item_ids.to(self.device),
                    lightgcn_user_embs=lightgcn_user_embs,
                    lightgcn_item_embs=lightgcn_item_embs,
                    prefix_valid_mask=aux_valid_mask,
                    negative_sample_indices=bpr_negative_sample_indices,
                    negative_chunk_indices=bpr_negative_chunk_indices,
                    negative_epoch=bpr_negative_epoch,
                    negative_seed=bpr_negative_seed,
                    negative_candidate_pairs=negative_candidate_pairs,
                    negative_history_pool=negative_history_pool,
                    negative_sampling_seed=negative_sampling_seed,
                    query_positions=recommendation_query_positions.to(hidden_states.device),
                    sasrec_gate_events=sasrec_gate_events,
                    recommendation_mode=recommendation_query_mode,
                    ce_only=recommendation_ce_only,
                    return_per_example_ce=return_per_example_ce,
                    evidence_negative_query=evidence_negative_query,
                    evidence_pair_mask=evidence_pair_mask,
            recommendation_negative_item_ids=recommendation_negative_item_ids,
            evidence_util_negative_margins=evidence_util_negative_margins,
            evidence_util_pair_mask=evidence_util_pair_mask,
                )
                recommendation_valid_sample_count = float(recommendation_diagnostics.get("valid_sample_count", 0))
                recommendation_query_kept_count = float(recommendation_diagnostics.get("query_kept_count", 0))
                recommendation_dummy_zero_flag = float(recommendation_diagnostics.get("dummy_zero_flag", 0))
                recommendation_bpr_query_count = float(recommendation_diagnostics.get("bpr_query_count", 0))
                recommendation_full_item_ce_query_count = float(
                    recommendation_diagnostics.get("full_item_ce_query_count", 0)
                )
                recommendation_infonce_query_count = float(recommendation_diagnostics.get("infonce_query_count", 0))
                recommendation_bpr_loss_weighted = recommendation_bpr_loss * float(self.bpr_loss_weight)
                recommendation_full_item_ce_loss_weighted = (
                    recommendation_full_item_ce_loss * float(self.full_item_ce_loss_weight)
                )
                recommendation_infonce_loss_weighted = recommendation_infonce_loss * float(self.infonce_loss_weight)
                loss = (
                    loss
                    + recommendation_bpr_loss_weighted
                    + recommendation_full_item_ce_loss_weighted
                    + recommendation_infonce_loss_weighted
                )

        if 'num_added_tokens' in locals() and num_added_tokens is not None:
            if "cache_input_ids" in interleave_cache:
                interleave_cache["cache_input_ids"] = torch.cat([
                    interleave_cache["cache_input_ids"], 
                    new_input_ids[:, -num_added_tokens:]
                ], dim=1)
        else:
            num_added_tokens = None
            new_input_ids = None
            new_attention_mask = None

        sasrec_rank_queries = None
        if sasrec_eval_positions is not None:
            if sasrec_gate_events is None or self.training:
                raise ValueError("SASRec gate evaluation requires a read-only full replay")
            rows = list(range(hidden_states.shape[0]))
            positions = sasrec_eval_positions.to(hidden_states.device)
            selected = hidden_states[rows, positions]
            base_query = F.normalize(self._project_query_features_for_ranking(selected, torch.float32), dim=-1)
            sasrec_rank_queries = self._fuse_sasrec_query(
                selected, base_query, sasrec_gate_events, rows, positions.tolist(),
            )
        returned_logits = logits
        returned_last_hidden_state = hidden_states
        if self.training and (labels is not None or recommendation_query_positions is not None):
            # Trainer only consumes the loss and auxiliary scalars during training. Returning the
            # full [batch, sequence, vocab] tensor makes Accelerate cast it to fp32 after forward,
            # which creates a second multi-gigabyte logits allocation.
            returned_logits = logits[:, -1:, :].detach().contiguous()
            returned_last_hidden_state = hidden_states[:, -1:, :].detach().contiguous()

        if not return_dict:
            output = (returned_logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        util_loss=recommendation_diagnostics.get('util_loss')
        util_weighted=(util_loss*float(getattr(self,'evidence_util_loss_weight',0.005))) if util_loss is not None else None
        if util_weighted is not None:
            loss=loss+util_weighted
        result = InterleaveCausalLMOutputWithPast(
            recommendation_util_loss=util_loss,
            recommendation_util_loss_weighted=util_weighted,
            recommendation_util_query_count=recommendation_diagnostics.get('util_query_count',0),
            interleave_payload_diagnostics=payload_audit,
            sasrec_rank_queries=sasrec_rank_queries,
            evidence_diagnostics=(evidence_state if evidence_state is not None
                                  else recommendation_diagnostics.get("evidence")),
            loss=loss,
            recommendation_negative_stats=recommendation_diagnostics.get("negative_stats"),
            recommendation_ce_per_example=(recommendation_diagnostics.get("ce_per_example") if return_per_example_ce else None),
            recommendation_ce_valid_mask=(recommendation_diagnostics.get("ce_valid_mask") if return_per_example_ce else None),
            interleave_payload_rms=payload_rms,
            lm_loss=lm_loss,
            lm_loss_weighted=lm_loss_weighted,
            recommendation_valid_sample_count=recommendation_valid_sample_count,
            recommendation_query_kept_count=recommendation_query_kept_count,
            recommendation_dummy_zero_flag=recommendation_dummy_zero_flag,
            recommendation_bpr_query_count=recommendation_bpr_query_count,
            recommendation_full_item_ce_query_count=recommendation_full_item_ce_query_count,
            recommendation_infonce_query_count=recommendation_infonce_query_count,
            recommendation_bpr_loss=recommendation_bpr_loss,
            recommendation_bpr_loss_weighted=recommendation_bpr_loss_weighted,
            recommendation_full_item_ce_loss=recommendation_full_item_ce_loss,
            recommendation_full_item_ce_loss_weighted=recommendation_full_item_ce_loss_weighted,
            recommendation_infonce_loss=recommendation_infonce_loss,
            recommendation_infonce_loss_weighted=recommendation_infonce_loss_weighted,
            segt_valid_sample_count=segt_valid_sample_count,
            segt_infonce_loss=segt_infonce_loss,
            segt_cos_loss=segt_cos_loss,
            segt_recognition_loss=segt_recognition_loss,
            segt_recognition_loss_weighted=segt_recognition_loss_weighted,
            segt_category_loss=segt_category_loss,
            segt_category_loss_weighted=segt_category_loss_weighted,
            segt_total_loss=segt_total_loss,
            segt_category_valid_answer_count=segt_category_valid_answer_count,
            generated_replay_cache_hit_count=generated_replay_cache_hit_count,
            generated_replay_cache_miss_count=generated_replay_cache_miss_count,
            generated_replay_failure_count=generated_replay_failure_count,
            generated_replay_hidden_cache_hit_count=generated_replay_hidden_cache_hit_count,
            generated_replay_hidden_cache_miss_count=generated_replay_hidden_cache_miss_count,
            generated_replay_hidden_cache_disabled_count=generated_replay_hidden_cache_disabled_count,
            generated_replay_hidden_cache_failure_count=generated_replay_hidden_cache_failure_count,
            logits=returned_logits,
            past_key_values=outputs.past_key_values,
            last_hidden_state=returned_last_hidden_state,
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            num_added_tokens=num_added_tokens,
            new_input_ids=new_input_ids,
            new_attention_mask=new_attention_mask,
            interleave_cache=interleave_cache,
            generation_logit_indices=generation_logit_indices,
            ranking_topk_item_ids=ranking_topk_item_ids,
            ranking_topk_scores=ranking_topk_scores,
        )
     
        
        return result


    def _get_auto_interleave_segment_ids(self, kind: str) -> List[int]:
        """Tokenize the complete framework-owned wrapper for an item or user payload."""
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Interleave wrapper tokenization requires the active tokenizer.")
        wrapper_text = {
            "item": "<item_emb><|item_emb|></item_emb>",
            "user": "<neighbor_emb><|user_emb|></neighbor_emb>",
            "query": "<item_emb><|item_emb|></item_emb>",
        }.get(str(kind))
        if wrapper_text is None:
            raise ValueError(f"Unsupported interleave wrapper kind: {kind!r}")
        token_ids = [int(token_id) for token_id in tokenizer.encode(wrapper_text, add_special_tokens=False)]
        special_token_id = self.item_emb_id if kind in {"item", "query"} else self.user_emb_id
        if special_token_id is None or int(special_token_id) not in token_ids:
            raise RuntimeError(
                f"Tokenized {kind} interleave wrapper does not contain its registered special token: "
                f"{wrapper_text!r} -> {token_ids}."
            )
        return token_ids

    def _begin_interleave_generation_state(self) -> None:
        self._interleave_generation_active = True
        self._interleave_generation_cache = {}
        self._interleave_expected_decode_token_ids = []
        self._interleave_expected_decode_kinds = []
        self._interleave_expected_decode_source_item_ids = []
        self._interleave_auto_insert_debug = []
        self._interleave_generation_controller_debug = None
        self._interleave_debug_disabled_logged = False

    @staticmethod
    def _resolve_interleave_debug_log_path() -> str:
        """Use one debug file per DDP rank while preserving single-process paths."""
        debug_rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
        configured_path = os.environ.get("GNN_EMB_INJECTION_DEBUG_FILE", "").strip()
        if not configured_path:
            return f"/tmp/gnn_emb_injection_debug_rank{debug_rank}_pid{os.getpid()}.jsonl"

        try:
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
        except ValueError:
            world_size = 1
        if world_size <= 1:
            return configured_path

        root, extension = os.path.splitext(configured_path)
        return f"{root}.rank{debug_rank}{extension or '.jsonl'}"

    def _write_interleave_debug_event(self, payload: Dict[str, object]) -> None:
        """Append one generation debug event when injection debugging is enabled."""
        if bool(getattr(self, "_generated_replay_context_active", False)) and not bool(
            getattr(self, "_generated_replay_detailed_debug_enabled", True)
        ):
            return
        if os.environ.get("GNN_EMB_INJECTION_DEBUG", "").strip().lower() not in {
            "1", "true", "yes", "on"
        }:
            return

        debug_rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
        debug_log_path = self._resolve_interleave_debug_log_path()
        event = dict(payload)
        event.setdefault("rank", debug_rank)
        event.setdefault("pid", os.getpid())
        try:
            debug_log_dir = os.path.dirname(debug_log_path)
            if debug_log_dir:
                os.makedirs(debug_log_dir, exist_ok=True)
            with open(debug_log_path, "a", encoding="utf-8") as debug_file:
                debug_file.write(json.dumps(event, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.warning("Failed to write interleave generation debug to %s: %s", debug_log_path, exc)

    def clear_interleave_generation_state(self) -> None:
        """Clear generation-only wrapper state before the model is reused for another forward."""
        if not bool(getattr(self, "_interleave_generation_active", False)):
            return
        debug_events = list(getattr(self, "_interleave_auto_insert_debug", []))
        controller = getattr(self, "_interleave_generation_controller", None)
        inserted_counts = list(getattr(controller, "inserted_counts", []) or [])
        self._write_interleave_debug_event(
            {
                "event": "interleave_auto_wrapper_debug",
                "controller_installed": bool(getattr(self, "_interleave_generation_controller_debug", None)),
                "controller": getattr(self, "_interleave_generation_controller_debug", None),
                "events": debug_events,
                "generation_row_count": len(inserted_counts),
                "rows_with_item_wrapper": sum(int(counts.get("item", 0)) > 0 for counts in inserted_counts),
                "rows_with_user_wrapper": sum(int(counts.get("user", 0)) > 0 for counts in inserted_counts),
                "rows_with_query_wrapper": sum(int(counts.get("query", 0)) > 0 for counts in inserted_counts),
                "inserted_counts_by_row": inserted_counts,
                "item_wrapper_inserted": sum(event.get("kind") == "item" for event in debug_events),
                "user_wrapper_inserted": sum(event.get("kind") == "user" for event in debug_events),
                "query_wrapper_inserted": sum(event.get("kind") == "query" for event in debug_events),
                "trigger_count": len(debug_events),
                "no_trigger_reason": (
                    None if debug_events else "no_step3_heading_or_item_name_close_detected"
                ),
            }
        )
        self._interleave_generation_active = False
        self._interleave_generation_cache = None
        self._interleave_expected_decode_token_ids = None
        self._interleave_expected_decode_kinds = None
        self._interleave_expected_decode_source_item_ids = None
        self._interleave_generation_controller = None
        self._interleave_auto_insert_debug = []
        self._interleave_generation_controller_debug = None

    def _set_expected_interleave_token(
        self,
        batch_idx: int,
        token_id: int,
        kind: Optional[str] = None,
        source_item_id: Optional[int] = None,
    ) -> None:
        expected = self._interleave_expected_decode_token_ids
        if expected is None:
            return
        while len(expected) <= int(batch_idx):
            expected.append(None)
        expected[int(batch_idx)] = int(token_id)
        expected_kinds = self._interleave_expected_decode_kinds
        if expected_kinds is not None:
            while len(expected_kinds) <= int(batch_idx):
                expected_kinds.append(None)
            expected_kinds[int(batch_idx)] = kind
        expected_source_item_ids = self._interleave_expected_decode_source_item_ids
        if expected_source_item_ids is not None:
            while len(expected_source_item_ids) <= int(batch_idx):
                expected_source_item_ids.append(None)
            expected_source_item_ids[int(batch_idx)] = (
                int(source_item_id) if source_item_id is not None else None
            )

    def generate(self, *args, **kwargs):
        """Run generation and always release wrapper-insertion state afterwards."""
        if getattr(self, "_generated_replay_decode_backend", "eager") == "cuda_graph":
            if not hasattr(self, "_decode_graph_pool"):
                self._decode_graph_pool = DecodeGraphPool()
            self._decode_graph_pool.begin_generation(self)
            self._decode_graph_max_new_tokens = int(kwargs.get("max_new_tokens", 1536))
        try:
            return super().generate(*args, **kwargs)
        finally:
            if bool(getattr(self, "_interleave_generation_active", False)):
                self.clear_interleave_generation_state()

    def _get_logits_processor(self, *args, **kwargs):
        processors = super()._get_logits_processor(*args, **kwargs)
        if not bool(getattr(self, "auto_interleave_wrapper_insertion", False)):
            if (
                os.environ.get("GNN_EMB_INJECTION_DEBUG", "").strip().lower()
                in {"1", "true", "yes", "on"}
                and not bool(getattr(self, "_interleave_debug_disabled_logged", False))
            ):
                self._write_interleave_debug_event(
                    {
                        "event": "interleave_auto_wrapper_debug",
                        "controller_installed": False,
                        "auto_interleave_wrapper_insertion": False,
                        "no_trigger_reason": "DISABLE_AUTO_INTERLEAVE_WRAPPER_INSERTION=1",
                    }
                )
                self._interleave_debug_disabled_logged = True
            return processors

        generation_config = kwargs.get("generation_config")
        if generation_config is None and args:
            generation_config = args[0]
        if generation_config is not None and int(getattr(generation_config, "num_beams", 1) or 1) != 1:
            raise ValueError("Wrapper-triggered interleave insertion currently requires num_beams=1.")

        prompt_length = kwargs.get("input_ids_seq_length")
        if prompt_length is None and len(args) > 1:
            prompt_length = args[1]
        if prompt_length is None:
            raise RuntimeError("Generation did not provide input_ids_seq_length for interleave insertion.")

        controller = _InterleaveWrapperInsertionLogitsProcessor(self, int(prompt_length))
        self._interleave_generation_controller = controller
        processors.append(controller)
        return processors

    def prepare_inputs_for_generation(self, input_ids, user_id=None, interleave_cache=None, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        if user_id is not None:
            model_inputs["user_id"] = user_id
        if interleave_cache is not None:
            model_inputs["interleave_cache"] = interleave_cache
        return model_inputs

