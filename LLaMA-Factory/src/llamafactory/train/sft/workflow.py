# Copyright 2024 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/summarization/run_summarization.py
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

from contextlib import nullcontext
import json
import os
from typing import TYPE_CHECKING, List, Optional

from transformers import TrainerCallback
from transformers.integrations import is_deepspeed_zero3_enabled

from ...data import SFTDataCollatorWith4DAttentionMask, get_dataset, get_template_and_fix_tokenizer
from ...extras.constants import DATA_CONFIG, IGNORE_INDEX
from ...extras.logging import get_logger
from ...extras.misc import calculate_tps, get_logits_processor
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from ...model.model_utils.trainable_audit import audit_trainable_parameters
from ..trainer_utils import create_modelcard_and_push
from .metric import ComputeAccuracy, ComputeSimilarity, eval_logit_processor
from .trainer import CustomSeq2SeqTrainer


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


logger = get_logger(__name__)

OLD_FRAMEWORK_GRAPH_ROOT = "/workspace/users/luozihuan/data/ms/data_ms"
OLD_FRAMEWORK_LIGHTGCN_PRETRAIN_PATH = (
    "/workspace/users/luozihuan/data/ms/code/llm_lightgcn_pretrain/runs/"
    "llm_lightgcn_ml1m_loo_pretrain/llm_lightgcn_encoder.pt"
)


class EvalEpochIntervalCallback(TrainerCallback):
    def __init__(self, eval_epoch_interval: int) -> None:
        self.eval_epoch_interval = max(1, int(eval_epoch_interval))

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.eval_epoch_interval <= 1 or not control.should_evaluate or state.epoch is None:
            return control

        epoch_number = int(float(state.epoch) + 1e-6)
        if epoch_number > 0 and epoch_number % self.eval_epoch_interval != 0:
            control.should_evaluate = False
            logger.info_rank0(
                "Skipping epoch-end eval at epoch %s because eval_epoch_interval=%s.",
                state.epoch,
                self.eval_epoch_interval,
            )

        return control


def _get_nested_model_attr(module, attr_name: str, default=None):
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

        for child_name in ("base_model", "model"):
            child = getattr(current, child_name, None)
            if child is not None and child is not current:
                stack.append(child)

    return default


def _set_nested_model_attr(module, attr_name: str, value) -> None:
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
            setattr(current, attr_name, value)

        for child_name in ("base_model", "model"):
            child = getattr(current, child_name, None)
            if child is not None and child is not current:
                stack.append(child)


def _maybe_set_negative_sampling_targets_path(data_args: "DataArguments") -> None:
    if os.environ.get("NEGATIVE_SAMPLING_TARGETS_PATH"):
        logger.info_rank0(
            "Using explicit NEGATIVE_SAMPLING_TARGETS_PATH=%s.",
            os.environ["NEGATIVE_SAMPLING_TARGETS_PATH"],
        )
        return

    dataset_names = data_args.dataset or []
    if len(dataset_names) == 0:
        return

    dataset_dir = data_args.dataset_dir
    if dataset_dir == "ONLINE" or dataset_dir.startswith("REMOTE:"):
        return

    dataset_name = dataset_names[0]
    config_path = os.path.join(dataset_dir, DATA_CONFIG)
    try:
        with open(config_path, encoding="utf-8") as f:
            dataset_info = json.load(f)
    except Exception as err:
        logger.warning_rank0("Cannot resolve negative sampling dataset from %s: %s.", config_path, err)
        return

    file_name = dataset_info.get(dataset_name, {}).get("file_name")
    if not file_name:
        return

    data_path = os.path.join(dataset_dir, file_name)
    if not os.path.isfile(data_path):
        logger.warning_rank0("Resolved negative sampling dataset path does not exist: %s.", data_path)
        return

    os.environ["NEGATIVE_SAMPLING_TARGETS_PATH"] = data_path
    logger.info_rank0("Resolved NEGATIVE_SAMPLING_TARGETS_PATH from current training dataset: %s.", data_path)


def _maybe_set_graph_environment(
    data_args: "DataArguments",
    use_pretrained_lightgcn: bool = False,
) -> None:
    graph_root = OLD_FRAMEWORK_GRAPH_ROOT
    os.environ["GRAPH_DATA_ROOT"] = graph_root

    graph_file_envs = {
        "GRAPH_ADJ_PATH": "norm_adj.pt",
        "GRAPH_META_PATH": "norm_adj.meta.json",
        "ITEM_TEXTS_PATH": "movie_descriptions.dat",
    }
    for env_name, file_name in graph_file_envs.items():
        file_path = os.path.join(graph_root, file_name)
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"The hard-coded old-framework graph file does not exist: {file_path}")
        os.environ[env_name] = file_path

    negative_sampling_path = os.path.join(graph_root, "ml1m_loo_train_18120.json")
    if not os.path.isfile(negative_sampling_path):
        raise FileNotFoundError(
            f"The hard-coded old-framework negative-sampling file does not exist: {negative_sampling_path}"
        )
    os.environ["NEGATIVE_SAMPLING_TARGETS_PATH"] = negative_sampling_path

    logger.info_rank0("Using hard-coded old-framework graph root: %s.", graph_root)
    if use_pretrained_lightgcn:
        if not os.path.isfile(OLD_FRAMEWORK_LIGHTGCN_PRETRAIN_PATH):
            raise FileNotFoundError(
                "The hard-coded old-framework LightGCN checkpoint does not exist: "
                f"{OLD_FRAMEWORK_LIGHTGCN_PRETRAIN_PATH}"
            )
        os.environ["LIGHTGCN_PRETRAIN_PATH"] = OLD_FRAMEWORK_LIGHTGCN_PRETRAIN_PATH
        logger.info_rank0(
            "Using hard-coded old-framework LightGCN checkpoint for training initialization: %s.",
            OLD_FRAMEWORK_LIGHTGCN_PRETRAIN_PATH,
        )
    else:
        # Eval must use the LightGCN parameters stored in the merged model.
        # Remove any inherited shell value before model loading can reload the
        # standalone pretraining checkpoint over those parameters.
        os.environ.pop("LIGHTGCN_PRETRAIN_PATH", None)
        logger.info_rank0(
            "Using merged-model LightGCN weights for evaluation; pretrained override disabled."
        )


def run_sft(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[List["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    tokenizer.padding_side = "left" 
    if finetuning_args.enable_recommendation_train and data_args.packing:
        raise ValueError("Recommendation training is not supported with packed SFT datasets.")
    if finetuning_args.enable_segt_train and data_args.packing:
        raise ValueError("SEGT training is not supported with packed SFT datasets.")
    # Register all recommendation-specific placeholders with the active tokenizer.
    tokenizer.add_special_tokens(
        {
            "extra_special_tokens": [
                "<|item_emb|>",
                "<|user_emb|>",
                "<|align_pad|>",
                "<|summary_emb|>",
            ]
        },
        replace_extra_special_tokens=False,
    )

    dataset_names = data_args.dataset or data_args.eval_dataset or []
    do_interleave = bool(finetuning_args.prompt_candidate_pool_size or (dataset_names and "interleave" in dataset_names[0]))
    if not model_args.disable_gradient_checkpointing and model_args.use_reentrant_gc:
        if finetuning_args.enable_recommendation_train:
            logger.warning_rank0(
                "Detected active recommendation training with reentrant gradient checkpointing. "
                "Switching `use_reentrant_gc` to False to avoid DDP 'marked ready twice' errors "
                "caused by the auxiliary full-answer query generation path."
            )
            model_args.use_reentrant_gc = False
        elif do_interleave:
            logger.warning_rank0(
                "Detected interleave SFT with reentrant gradient checkpointing. "
                "Switching `use_reentrant_gc` to False to avoid DDP 'marked ready twice' errors "
                "caused by the interleave forward path under LoRA + checkpointing."
            )
            model_args.use_reentrant_gc = False

    # Trainer enables gradient checkpointing again immediately before training. Keep its
    # checkpoint kwargs aligned with the model-side setting; otherwise Trainer silently
    # restores the reentrant default and dual-forward generated replay marks LoRA parameters
    # ready twice under DDP.
    if training_args.gradient_checkpointing and not model_args.use_reentrant_gc:
        gradient_checkpointing_kwargs = dict(training_args.gradient_checkpointing_kwargs or {})
        gradient_checkpointing_kwargs["use_reentrant"] = False
        training_args.gradient_checkpointing_kwargs = gradient_checkpointing_kwargs
        logger.info_rank0("Using non-reentrant gradient checkpointing in both model setup and Trainer.")

    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    if finetuning_args.replay_query_token:
        from ...model.recommendation.query_readout import QUERY_TOKEN

        # The static archive is bound to the original dataset preprocessing fingerprint.
        # Register the reserved ranking-only token after dataset tokenization.
        tokenizer.add_special_tokens({"extra_special_tokens": [QUERY_TOKEN]}, replace_extra_special_tokens=False)
    if (
        finetuning_args.enable_recommendation_train
        or finetuning_args.enable_recommendation_eval
        or finetuning_args.enable_gnn_injection
    ):
        lightgcn_train_source = os.environ.get("LIGHTGCN_TRAIN_SOURCE", "pretrained").strip().lower()
        if lightgcn_train_source not in {"pretrained", "merged_model"}:
            raise ValueError(
                "LIGHTGCN_TRAIN_SOURCE must be `pretrained` or `merged_model`, "
                f"but got {lightgcn_train_source!r}."
            )
        use_pretrained_lightgcn = (bool(training_args.do_train) and lightgcn_train_source == "pretrained"
                                  and finetuning_args.cf_backend in (None, "lightgcn"))
        _maybe_set_graph_environment(data_args, use_pretrained_lightgcn=use_pretrained_lightgcn)
        if training_args.do_train:
            if finetuning_args.cf_backend in ("bert4rec", "sasrec"):
                logger.info_rank0("Resolved training CF: frozen %s; bundle SHA256=%s; no graph propagation.",
                                  finetuning_args.cf_backend, finetuning_args.cf_embeddings_sha256)
            else:
                logger.info_rank0("Resolved training LightGCN source: %s.", lightgcn_train_source)

    if (
        training_args.do_train
        and finetuning_args.enable_recommendation_train
    ):
        _maybe_set_negative_sampling_targets_path(data_args)

    os.environ["SEMANTIC_EMB_DIM"] = str(int(finetuning_args.semantic_emb_dim))
    if finetuning_args.semantic_item_embs_path:
        semantic_item_embs_path = os.path.abspath(os.path.expanduser(str(finetuning_args.semantic_item_embs_path)))
        os.environ["SEMANTIC_ITEM_EMBS_PATH"] = semantic_item_embs_path
        logger.info_rank0("Resolved SEMANTIC_ITEM_EMBS_PATH: %s.", semantic_item_embs_path)
    if finetuning_args.segt_llm_item_embs_path:
        segt_llm_item_embs_path = os.path.abspath(os.path.expanduser(str(finetuning_args.segt_llm_item_embs_path)))
        os.environ["SEGT_LLM_ITEM_EMBS_PATH"] = segt_llm_item_embs_path
        logger.info_rank0("Resolved SEGT_LLM_ITEM_EMBS_PATH: %s.", segt_llm_item_embs_path)
    os.environ["SEGT_INFONCE_TEMPERATURE"] = str(float(finetuning_args.segt_infonce_temperature))
    os.environ["SEGT_COS_LOSS_WEIGHT"] = str(float(finetuning_args.segt_cos_loss_weight))
    os.environ["SEGT_RECOGNITION_LOSS_WEIGHT"] = str(float(finetuning_args.segt_recognition_loss_weight))
    os.environ["SEGT_CATEGORY_LOSS_WEIGHT"] = str(float(finetuning_args.segt_category_loss_weight))

    def _resolve_segt_answer_token_ids(texts: List[str]) -> List[int]:
        token_ids = []
        for text in texts:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if len(encoded) == 1:
                token_ids.append(int(encoded[0]))
        token_ids = sorted(set(token_ids))
        if not token_ids:
            raise ValueError(f"Could not resolve any single-token SEGT answer ids from {texts!r}.")
        return token_ids

    segt_yes_token_ids = _resolve_segt_answer_token_ids(["Yes", " Yes", "\nYes"])
    segt_no_token_ids = _resolve_segt_answer_token_ids(["No", " No", "\nNo"])
    os.environ["SEGT_YES_TOKEN_IDS"] = json.dumps(segt_yes_token_ids)
    os.environ["SEGT_NO_TOKEN_IDS"] = json.dumps(segt_no_token_ids)
    logger.info_rank0("Resolved SEGT answer token ids: yes=%s no=%s.", segt_yes_token_ids, segt_no_token_ids)

    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)
    

    current_vocab_size = model.get_input_embeddings().weight.size(0)
    if len(tokenizer) > current_vocab_size:
        raise ValueError("Tokenizer exceeds model vocabulary after adapter setup; refusing a late resize.")
    elif len(tokenizer) < current_vocab_size:
        logger.warning_rank0(
            f"Skip shrinking embedding layer from {current_vocab_size} to {len(tokenizer)}. "
            "Keeping the base-model vocab size to avoid adapter/export mismatches."
        )
    
    # load tokenizer for qwen2
    model.tokenizer = tokenizer
    
    if hasattr(model, "base_model"):
        model.base_model.tokenizer = tokenizer
        if hasattr(model.base_model, "model"):
            model.base_model.model.tokenizer = tokenizer
            
    if hasattr(model, "model"):
        model.model.tokenizer = tokenizer
        if hasattr(model.model, "model"):
            model.model.model.tokenizer = tokenizer
    _set_nested_model_attr(model, "prompt_candidate_pool_size", finetuning_args.prompt_candidate_pool_size)
    _set_nested_model_attr(model, "enable_recommendation_train", bool(finetuning_args.enable_recommendation_train))
    _set_nested_model_attr(model, "enable_recommendation_eval", bool(finetuning_args.enable_recommendation_eval))
    _set_nested_model_attr(model, "enable_bpr_loss", bool(finetuning_args.enable_bpr_loss))
    for name in ('enable_evidence_util_loss', 'evidence_util_loss_weight', 'evidence_util_margin'):
        _set_nested_model_attr(model, name, getattr(finetuning_args, name))

    _set_nested_model_attr(model, "enable_full_item_ce_loss", bool(finetuning_args.enable_full_item_ce_loss))
    _set_nested_model_attr(model, "enable_infonce_loss", bool(finetuning_args.enable_infonce_loss))
    _set_nested_model_attr(model, "lm_loss_weight", float(finetuning_args.lm_loss_weight))
    _set_nested_model_attr(model, "bpr_loss_weight", float(finetuning_args.bpr_loss_weight))
    _set_nested_model_attr(model, "full_item_ce_loss_weight", float(finetuning_args.full_item_ce_loss_weight))
    _set_nested_model_attr(model, "full_item_ce_temperature", float(finetuning_args.full_item_ce_temperature))
    _set_nested_model_attr(model, "infonce_loss_weight", float(finetuning_args.infonce_loss_weight))
    _set_nested_model_attr(model, "infonce_temperature", float(finetuning_args.infonce_temperature))
    _set_nested_model_attr(model, "infonce_projection_mode", str(finetuning_args.infonce_projection_mode).lower())
    _set_nested_model_attr(model, "contrastive_loss_mode", finetuning_args.contrastive_loss_mode)
    _set_nested_model_attr(model, "evidence_contrastive_scope", finetuning_args.evidence_contrastive_scope)
    _set_nested_model_attr(model, "evidence_contrastive_interval", finetuning_args.evidence_contrastive_interval)
    _set_nested_model_attr(model, "bpr_num_negatives", int(finetuning_args.bpr_num_negatives))
    _set_nested_model_attr(model, "recommendation_negative_sampling", finetuning_args.recommendation_negative_sampling)
    _set_nested_model_attr(model, "in_batch_negative_filter", finetuning_args.in_batch_negative_filter)
    _set_nested_model_attr(model, "in_batch_sampling_strategy", finetuning_args.in_batch_sampling_strategy)
    _set_nested_model_attr(model, "bpr_negative_chunk_size", int(finetuning_args.bpr_negative_chunk_size))
    _set_nested_model_attr(model, "infonce_num_negatives", int(finetuning_args.infonce_num_negatives))
    _set_nested_model_attr(model, "recommendation_query_anchor", str(finetuning_args.recommendation_query_anchor).lower())
    _set_nested_model_attr(model, "enable_step3_query_token", bool(finetuning_args.enable_step3_query_token))
    _set_nested_model_attr(model, "train_step3_query_token", bool(finetuning_args.train_step3_query_token))
    _set_nested_model_attr(model, "recommendation_train_query_source", str(finetuning_args.recommendation_train_query_source).lower())
    _set_nested_model_attr(
        model, "recommendation_projection_mode", str(finetuning_args.recommendation_projection_mode).lower()
    )
    _set_nested_model_attr(model, "train_llm_lora", bool(finetuning_args.train_llm_lora))
    _set_nested_model_attr(model, "train_lightgcn_encoder", bool(finetuning_args.train_lightgcn_encoder)
                           and getattr(model.config, "cf_backend", "lightgcn") == "lightgcn")
    _set_nested_model_attr(model, "enable_lm_loss", bool(finetuning_args.enable_lm_loss))
    _set_nested_model_attr(model, "enable_segt_train", bool(finetuning_args.enable_segt_train))
    _set_nested_model_attr(model, "segt_llm_item_embs_path", finetuning_args.segt_llm_item_embs_path or "")
    _set_nested_model_attr(model, "segt_infonce_temperature", float(finetuning_args.segt_infonce_temperature))
    _set_nested_model_attr(model, "segt_cos_loss_weight", float(finetuning_args.segt_cos_loss_weight))
    _set_nested_model_attr(model, "segt_recognition_loss_weight", float(finetuning_args.segt_recognition_loss_weight))
    _set_nested_model_attr(model, "segt_category_loss_weight", float(finetuning_args.segt_category_loss_weight))
    _set_nested_model_attr(model, "segt_yes_token_ids", segt_yes_token_ids)
    _set_nested_model_attr(model, "segt_no_token_ids", segt_no_token_ids)
    _set_nested_model_attr(model, "enable_graph_injection", bool(finetuning_args.enable_gnn_injection))
    _set_nested_model_attr(model, "enable_item_token_injection", bool(finetuning_args.enable_item_token_injection))
    _set_nested_model_attr(model, "enable_user_token_injection", bool(finetuning_args.enable_user_token_injection))
    _set_nested_model_attr(model, "auto_interleave_wrapper_insertion", bool(finetuning_args.enable_interleave_tokens))
    _set_nested_model_attr(
        model, "zero_item_interleave_payload", bool(finetuning_args.zero_item_interleave_payload)
    )
    _set_nested_model_attr(
        model, "zero_user_interleave_payload", bool(finetuning_args.zero_user_interleave_payload)
    )
    _set_nested_model_attr(model, "gnn_injection_mode", str(finetuning_args.gnn_injection_mode).lower())
    _set_nested_model_attr(model, "gnn_injection_gate_init", float(finetuning_args.gnn_injection_gate_init))
    _set_nested_model_attr(model, "graph_injection_scale", float(finetuning_args.graph_injection_scale))
    _set_nested_model_attr(model, "semantic_item_embs_path", finetuning_args.semantic_item_embs_path or "")
    _set_nested_model_attr(model, "semantic_emb_dim", int(finetuning_args.semantic_emb_dim))
    if finetuning_args.enable_recommendation_train:
        logger.info_rank0(
            "Negative sampling: mode=%s, in_batch_filter=%s, strategy=%s, scope=optimizer_window; "
            "in_batch ignores fixed negative counts and BPR chunking.",
            finetuning_args.recommendation_negative_sampling, finetuning_args.in_batch_negative_filter,
            finetuning_args.in_batch_sampling_strategy,
        )
        in_batch = finetuning_args.recommendation_negative_sampling == "in_batch"
        bpr_sampling = ("items=window_candidates, chunk=disabled" if in_batch else
                        f"items={finetuning_args.bpr_num_negatives}, "
                        f"chunk={finetuning_args.bpr_negative_chunk_size or finetuning_args.bpr_num_negatives}")
        infonce_sampling = "window_candidates" if in_batch else str(finetuning_args.infonce_num_negatives)
        if in_batch and finetuning_args.in_batch_sampling_strategy == "history_global":
            bpr_sampling = "items=current_window_histories+targets, K=window_size, uniform_without_replacement"
            infonce_sampling = "global_users, K=window_size, uniform_without_replacement"
        logger.info_rank0(
            "Recommendation losses: "
            f"BPR={finetuning_args.enable_bpr_loss} "
            f"({bpr_sampling}), "
            f"full_item_ce={finetuning_args.enable_full_item_ce_loss} "
            f"(temperature={finetuning_args.full_item_ce_temperature}), "
            f"query_source={finetuning_args.recommendation_train_query_source}, "
            f"InfoNCE={finetuning_args.enable_infonce_loss} "
            f"(projection={finetuning_args.infonce_projection_mode}, "
            f"users={infonce_sampling}, temperature={finetuning_args.infonce_temperature})."
        )
            
    # interleave:
    enable_recommendation = bool(finetuning_args.enable_recommendation_train)
    train_lightgcn_encoder = (bool(finetuning_args.train_lightgcn_encoder)
                             and getattr(model.config, "cf_backend", "lightgcn") == "lightgcn")
    enable_retrieval_loss = enable_recommendation and (
        finetuning_args.enable_bpr_loss or finetuning_args.enable_full_item_ce_loss
    )
    enable_infonce = enable_recommendation and finetuning_args.enable_infonce_loss
    recommendation_projection_mode = str(finetuning_args.recommendation_projection_mode).lower()
    infonce_projection_mode = str(finetuning_args.infonce_projection_mode).lower()
    share_infonce_projection = enable_infonce and infonce_projection_mode == "shared"
    train_recommendation_projection = enable_retrieval_loss or share_infonce_projection
    additional_target_names = set(finetuning_args.additional_target or [])
    interleave_only_projection_tuning = (
        do_interleave
        and bool(finetuning_args.enable_gnn_injection)
        and additional_target_names == {"collab_proj"}
    )
    if interleave_only_projection_tuning:
        train_recommendation_projection = False
    active_recommendation_module_names = (
        ("recommendation_single_query_proj",)
        if recommendation_projection_mode == "single"
        else ("recommendation_dual_query_proj", "recommendation_dual_item_proj")
    )

    def is_active_recommendation_parameter(name: str) -> bool:
        return any(module_name in name for module_name in active_recommendation_module_names)

    def is_any_recommendation_parameter(name: str) -> bool:
        return any(
            module_name in name
            for module_name in (
                "recommendation_single_query_proj",
                "recommendation_dual_query_proj",
                "recommendation_dual_item_proj",
            )
        )
    if do_interleave:
        if finetuning_args.enable_gnn_injection:
            print(
                "Interleave data enabled: runtime item/user embedding injection is active "
                f"(mode={str(finetuning_args.gnn_injection_mode).lower()})."
            )
        else:
            print(
                "Interleave data enabled: runtime item/user embedding injection is disabled; "
                "the interleave-formatted text is processed without graph payload replacement."
            )
        from torch import nn

        interleave_token = _get_nested_model_attr(model, "interleave_token")
        logit_scale = _get_nested_model_attr(model, "logit_scale")
        graph_injection_gate = _get_nested_model_attr(model, "graph_injection_gate")
        logit_scale_init_value = _get_nested_model_attr(model, "logit_scale_init_value", 2.65926)
        grad_scaler = _get_nested_model_attr(model, "grad_scaler", 20)

        if is_deepspeed_zero3_enabled():
            import deepspeed  # type: ignore

            context_maybe_zero3 = deepspeed.zero.GatheredParameters(
                [interleave_token, logit_scale],
                modifier_rank=0,
            )
        else:
            context_maybe_zero3 = nullcontext()

        with context_maybe_zero3:
            if not is_deepspeed_zero3_enabled() or training_args.process_index == 0:
                if interleave_token is not None:
                    nn.init.xavier_uniform_(interleave_token)
                if logit_scale is not None:
                    nn.init.constant_(logit_scale, logit_scale_init_value / grad_scaler)
                if (
                    graph_injection_gate is not None
                    and training_args.do_train
                    and training_args.resume_from_checkpoint is None
                ):
                    gate_init_value = float(finetuning_args.gnn_injection_gate_init)
                    if hasattr(graph_injection_gate, "weight"):
                        nn.init.constant_(graph_injection_gate.weight, gate_init_value)
                    modules_to_save = getattr(graph_injection_gate, "modules_to_save", None)
                    if modules_to_save is not None:
                        for saved_module in modules_to_save.values():
                            if hasattr(saved_module, "weight"):
                                nn.init.constant_(saved_module.weight, gate_init_value)
                    original_module = getattr(graph_injection_gate, "original_module", None)
                    if original_module is not None and hasattr(original_module, "weight"):
                        nn.init.constant_(original_module.weight, gate_init_value)

        enable_graph_injection = bool(finetuning_args.enable_gnn_injection)
        for n, p in model.named_parameters():
            if 'original_module' in n:
                p.requires_grad = False
                continue

            if 'step3_query_token' in n:
                p.requires_grad = bool(finetuning_args.train_step3_query_token)
                continue

            if is_any_recommendation_parameter(n):
                p.requires_grad = train_recommendation_projection and is_active_recommendation_parameter(n)
                continue

            if 'recommendation_infonce_proj' in n:
                p.requires_grad = enable_infonce and not share_infonce_projection and not interleave_only_projection_tuning
                continue

            if 'graph_injection_gate' in n:
                p.requires_grad = False
                continue

            if 'semantic_proj' in n:
                p.requires_grad = bool(finetuning_args.enable_segt_train)
                continue

            if 'collab_proj' in n:
                p.requires_grad = (
                    "collab_proj" in additional_target_names
                    and enable_graph_injection
                    and (
                        bool(finetuning_args.enable_item_token_injection)
                        or bool(finetuning_args.enable_user_token_injection)
                    )
                )
                continue

            if 'lightgcn_encoder' in n:
                p.requires_grad = train_lightgcn_encoder and (enable_graph_injection or enable_recommendation)
                continue

            if 'shared_graph_proj' in n:
                p.requires_grad = False
                continue
                
            if 'pooler' in n or 'interleave_token' in n or 'logit_scale' in n or 'vis_projection' in n:
                p.requires_grad = False
    else:
        print("no interleave")
        for n, p in model.named_parameters():
            if 'original_module' in n:
                p.requires_grad = False
                continue

            if 'step3_query_token' in n:
                p.requires_grad = bool(finetuning_args.train_step3_query_token)
                continue

            if is_any_recommendation_parameter(n):
                p.requires_grad = train_recommendation_projection and is_active_recommendation_parameter(n)
                continue

            if 'recommendation_infonce_proj' in n:
                p.requires_grad = enable_infonce and not share_infonce_projection and not interleave_only_projection_tuning
                continue

            if 'graph_injection_gate' in n:
                p.requires_grad = False
                continue

            if 'semantic_proj' in n:
                p.requires_grad = bool(finetuning_args.enable_segt_train)
                continue

            if 'collab_proj' in n:
                p.requires_grad = (
                    "collab_proj" in additional_target_names
                    and bool(finetuning_args.enable_gnn_injection)
                    and (
                        bool(finetuning_args.enable_item_token_injection)
                        or bool(finetuning_args.enable_user_token_injection)
                    )
                )
                continue

            if 'shared_graph_proj' in n:
                p.requires_grad = False
                continue

            if 'lightgcn_encoder' in n:
                p.requires_grad = train_lightgcn_encoder and (
                    bool(finetuning_args.enable_gnn_injection) or enable_recommendation
                )
                continue

            if 'pooler' in n or 'interleave_token' in n or 'logit_scale' in n or 'vis_projection' in n:
                p.requires_grad = False

    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = bool(finetuning_args.train_llm_lora)

    step3_query_trainable_params = sum(
        int(param.numel())
        for name, param in model.named_parameters()
        if "step3_query_token" in name and "original_module" not in name and param.requires_grad
    )
    if training_args.do_train and finetuning_args.train_step3_query_token:
        if "step3_query_token" not in additional_target_names:
            raise RuntimeError(
                "Trainable Step 3 query token must be listed in `additional_target` so PEFT saves it."
            )
        if step3_query_trainable_params == 0:
            raise RuntimeError("Step 3 query token training is enabled, but it has zero trainable parameters.")
    if (
        training_args.do_train
        and finetuning_args.enable_recommendation_train
        and finetuning_args.recommendation_train_query_source == "teacher_forced_label"
        and finetuning_args.recommendation_query_anchor == "step3_item_emb"
    ):
        logger.info_rank0(
            "Teacher-forced Step 3 item-embedding query enabled. The dataset must place the query token before "
            "the Step 3 item name; the Stage 2/3 pipeline preflight enforces this ordering."
        )

    interleave_proj_trainable_params = 0
    if bool(finetuning_args.enable_gnn_injection):
        for name, param in model.named_parameters():
            if "original_module" in name:
                continue
            if "semantic_proj" in name:
                param.requires_grad = bool(finetuning_args.enable_segt_train)
            elif "collab_proj" in name:
                param.requires_grad = (
                    "collab_proj" in additional_target_names
                    and (
                        bool(finetuning_args.enable_item_token_injection)
                        or bool(finetuning_args.enable_user_token_injection)
                    )
                )

            if (
                param.requires_grad
                and "collab_proj" in name
            ):
                interleave_proj_trainable_params += int(param.numel())

        if (
            training_args.do_train
            and bool(finetuning_args.enable_item_token_injection or finetuning_args.enable_user_token_injection)
            and interleave_proj_trainable_params == 0
            and finetuning_args.additional_target is not None
            and "collab_proj" in finetuning_args.additional_target
        ):
            raise RuntimeError(
                "GNN injection is enabled, but collab_proj has zero trainable parameters. "
                "Check additional_target and PEFT modules_to_save wrapping."
            )

        if (
            training_args.do_train
            and bool(finetuning_args.enable_item_token_injection or finetuning_args.enable_user_token_injection)
            and _get_nested_model_attr(model, "norm_adj_matrix") is None
        ):
            graph_adj_path = _get_nested_model_attr(model, "graph_adj_path", None)
            raise RuntimeError(
                "GNN injection is enabled, but the normalized adjacency matrix was not loaded. "
                f"Resolved graph_adj_path={graph_adj_path!r}. Set GRAPH_DATA_ROOT and GRAPH_ADJ_PATH to the "
                "old-framework ML-1M graph files before starting interleave training."
            )

    logger.info_rank0(
        "Interleave trainable params: collab_proj=%s, step3_query_token=%s.",
        interleave_proj_trainable_params,
        step3_query_trainable_params,
    )
    logger.info_rank0(
        "Recommendation training controls: projection=%s, infonce_projection=%s, interleave_only_projection_tuning=%s, "
        "train_llm_lora=%s, train_lightgcn_encoder=%s, lm_loss=%s, lm_loss_weight=%s, gnn_injection=%s, "
        "item_token_injection=%s, user_token_injection=%s, zero_item_payload=%s, zero_user_payload=%s, "
        "segt_train=%s, segt_recognition_weight=%s, "
        "learning_rate=%s, lora_learning_rate=%s, collab_proj_learning_rate=%s.",
        recommendation_projection_mode,
        infonce_projection_mode,
        bool(interleave_only_projection_tuning),
        bool(finetuning_args.train_llm_lora),
        bool(finetuning_args.train_lightgcn_encoder),
        bool(finetuning_args.enable_lm_loss),
        float(finetuning_args.lm_loss_weight),
        bool(finetuning_args.enable_gnn_injection),
        bool(finetuning_args.enable_item_token_injection),
        bool(finetuning_args.enable_user_token_injection),
        bool(finetuning_args.zero_item_interleave_payload),
        bool(finetuning_args.zero_user_interleave_payload),
        bool(finetuning_args.enable_segt_train),
        float(finetuning_args.segt_recognition_loss_weight),
        float(training_args.learning_rate),
        finetuning_args.lora_learning_rate,
        finetuning_args.collab_proj_learning_rate,
    )
                
    if getattr(model, "is_quantized", False) and not training_args.do_train:
        setattr(model, "_hf_peft_config_loaded", True)  

    data_collator = SFTDataCollatorWith4DAttentionMask(
        template=template,
        model=model if not training_args.predict_with_generate else None,
        pad_to_multiple_of=8 if training_args.do_train else None,
        label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
        block_diag_attn=model_args.block_diag_attn,
        attn_implementation=getattr(model.config, "_attn_implementation", None),
        compute_dtype=model_args.compute_dtype,
        **tokenizer_module,
    )

    training_args.generation_max_length = training_args.generation_max_length or data_args.cutoff_len
    training_args.generation_num_beams = data_args.eval_num_beams or training_args.generation_num_beams
    training_args.remove_unused_columns = False  

    eval_epoch_interval = int(getattr(finetuning_args, "eval_epoch_interval", 1))
    if training_args.do_eval and eval_epoch_interval > 1:
        callbacks = list(callbacks or [])
        callbacks.append(EvalEpochIntervalCallback(eval_epoch_interval))
        logger.info_rank0("Epoch-end evaluation will run every %s epochs.", eval_epoch_interval)

    metric_module = {}
    if training_args.predict_with_generate:
        metric_module["compute_metrics"] = ComputeSimilarity(tokenizer=tokenizer)
    elif finetuning_args.compute_accuracy:
        metric_module["compute_metrics"] = ComputeAccuracy()
        metric_module["preprocess_logits_for_metrics"] = eval_logit_processor

    # The loader's counts precede the Stage1/Stage3 freezing above. Validate the
    # final set, before Trainer can create an optimizer or take a training step.
    if training_args.do_train and model.config.model_type == "qwen3_5_text":
        if finetuning_args.finetuning_type != "lora":
            raise ValueError("The Qwen3.5 comparison recipe requires LoRA tuning.")
        audit = audit_trainable_parameters(
            model, finetuning_args, training_args.output_dir, training_args.should_save
        )
        logger.info_rank0(
            "Pre-training parameter audit passed: stage=%s, trainable=%s, groups=%s.",
            audit["stage"], audit["trainable_params"], audit["groups"],
        )

    trainer = CustomSeq2SeqTrainer(
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        data_args=data_args,
        data_collator=data_collator,
        callbacks=callbacks,
        **dataset_module,
        **tokenizer_module,
        **metric_module,
    )

    gen_kwargs = generating_args.to_dict(obey_generation_config=True)
    # Do not terminate generation on recommendation placeholders such as
    # recommendation injection placeholders. Treating all additional special tokens as EOS truncates
    # decoding at Step 1/Step 2 for interleaved recommendation prompts.
    gen_kwargs["eos_token_id"] = tokenizer.eos_token_id
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    gen_kwargs["logits_processor"] = get_logits_processor()
    if finetuning_args.replay_query_token:
        from ...model.recommendation.query_readout import query_token_id
        gen_kwargs["suppress_tokens"] = sorted(set(gen_kwargs.get("suppress_tokens") or []) | {query_token_id(tokenizer)})
    if training_args.predict_with_generate:
        force_synced_gpus = os.environ.get("LLAMAFACTORY_FORCE_SYNCED_GPUS")
        if force_synced_gpus is not None:
            gen_kwargs["synced_gpus"] = force_synced_gpus.strip() == "1"
            logger.warning_rank0(
                "Override generation synced_gpus via LLAMAFACTORY_FORCE_SYNCED_GPUS="
                f"{force_synced_gpus!r} -> {gen_kwargs['synced_gpus']}"
            )

    trainer._default_generation_kwargs = dict(gen_kwargs)
    if finetuning_args.generated_replay_trajectory_mode != "online":
        from .trajectory_cache import bind_trajectories, prepare_trajectories
        if finetuning_args.generated_replay_trajectory_mode == "checkpoint_once":
            from .trajectory_refresh import load_refresh_checkpoint
            load_refresh_checkpoint(trainer)
        if finetuning_args.generated_replay_prepare_only:
            prepare_trajectories(trainer, model_args)
            return
        bind_trajectories(trainer, model_args)
    

    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        if finetuning_args.include_effective_tokens_per_second:
            train_result.metrics["effective_tokens_per_sec"] = calculate_tps(
                dataset_module["train_dataset"], train_result.metrics, stage="sft"
            )

        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            plot_loss(training_args.output_dir, keys=["loss", "eval_loss", "eval_accuracy"])

    skip_post_train_eval = (
        bool(training_args.do_train)
        and os.environ.get("LLAMAFACTORY_SKIP_POST_TRAIN_EVAL", "0").strip() == "1"
    )

    if training_args.do_eval and not skip_post_train_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval", **gen_kwargs)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)
    elif training_args.do_eval and skip_post_train_eval:
        logger.info_rank0("Skipping post-train eval because LLAMAFACTORY_SKIP_POST_TRAIN_EVAL=1.")

    if training_args.do_predict and not skip_post_train_eval:
        logger.warning_rank0_once("Batch generation can be very slow. Consider using `scripts/vllm_infer.py` instead.")
        predict_results = trainer.predict(dataset_module["eval_dataset"], metric_key_prefix="predict", **gen_kwargs)
        trainer.log_metrics("predict", predict_results.metrics)
        trainer.save_metrics("predict", predict_results.metrics)
        trainer.save_predictions(dataset_module["eval_dataset"], predict_results, generating_args.skip_special_tokens)
    elif training_args.do_predict and skip_post_train_eval:
        logger.info_rank0("Skipping post-train predict because LLAMAFACTORY_SKIP_POST_TRAIN_EVAL=1.")

    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)
