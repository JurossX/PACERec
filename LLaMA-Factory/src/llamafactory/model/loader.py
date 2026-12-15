# Copyright 2025 the LlamaFactory team.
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

import os
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, TypedDict

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoProcessor,
    AutoTokenizer,
)

from ..extras import logging
from ..extras.misc import count_parameters, skip_check_imports, try_download_model_from_other_hub
from .adapter import init_adapter
from .model_utils.liger_kernel import apply_liger_kernel
from .model_utils.misc import register_autoclass
from .model_utils.mod import convert_pretrained_model_to_mod, load_mod_pretrained_model
from .model_utils.unsloth import load_unsloth_pretrained_model
from .model_utils.valuehead import load_valuehead_params
from .patcher import patch_config, patch_model, patch_processor, patch_tokenizer, patch_valuehead_model


if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizer, ProcessorMixin

    from ..hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


class TokenizerModule(TypedDict):
    tokenizer: "PreTrainedTokenizer"
    processor: Optional["ProcessorMixin"]


def _get_init_kwargs(model_args: "ModelArguments") -> Dict[str, Any]:
    r"""
    Gets arguments to load config/tokenizer/model.

    Note: including inplace operation of model_args.
    """
    skip_check_imports()
    model_args.model_name_or_path = try_download_model_from_other_hub(model_args)
    return {
        "trust_remote_code": model_args.trust_remote_code,
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.hf_hub_token,
    }


def load_tokenizer(model_args: "ModelArguments") -> "TokenizerModule":
    r"""
    Loads pretrained tokenizer and optionally loads processor.

    Note: including inplace operation of model_args.
    """
    init_kwargs = _get_init_kwargs(model_args)
    config = load_config(model_args)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            use_fast=model_args.use_fast_tokenizer,
            split_special_tokens=model_args.split_special_tokens,
            padding_side="right",
            **init_kwargs,
        )
    except ValueError:  # try the fast one
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            use_fast=True,
            padding_side="right",
            **init_kwargs,
        )
    except Exception as e:
        raise OSError("Failed to load tokenizer.") from e

    patch_tokenizer(tokenizer, model_args)
    if config.model_type == "qwen3_5_text":
        return {"tokenizer": tokenizer, "processor": None}
    try:
        processor = AutoProcessor.from_pretrained(model_args.model_name_or_path, **init_kwargs)
        patch_processor(processor, config, tokenizer, model_args)
    except Exception as e:
        logger.debug(f"Processor was not found: {e}.")
        processor = None

    # Avoid load tokenizer, see:
    # https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/auto/processing_auto.py#L324
    if processor is not None and "Processor" not in processor.__class__.__name__:
        processor = None

    return {"tokenizer": tokenizer, "processor": processor}


def load_config(model_args: "ModelArguments") -> "PretrainedConfig":
    r"""
    Loads model config.
    """
    init_kwargs = _get_init_kwargs(model_args)
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, **init_kwargs)
    return config.get_text_config() if config.model_type == "qwen3_5" else config


def _load_lightgcn_pretrain_after_model_load(model: "PreTrainedModel") -> None:
    if getattr(model.config, "cf_backend", "lightgcn") != "lightgcn":
        return
    lightgcn_pretrain_path = os.environ.get("LIGHTGCN_PRETRAIN_PATH", "").strip()
    if not lightgcn_pretrain_path:
        return

    visited = set()
    stack = [model]
    while stack:
        current = stack.pop()
        if current is None:
            continue

        current_id = id(current)
        if current_id in visited:
            continue
        visited.add(current_id)

        load_fn = getattr(current, "load_lightgcn_pretrain_checkpoint", None)
        if callable(load_fn):
            load_fn(lightgcn_pretrain_path)
            logger.info_rank0(f"Reloaded pretrained LightGCN encoder after model load: {lightgcn_pretrain_path}")
            return

        for attr_name in ("model", "base_model", "module"):
            child = getattr(current, attr_name, None)
            if isinstance(child, torch.nn.Module):
                stack.append(child)

    logger.warning_rank0(
        "LIGHTGCN_PRETRAIN_PATH is set, but no model module exposes "
        f"load_lightgcn_pretrain_checkpoint: {lightgcn_pretrain_path}"
    )


def _initialize_step3_query_token_after_model_load(
    model: "PreTrainedModel", tokenizer: "PreTrainedTokenizer"
) -> None:
    """Initialize the optional Step 3 readout after base and adapter weights are loaded."""
    visited = set()
    stack = [model]
    while stack:
        current = stack.pop()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        initialize_fn = getattr(current, "initialize_step3_query_token", None)
        if callable(initialize_fn):
            initialize_fn(tokenizer)
            logger.info_rank0("Initialized or restored the Step 3 recommendation query token.")
            return
        for attr_name in ("model", "base_model", "module"):
            child = getattr(current, attr_name, None)
            if isinstance(child, torch.nn.Module):
                stack.append(child)


def load_model(
    tokenizer: "PreTrainedTokenizer",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool = False,
    add_valuehead: bool = False,
) -> "PreTrainedModel":
    r"""
    Loads pretrained model.
    """
    init_kwargs = _get_init_kwargs(model_args)
    config = load_config(model_args)
    if config.model_type == "qwen3_5_text":
        from .recommendation.cf_backend import configure_cf
        configure_cf(config, finetuning_args, model_args)
    source_collab_arch = getattr(config, "collab_proj_arch", "legacy")
    if finetuning_args.collab_proj_arch is not None:
        config.collab_proj_arch = finetuning_args.collab_proj_arch
    importing_legacy_collab = (
        source_collab_arch in (None, "legacy")
        and getattr(config, "collab_proj_arch", None) == "linear_ln"
    )
    importing_4tok_from_legacy = (
        source_collab_arch in (None, "legacy")
        and getattr(config, "collab_proj_arch", None) in ("linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated")
    )
    setattr(config, "enable_step3_query_token", bool(finetuning_args.enable_step3_query_token))
    if finetuning_args.replay_query_token:
        if not getattr(config, "replay_query_token", False) and not model_args.adapter_name_or_path:
            config.step3_query_token_initialized = False
        config.replay_query_token = True
        from .recommendation.query_readout import query_token_id
        token_id = query_token_id(tokenizer)
        if getattr(config, "replay_query_token_id", token_id) != token_id or token_id >= config.vocab_size:
            raise ValueError("Dedicated replay Query token does not match checkpoint vocabulary")
        config.replay_query_token_id = token_id
    elif getattr(config, "replay_query_token", False):
        raise ValueError("Enable replay_query_token to load a dedicated Query checkpoint")
    patch_config(config, tokenizer, model_args, init_kwargs, is_trainable)
    apply_liger_kernel(config, model_args, is_trainable, require_logits=(finetuning_args.stage not in ["pt", "sft"]))

    model = None
    lazy_load = False
    if model_args.use_unsloth:
        if model_args.adapter_name_or_path is not None:
            lazy_load = True
        elif is_trainable:
            model = load_unsloth_pretrained_model(config, model_args)

    if model is None and not lazy_load:
        init_kwargs["config"] = config
        init_kwargs["pretrained_model_name_or_path"] = model_args.model_name_or_path

        if model_args.mixture_of_depths == "load":
            model = load_mod_pretrained_model(**init_kwargs)
        else:
            if config.model_type == "qwen3_5_text":
                from .recommendation.qwen3_5 import Qwen35ForRecommendation
                load_class = Qwen35ForRecommendation
            elif type(config) in AutoModelForSeq2SeqLM._model_mapping.keys():
                load_class = AutoModelForSeq2SeqLM
            else:
                load_class = AutoModelForCausalLM

            if model_args.train_from_scratch:
                model = load_class.from_config(config, trust_remote_code=model_args.trust_remote_code)
            else:
                if config.model_type == "qwen3_5_text":
                    load_extra = {"ignore_mismatched_sizes": True} if importing_4tok_from_legacy else {}
                    model, loading_info = load_class.from_pretrained(**init_kwargs, **load_extra, output_loading_info=True)
                    missing_backbone = [key for key in loading_info["missing_keys"]
                                        if key.startswith(("model.", "lm_head."))]
                    mismatched = loading_info.get("mismatched_keys") or []
                    allowed_mismatch = {"collab_proj.0.weight"} if importing_4tok_from_legacy else set()
                    bad_mismatch = [item for item in mismatched if (item[0] if isinstance(item, (tuple, list)) else item) not in allowed_mismatch]
                    if missing_backbone or bad_mismatch:
                        raise RuntimeError(f"Incomplete Qwen3.5 backbone load: {loading_info}")
                    expected_discarded = {"collab_proj.2.weight"} if (importing_legacy_collab or importing_4tok_from_legacy) else set()
                    unexpected = set(loading_info["unexpected_keys"]) - expected_discarded
                    if unexpected:
                        raise RuntimeError(f"Unexpected Qwen3.5 checkpoint weights: {sorted(unexpected)}")
                    if getattr(config, "collab_proj_arch", None) == "linear_ln":
                        required = {"collab_proj.0.weight"}
                        if not importing_legacy_collab:
                            required.update(("collab_proj.layer_norm.weight", "collab_proj.layer_norm.bias"))
                        missing_projection = required.intersection(loading_info["missing_keys"])
                        if missing_projection:
                            raise RuntimeError(f"Incomplete Linear+LayerNorm projection load: {sorted(missing_projection)}")
                    elif getattr(config, "collab_proj_arch", None) in ("linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated") and not importing_4tok_from_legacy:
                        required = {
                            "collab_proj.in_norm.weight", "collab_proj.in_norm.bias",
                            "collab_proj.0.weight",
                            "collab_proj.layer_norm.weight", "collab_proj.layer_norm.bias",
                        }
                        if getattr(config, "collab_proj_arch", None) == "linear_ln_rms_1tok_repeat4_gated":
                            required.add("collab_proj.rms_gate.scale")
                        missing_projection = required.intersection(loading_info["missing_keys"])
                        if missing_projection:
                            raise RuntimeError(f"Incomplete {config.collab_proj_arch} projection load: {sorted(missing_projection)}")
                    report_dir = os.environ.get("MS35_LOADING_REPORT_DIR")
                    if report_dir:
                        Path(report_dir).mkdir(parents=True, exist_ok=True)
                        report = {"source": model_args.model_name_or_path, "loading_info": loading_info}
                        (Path(report_dir) / f"load_{os.getpid()}.json").write_text(json.dumps(report, indent=2, default=str))
                else:
                    model = load_class.from_pretrained(**init_kwargs)
            # import ipdb; ipdb.set_trace()

        if model_args.mixture_of_depths == "convert":
            model = convert_pretrained_model_to_mod(model, config, model_args)

    if not lazy_load:
        patch_model(model, tokenizer, model_args, is_trainable, add_valuehead)
        if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            raise ValueError(
                "Tokenizer exceeds the model vocabulary. Resolve vocabulary resizing and its "
                "training policy before creating adapters; resizing after PEFT setup is unsafe."
            )
        register_autoclass(config, model, tokenizer)

    if hasattr(model, "initialize_collab_output_rms"):
        model.initialize_collab_output_rms()
    if (
        getattr(finetuning_args, "collab_warmstart_path", None)
        and model_args.adapter_name_or_path is None
        and getattr(config, "collab_proj_arch", None) in ("linear_ln_rms_4tok", "linear_ln_rms_8tok")
    ):
        ws_path = Path(finetuning_args.collab_warmstart_path)
        ws_sd = torch.load(ws_path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.collab_proj.in_norm.weight.copy_(ws_sd["collab_proj.in_norm.weight"].to(model.collab_proj.in_norm.weight))
            model.collab_proj.in_norm.bias.copy_(ws_sd["collab_proj.in_norm.bias"].to(model.collab_proj.in_norm.bias))
            model.collab_proj[1].weight.copy_(ws_sd["collab_proj.proj.0.weight"].to(model.collab_proj[1].weight))
            model.collab_proj.layer_norm.weight.copy_(ws_sd["collab_proj.proj.1.weight"].to(model.collab_proj.layer_norm.weight))
            model.collab_proj.layer_norm.bias.copy_(ws_sd["collab_proj.proj.1.bias"].to(model.collab_proj.layer_norm.bias))
            model.step3_query_token.weight.copy_(ws_sd["query_token"].squeeze(0).to(model.step3_query_token.weight))
            model.recommendation_single_query_proj[0].weight.copy_(ws_sd["query_proj.0.weight"].to(model.recommendation_single_query_proj[0].weight))
            model.recommendation_single_query_proj.layer_norm.weight.copy_(ws_sd["query_proj.2.weight"].to(model.recommendation_single_query_proj.layer_norm.weight))
            model.recommendation_single_query_proj.layer_norm.bias.copy_(ws_sd["query_proj.2.bias"].to(model.recommendation_single_query_proj.layer_norm.bias))
            model.recommendation_single_query_proj[3].weight.copy_(ws_sd["query_proj.3.weight"].to(model.recommendation_single_query_proj[3].weight))
        config.step3_query_token_initialized = True
        logger.info_rank0(f"Warm-started {config.collab_proj_arch} collab_proj + query_token + single_query_proj from {ws_path}")
    model = init_adapter(config, model, model_args, finetuning_args, is_trainable)
    _load_lightgcn_pretrain_after_model_load(model)
    if config.model_type == "qwen3_5_text":
        from .recommendation.cf_backend import initialize_cf
        initialize_cf(model, finetuning_args, is_trainable)
    _initialize_step3_query_token_after_model_load(model, tokenizer)

    if add_valuehead:
        from trl import AutoModelForCausalLMWithValueHead
        model = AutoModelForCausalLMWithValueHead.from_pretrained(model)
        patch_valuehead_model(model)

        if model_args.adapter_name_or_path is not None:
            vhead_path = model_args.adapter_name_or_path[-1]
        else:
            vhead_path = model_args.model_name_or_path

        vhead_params = load_valuehead_params(vhead_path, model_args)
        if vhead_params is not None:
            model.load_state_dict(vhead_params, strict=False)
            logger.info_rank0(f"Loaded valuehead from checkpoint: {vhead_path}")

    if not is_trainable:
        model.requires_grad_(False)
        for name, param in model.named_parameters():
            if "recommendation_" in name and "_proj" in name:
                param.data = param.data.to(torch.float32)
            elif getattr(config, "cf_backend", None) == "sasrec" and "lightgcn_encoder" in name:
                # The pinned SASRec tables are loaded in FP32. Keep their values
                # intact when the decoder is cast to the configured dtype.
                continue
            elif param.data.dtype == torch.float32 and model_args.compute_dtype != torch.float32:
                param.data = param.data.to(model_args.compute_dtype)

        model.eval()
    else:
        model.train()

    if config.model_type == "qwen3_5_text" and any((
        finetuning_args.enable_gnn_injection, finetuning_args.enable_recommendation_train,
        finetuning_args.enable_recommendation_eval,
    )):
        graph_audit = model.validate_graph_data()
        graph_audit.update(source_model=model_args.model_name_or_path,
                           phase="train" if is_trainable else "eval",
                           rank=int(os.environ.get("RANK", "0")))
        report_dir = os.environ.get("MS35_LOADING_REPORT_DIR")
        if report_dir:
            Path(report_dir).mkdir(parents=True, exist_ok=True)
            (Path(report_dir) / f"graph_{os.getpid()}.json").write_text(json.dumps(graph_audit, indent=2))
        logger.info_rank0("Graph integrity audit passed: %s edges, exact source match, device=%s.",
                          graph_audit["nnz"], graph_audit["graph_device"])

    trainable_params, all_param = count_parameters(model)
    if is_trainable:
        param_stats = "trainable params: {:,} || all params: {:,} || trainable%: {:.4f}".format(
            trainable_params, all_param, 100 * trainable_params / all_param
        )
    else:
        param_stats = f"all params: {all_param:,}"

    logger.info_rank0(param_stats)

    if model_args.print_param_status and int(os.getenv("LOCAL_RANK", "0")) == 0:
        for name, param in model.named_parameters():
            print(f"name: {name}, dtype: {param.dtype}, device: {param.device}, trainable: {param.requires_grad}")

    return model
