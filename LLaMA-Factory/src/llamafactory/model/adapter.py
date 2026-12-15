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

import json
import os
import re
import shutil
import tempfile
from typing import TYPE_CHECKING, Optional

import torch
from peft import LoraConfig, LoraModel, PeftModel, TaskType, get_peft_model
from transformers.integrations import is_deepspeed_zero3_enabled
from transformers.modeling_utils import is_fsdp_enabled

from ..extras import logging
from .model_utils.misc import find_all_linear_modules, find_expanded_modules
from .model_utils.quantization import QuantizationMethod
from .model_utils.unsloth import get_unsloth_peft_model, load_unsloth_peft_model
from .model_utils.visual import get_forbidden_modules, patch_target_modules


if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel

    from ..hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)

ADAPTER_VOCAB_STATE_KEYS = (
    "base_model.model.model.embed_tokens.weight",
    "base_model.model.lm_head.weight",
)

LEGACY_RECOMMENDATION_MODULE_NAMES = {
    "bpr_query_proj": "recommendation_dual_query_proj",
    "bpr_item_proj": "recommendation_dual_item_proj",
    "bpr_proj": "recommendation_single_query_proj",
    "infonce_proj": "recommendation_infonce_proj",
}


def _rename_legacy_recommendation_key(key: str) -> str:
    parts = key.split(".")
    return ".".join(LEGACY_RECOMMENDATION_MODULE_NAMES.get(part, part) for part in parts)


def _adapter_has_legacy_recommendation_keys(adapter_dir: str) -> bool:
    config_path = os.path.join(adapter_dir, "adapter_config.json")
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as f:
            adapter_config = json.load(f)
        if any(
            _rename_legacy_recommendation_key(name) != name
            for name in adapter_config.get("modules_to_save") or []
        ):
            return True

    safetensors_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if os.path.isfile(safetensors_path):
        from safetensors import safe_open

        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            return any(_rename_legacy_recommendation_key(key) != key for key in f.keys())

    bin_path = os.path.join(adapter_dir, "adapter_model.bin")
    if os.path.isfile(bin_path):
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        return any(_rename_legacy_recommendation_key(key) != key for key in state_dict)
    return False


def _migrate_legacy_recommendation_adapter(
    adapter_dir: str, state_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    migrated_state_dict: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        migrated_key = _rename_legacy_recommendation_key(key)
        if migrated_key in migrated_state_dict:
            raise ValueError(f"Recommendation checkpoint key migration collision: {key} -> {migrated_key}")
        migrated_state_dict[migrated_key] = value

    config_path = os.path.join(adapter_dir, "adapter_config.json")
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as f:
            adapter_config = json.load(f)
        modules_to_save = adapter_config.get("modules_to_save")
        if modules_to_save is not None:
            migrated_modules = [_rename_legacy_recommendation_key(name) for name in modules_to_save]
            if len(migrated_modules) != len(set(migrated_modules)):
                raise ValueError("Recommendation checkpoint module migration produced duplicate modules_to_save entries.")
            adapter_config["modules_to_save"] = migrated_modules
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(adapter_config, f, indent=2, ensure_ascii=False)
                f.write("\n")

    logger.warning_rank0("Migrated legacy recommendation module names while staging adapter: %s", adapter_dir)
    return migrated_state_dict


def _get_adapter_vocab_size(adapter_path: str, adapter_folder: Optional[str] = None) -> Optional[int]:
    adapter_dir = os.path.join(adapter_path, adapter_folder) if adapter_folder else adapter_path

    safetensors_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if os.path.isfile(safetensors_path):
        from safetensors import safe_open

        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            for key in ADAPTER_VOCAB_STATE_KEYS:
                if key in f.keys():
                    return int(f.get_slice(key).get_shape()[0])

    bin_path = os.path.join(adapter_dir, "adapter_model.bin")
    if os.path.isfile(bin_path):
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        for key in ADAPTER_VOCAB_STATE_KEYS:
            if key in state_dict:
                return int(state_dict[key].shape[0])

    return None


def _load_adapter_state_dict(adapter_dir: str) -> tuple[dict[str, torch.Tensor], bool]:
    safetensors_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file

        return load_file(safetensors_path), True

    bin_path = os.path.join(adapter_dir, "adapter_model.bin")
    if os.path.isfile(bin_path):
        return torch.load(bin_path, map_location="cpu", weights_only=True), False

    raise FileNotFoundError(f"No adapter weights found under: {adapter_dir}")


def _save_adapter_state_dict(adapter_dir: str, state_dict: dict[str, torch.Tensor], use_safetensors: bool) -> None:
    if use_safetensors:
        from safetensors.torch import save_file

        save_file(state_dict, os.path.join(adapter_dir, "adapter_model.safetensors"))
    else:
        torch.save(state_dict, os.path.join(adapter_dir, "adapter_model.bin"))


def _pad_adapter_state_dict(
    state_dict: dict[str, torch.Tensor], target_vocab_size: int, adapter_name: str
) -> dict[str, torch.Tensor]:
    for key in ADAPTER_VOCAB_STATE_KEYS:
        if key not in state_dict:
            continue

        tensor = state_dict[key]
        current_vocab_size, hidden_dim = tensor.shape

        if current_vocab_size > target_vocab_size:
            raise ValueError(
                f"Adapter {adapter_name} has vocab size {current_vocab_size}, which is larger than base vocab "
                f"{target_vocab_size}. Refusing to truncate adapter weights."
            )

        if current_vocab_size < target_vocab_size:
            pad_size = target_vocab_size - current_vocab_size
            logger.warning_rank0(
                f"Pad adapter tensor {key} from {current_vocab_size} to {target_vocab_size} "
                f"with {pad_size} zero rows to match the base model."
            )
            pad_tensor = torch.zeros((pad_size, hidden_dim), dtype=tensor.dtype, device=tensor.device)
            state_dict[key] = torch.cat([tensor, pad_tensor], dim=0)

    return state_dict


def _prepare_adapter_for_loading(
    adapter_path: str, target_vocab_size: int, adapter_folder: Optional[str] = None
) -> tuple[str, Optional[tempfile.TemporaryDirectory]]:
    if not os.path.isdir(adapter_path):
        return adapter_path, None

    adapter_dir = os.path.join(adapter_path, adapter_folder) if adapter_folder else adapter_path
    adapter_vocab_size = _get_adapter_vocab_size(adapter_path, adapter_folder)
    needs_vocab_padding = adapter_vocab_size is not None and adapter_vocab_size != target_vocab_size
    needs_recommendation_migration = _adapter_has_legacy_recommendation_keys(adapter_dir)
    if not needs_vocab_padding and not needs_recommendation_migration:
        return adapter_path, None

    temp_dir = tempfile.TemporaryDirectory(prefix="llamafactory_padded_adapter_")
    staged_adapter_path = os.path.join(temp_dir.name, os.path.basename(os.path.normpath(adapter_path)) or "adapter")
    shutil.copytree(adapter_path, staged_adapter_path)

    staged_adapter_dir = os.path.join(staged_adapter_path, adapter_folder) if adapter_folder else staged_adapter_path
    state_dict, use_safetensors = _load_adapter_state_dict(staged_adapter_dir)
    if needs_vocab_padding:
        state_dict = _pad_adapter_state_dict(state_dict, target_vocab_size, adapter_path)
    if needs_recommendation_migration:
        state_dict = _migrate_legacy_recommendation_adapter(staged_adapter_dir, state_dict)
    _save_adapter_state_dict(staged_adapter_dir, state_dict, use_safetensors)
    return staged_adapter_path, temp_dir


def _setup_full_tuning(
    model: "PreTrainedModel",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool,
    cast_trainable_params_to_fp32: bool,
) -> None:
    if not is_trainable:
        return

    logger.info_rank0("Fine-tuning method: Full")
    forbidden_modules = get_forbidden_modules(model.config, finetuning_args)
    for name, param in model.named_parameters():
        if not any(forbidden_module in name for forbidden_module in forbidden_modules):
            if cast_trainable_params_to_fp32:
                param.data = param.data.to(torch.float32)
        else:
            param.requires_grad_(False)


def _setup_freeze_tuning(
    model: "PreTrainedModel",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool,
    cast_trainable_params_to_fp32: bool,
) -> None:
    if not is_trainable:
        return

    logger.info_rank0("Fine-tuning method: Freeze")
    if hasattr(model.config, "text_config"):  # composite models
        config = getattr(model.config, "text_config")
    else:
        config = model.config

    num_layers = (
        getattr(config, "num_hidden_layers", None)
        or getattr(config, "num_layers", None)
        or getattr(config, "n_layer", None)
    )
    if not num_layers:
        raise ValueError("Current model does not support freeze tuning.")

    if finetuning_args.use_llama_pro:
        if num_layers % finetuning_args.freeze_trainable_layers != 0:
            raise ValueError(
                "`num_layers` {} should be divisible by `num_layer_trainable` {}.".format(
                    num_layers, finetuning_args.freeze_trainable_layers
                )
            )

        stride = num_layers // finetuning_args.freeze_trainable_layers
        trainable_layer_ids = range(stride - 1, num_layers + stride - 1, stride)
    elif finetuning_args.freeze_trainable_layers > 0:  # fine-tuning the last n layers if num_layer_trainable > 0
        trainable_layer_ids = range(max(0, num_layers - finetuning_args.freeze_trainable_layers), num_layers)
    else:  # fine-tuning the first n layers if num_layer_trainable < 0
        trainable_layer_ids = range(min(-finetuning_args.freeze_trainable_layers, num_layers))

    hidden_modules = set()
    non_hidden_modules = set()
    for name, _ in model.named_parameters():
        if ".0." in name:
            hidden_modules.add(name.split(".0.")[-1].split(".")[0])
        elif ".1." in name:  # MoD starts from layer 1
            hidden_modules.add(name.split(".1.")[-1].split(".")[0])

        if re.search(r"\.\d+\.", name) is None:
            non_hidden_modules.add(name.split(".")[-2])

    trainable_layers = []
    for module_name in finetuning_args.freeze_trainable_modules:
        if module_name != "all" and module_name not in hidden_modules:
            raise ValueError(
                "Module {} is not found, please choose from {}".format(module_name, ", ".join(hidden_modules))
            )

        for idx in trainable_layer_ids:
            trainable_layers.append(".{:d}.{}".format(idx, module_name if module_name != "all" else ""))

    if finetuning_args.freeze_extra_modules:
        for module_name in finetuning_args.freeze_extra_modules:
            if module_name not in non_hidden_modules:
                raise ValueError(
                    "Module {} is not found, please choose from {}".format(module_name, ", ".join(non_hidden_modules))
                )

            trainable_layers.append(module_name)

    forbidden_modules = get_forbidden_modules(model.config, finetuning_args)
    for name, param in model.named_parameters():
        if any(trainable_layer in name for trainable_layer in trainable_layers) and not any(
            forbidden_module in name for forbidden_module in forbidden_modules
        ):
            if cast_trainable_params_to_fp32:
                param.data = param.data.to(torch.float32)
        else:
            param.requires_grad_(False)

    logger.info_rank0("Set trainable layers: {}".format(",".join(trainable_layers)))


def _setup_lora_tuning(
    config: "PretrainedConfig",
    model: "PreTrainedModel",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool,
    cast_trainable_params_to_fp32: bool,
) -> "PeftModel":
    if is_trainable:
        logger.info_rank0("Fine-tuning method: {}".format("DoRA" if finetuning_args.use_dora else "LoRA"))

    adapter_to_resume = None

    if model_args.adapter_name_or_path is not None:
        is_mergeable = True
        if getattr(model, "quantization_method", None):  # merge lora in quantized model is unstable
            assert len(model_args.adapter_name_or_path) == 1, "Quantized model only accepts a single adapter."
            is_mergeable = False

        if is_deepspeed_zero3_enabled():
            assert len(model_args.adapter_name_or_path) == 1, "Cannot use multiple adapters in DeepSpeed ZeRO-3."
            is_mergeable = False

        if model_args.use_unsloth:
            assert len(model_args.adapter_name_or_path) == 1, "Unsloth model only accepts a single adapter."
            is_mergeable = False

        if (is_trainable and not finetuning_args.create_new_adapter) or (not is_mergeable):
            adapter_to_merge = model_args.adapter_name_or_path[:-1]
            adapter_to_resume = model_args.adapter_name_or_path[-1]
        else:
            adapter_to_merge = model_args.adapter_name_or_path

        init_kwargs = {
            "subfolder": model_args.adapter_folder,
            "offload_folder": model_args.offload_folder,
            "cache_dir": model_args.cache_dir,
            "revision": model_args.model_revision,
            "token": model_args.hf_hub_token,
        }
        base_vocab_size = model.get_input_embeddings().weight.size(0)
        temp_adapter_dirs: list[tempfile.TemporaryDirectory] = []
        prepared_adapter_to_merge = []
        for adapter in adapter_to_merge:
            prepared_adapter, temp_dir = _prepare_adapter_for_loading(adapter, base_vocab_size, model_args.adapter_folder)
            prepared_adapter_to_merge.append(prepared_adapter)
            if temp_dir is not None:
                temp_adapter_dirs.append(temp_dir)

        prepared_adapter_to_resume = adapter_to_resume
        if adapter_to_resume is not None:
            prepared_adapter_to_resume, temp_dir = _prepare_adapter_for_loading(
                adapter_to_resume, base_vocab_size, model_args.adapter_folder
            )
            if temp_dir is not None:
                temp_adapter_dirs.append(temp_dir)

        try:
            for adapter in prepared_adapter_to_merge:
                model: "LoraModel" = PeftModel.from_pretrained(model, adapter, **init_kwargs)
                model = model.merge_and_unload()

            if len(prepared_adapter_to_merge) > 0:
                logger.info_rank0(f"Merged {len(prepared_adapter_to_merge)} adapter(s).")

            if prepared_adapter_to_resume is not None:  # resume lora training
                if model_args.use_unsloth:
                    model = load_unsloth_peft_model(config, model_args, is_trainable=is_trainable)
                else:
                    model = PeftModel.from_pretrained(
                        model, prepared_adapter_to_resume, is_trainable=is_trainable, **init_kwargs
                    )
        finally:
            for temp_dir in temp_adapter_dirs:
                temp_dir.cleanup()

        logger.info_rank0("Loaded adapter(s): {}".format(",".join(model_args.adapter_name_or_path)))

    if is_trainable and adapter_to_resume is None:  # create new lora weights while training
        if len(finetuning_args.lora_target) == 1 and finetuning_args.lora_target[0] == "all":
            target_modules = find_all_linear_modules(model, finetuning_args.freeze_vision_tower)
        else:
            target_modules = finetuning_args.lora_target

        if finetuning_args.use_llama_pro:
            target_modules = find_expanded_modules(model, target_modules, finetuning_args.freeze_trainable_layers)

        target_modules = patch_target_modules(model.config, finetuning_args, target_modules)

        if (
            finetuning_args.use_dora
            and getattr(model, "quantization_method", None) is not None
            and getattr(model, "quantization_method", None) != QuantizationMethod.BITS_AND_BYTES
        ):
            raise ValueError("DoRA is not compatible with PTQ-quantized models.")

        if getattr(model, "_vocab_resized", False) and finetuning_args.additional_target is None:
            input_embeddings = model.get_input_embeddings()
            output_embeddings = model.get_output_embeddings()
            module_names = set()
            for name, module in model.named_modules():
                if module in [input_embeddings, output_embeddings]:
                    module_names.add(name.split(".")[-1])

            finetuning_args.additional_target = module_names
            logger.warning_rank0("Vocab has been resized, add {} to trainable params.".format(",".join(module_names)))

        peft_kwargs = {
            "r": finetuning_args.lora_rank,
            "target_modules": target_modules,
            "lora_alpha": finetuning_args.lora_alpha,
            "lora_dropout": finetuning_args.lora_dropout,
            "use_rslora": finetuning_args.use_rslora,
            "use_dora": finetuning_args.use_dora,
            "modules_to_save": finetuning_args.additional_target,
        }

        if model_args.use_unsloth:
            model = get_unsloth_peft_model(model, model_args, peft_kwargs)
        else:
            if finetuning_args.pissa_init:
                if finetuning_args.pissa_iter == -1:
                    logger.info_rank0("Using PiSSA initialization.")
                    peft_kwargs["init_lora_weights"] = "pissa"
                else:
                    logger.info_rank0(f"Using PiSSA initialization with FSVD steps {finetuning_args.pissa_iter}.")
                    peft_kwargs["init_lora_weights"] = f"pissa_niter_{finetuning_args.pissa_iter}"

            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                **peft_kwargs,
            )
            model = get_peft_model(model, lora_config)

    if is_trainable and cast_trainable_params_to_fp32:
        for param in filter(lambda p: p.requires_grad, model.parameters()):
            param.data = param.data.to(torch.float32)

    return model


def init_adapter(
    config: "PretrainedConfig",
    model: "PreTrainedModel",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool,
) -> "PreTrainedModel":
    r"""
    Initializes the adapters.

    Support full-parameter, freeze and LoRA training.

    Note that the trainable parameters must be cast to float32.
    """
    if is_trainable and getattr(model, "quantization_method", None) is not None:
        if finetuning_args.finetuning_type != "lora":
            raise ValueError("Quantized models can only be used for the LoRA tuning.")

        if finetuning_args.pissa_init:
            raise ValueError("Cannot initialize PiSSA adapter on quantized models.")

    # cast trainable parameters to float32 if:
    # 1. is_trainable and not pure_bf16 and not badam and quantization_bit is not None (qlora)
    # 2. is_trainable and not pure_bf16 and not badam and not zero3 and not fsdp (zero3 or fsdp already in fp32)
    cast_trainable_params_to_fp32 = False
    if not is_trainable:
        pass
    elif finetuning_args.pure_bf16 or finetuning_args.use_badam:
        logger.info_rank0("Pure bf16 / BAdam detected, remaining trainable params in half precision.")
    elif model_args.quantization_bit is None and (is_deepspeed_zero3_enabled() or is_fsdp_enabled()):
        logger.info_rank0("ZeRO3 / FSDP detected, remaining trainable params in float32.")
    else:
        logger.info_rank0("Upcasting trainable params to float32.")
        cast_trainable_params_to_fp32 = True

    if finetuning_args.finetuning_type == "full":
        _setup_full_tuning(model, finetuning_args, is_trainable, cast_trainable_params_to_fp32)
    elif finetuning_args.finetuning_type == "freeze":
        _setup_freeze_tuning(model, finetuning_args, is_trainable, cast_trainable_params_to_fp32)
    elif finetuning_args.finetuning_type == "lora":
        model = _setup_lora_tuning(
            config, model, model_args, finetuning_args, is_trainable, cast_trainable_params_to_fp32
        )
    else:
        raise NotImplementedError(f"Unknown finetuning type: {finetuning_args.finetuning_type}.")

    return model
