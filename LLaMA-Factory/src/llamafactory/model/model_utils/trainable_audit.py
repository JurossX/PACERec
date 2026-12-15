"""Validate the Qwen3.5 comparison recipe after all SFT freezing decisions."""
import json
import os
from pathlib import Path


def audit_trainable_parameters(model, finetuning_args, output_dir, should_save=True):
    fine = finetuning_args
    stage = "stage3" if fine.enable_recommendation_train else "stage1"
    required = {"lora"} if fine.train_llm_lora else set()
    if stage == "stage3":
        if fine.enable_gnn_injection and (fine.enable_item_token_injection or fine.enable_user_token_injection):
            required.add("collab_proj")
        shared_infonce = fine.enable_infonce_loss and fine.infonce_projection_mode == "shared"
        if fine.enable_bpr_loss or fine.enable_full_item_ce_loss or shared_infonce:
            required.update(
                {"recommendation_single_query_proj"} if fine.recommendation_projection_mode == "single"
                else {"recommendation_dual_query_proj", "recommendation_dual_item_proj"}
            )
        if fine.enable_infonce_loss and not shared_infonce:
            required.add("recommendation_infonce_proj")

    if getattr(model.config, "sasrec_gate", False):
        required.add("recommendation_sasrec_gate")

    if fine.replay_query_token and fine.train_step3_query_token:
        required.add("step3_query_token")
    targets = set(fine.lora_target)
    groups, trainable, unexpected = {}, [], []
    total = 0
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total += count
        if not parameter.requires_grad:
            continue
        short = name.removeprefix("base_model.model.")
        parts = short.split(".")
        group = None
        if "original_module" not in parts:
            for index, part in enumerate(parts):
                if part in {"lora_A", "lora_B"} and index > 0:
                    if short.startswith("model.layers.") and parts[index - 1] in targets:
                        group = "lora"
            if parts[0] in required and "modules_to_save" in parts:
                group = parts[0]
        if group not in required:
            unexpected.append(name)
            group = "unexpected"
        groups[group] = groups.get(group, 0) + count
        trainable.append(dict(name=name, shape=list(parameter.shape), numel=count, group=group))

    missing = sorted(required - groups.keys())
    count = sum(groups.values())
    report = dict(
        policy="qwen35_lora_comparison_v1", stage=stage,
        validated=bool(count) and not unexpected and not missing,
        total_params=total, trainable_params=count,
        trainable_ratio=count / total if total else 0,
        groups=groups, required_groups=sorted(required),
        unexpected_parameters=unexpected, missing_groups=missing, parameters=trainable,
    )
    if should_save:
        paths = {Path(output_dir) / "trainable_parameters.json"}
        if os.environ.get("MS35_TRAINABLE_AUDIT_PATH"):
            paths.add(Path(os.environ["MS35_TRAINABLE_AUDIT_PATH"]))
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(path)
    if not report["validated"]:
        raise RuntimeError(
            f"Trainable-parameter audit failed BEFORE training ({stage}): "
            f"unexpected={unexpected[:12]}, missing_groups={missing}, trainable_params={count}. "
            "Embedding/output layers and LightGCN must remain frozen; see trainable_parameters.json."
        )
    return report
