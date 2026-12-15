"""Read original candidate tokens unchanged, proving the sole CF substitution."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

from ...model.recommendation.cf_backend import load_bundle
from .trajectory_store import TrajectoryStore, atomic_json, digest, identity_hash


def bind_cf_tokens(trainer, current, code, hash_modules, model_path):
    fine = trainer.finetuning_args
    arm = "on" if fine.enable_interleave_tokens else "off"
    store = TrajectoryStore(fine.generated_replay_trajectory_dir)
    source = store.manifest["identity"]
    if (store.manifest_sha256 != code["tokens"][arm] or source["source_sha256"] != code["producer"]
            or current["source_sha256"] != code["consumer"]):
        raise ValueError("Unrecognized token archive or producer/consumer source")
    f = current["fine"]
    for key in ("enable_gnn_injection", "enable_item_token_injection","enable_user_token_injection"):
        if f[key] != (arm=="on"):
            raise ValueError("Invalid injection setting: "+key)
    backend = f["cf_backend"]
    if backend not in ("bert4rec", "sasrec") or f["train_lightgcn_encoder"] or f["enable_infonce_loss"]:
        raise ValueError("Expected frozen external CF with CL off")
    bundle = load_bundle(f["cf_embeddings_path"], code["bundle_sha256"], backend=backend)
    reference = code["reference_lightgcn"] if backend == "sasrec" else bundle["metadata"]
    ref_path = Path(reference["reference_lightgcn_path"])
    ref_sha = digest(ref_path)
    if ref_sha != reference["reference_lightgcn_sha256"]:
        raise ValueError("Reference graph table changed")
    ref = torch.load(ref_path,map_location="cpu",weights_only=True)["lightgcn_encoder_state_dict"]
    actual_cf = dict()
    for name, value in trainer.model.named_parameters():
        if "lightgcn_encoder" in name:
            key = next(k for k in ref if name.endswith(k))
            if value.requires_grad or not torch.equal(value.detach().cpu(),bundle["state_dict"][key]):
                raise ValueError("Wrong or trainable CF table: "+name)
            actual_cf[name] = list(value.shape)
    if not actual_cf or not all(any(n.endswith(k) for n in actual_cf) for k in ref):
        raise ValueError("Incomplete BERT4Rec tables")

    # Compare each field with the actual producer. Replace only the deliberate CF
    # intervention in the comparison copy; preserve both raw identities in the audit.
    fullrank_mode = not f.get("prompt_candidate_pool_size", 0)
    comparable=dict(current)
    comparable["fine"]=dict(f)
    for key in ("cf_backend","cf_embeddings_path","cf_embeddings_sha256"):
        if key in source["fine"]:
            comparable["fine"][key]=source["fine"][key]
        else:
            comparable["fine"].pop(key, None)
    if backend == "sasrec":
        comparable["fine"].pop("sasrec_evidence_mode", None)
        comparable["fine"].pop("sasrec_gate", None)
        comparable["fine"].pop("collab_warmstart_path", None)
        if f.get("collab_proj_arch") in ("ln_rms", "linear_ln", "linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated"):
            comparable["fine"]["collab_proj_arch"] = source["fine"].get("collab_proj_arch", "legacy")
        if f.get("collab_proj_arch") in ("linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated"):
            comparable["fine"]["collab_proj_learning_rate"] = source["fine"].get("collab_proj_learning_rate")
        if f["sasrec_gate"]:
            saved_modules = comparable["fine"]["additional_target"]
            if isinstance(saved_modules, list):
                comparable["fine"]["additional_target"] = [n for n in saved_modules if n != "recommendation_sasrec_gate"]
            else:
                comparable["fine"]["additional_target"] = ",".join(
                    n for n in saved_modules.split(",") if n != "recommendation_sasrec_gate")
    if fullrank_mode:
        # Full-rank Stage1 archive was produced with CL enabled and full injection.
        # Validate consumer-only new flags remain at inert defaults before aligning.
        if source["fine"].get("enable_infonce_loss") is True and f.get("enable_infonce_loss") is False and f.get("infonce_loss_weight") == 0:
            comparable["fine"]["enable_infonce_loss"] = True
            comparable["fine"]["infonce_loss_weight"] = source["fine"]["infonce_loss_weight"]
        if arm == "off":
            for k in ("enable_gnn_injection", "enable_item_token_injection", "enable_user_token_injection"):
                comparable["fine"][k] = source["fine"][k]
            if f.get("collab_proj_learning_rate") is None:
                comparable["fine"]["collab_proj_learning_rate"] = source["fine"].get("collab_proj_learning_rate")
        inert_new_keys = {
            "prompt_candidate_pool_size": (0, None),
            "enable_evidence_util_loss": (False, None),
            "evidence_ranking_study": (False, None),
            "contrastive_loss_mode": ("original", None),
            "generated_replay_refresh_checkpoint": (None,),
            "generated_replay_trajectory_source": (None,),
            "generated_replay_trajectory_source_sha256": (None,),
            "hard_negative_count": (0, 7, None),
            "hard_negative_topk": (0, 100, None),
            "recommendation_eval_evidence_intervention": ("correct", None),
            "recommendation_eval_evidence_seed": (42, None),
            "evidence_contrastive_interval": (1, None),
            "evidence_contrastive_scope": ("item_and_user", None),
            "evidence_util_loss_weight": (0.0, 0.005, 0.05, 0.1, None),
            "evidence_util_margin": (0.0, 0.01, 0.05, 0.1, 0.2, None),
            "enable_interleave_tokens": (arm == "on",),
        }
        for k, allowed_vals in inert_new_keys.items():
            if k not in source["fine"] and k in comparable["fine"]:
                if comparable["fine"][k] not in allowed_vals:
                    raise ValueError(f"Unexpected non-default consumer flag {k}={comparable['fine'][k]!r}")
                comparable["fine"].pop(k)
    dedicated_query = comparable["fine"].pop("replay_query_token", False)
    if dedicated_query:
        from ...model.recommendation.query_readout import QUERY_TOKEN, query_token_id
        if backend != "sasrec" or not f["train_step3_query_token"]:
            raise ValueError("This archive binding only supports a trainable dedicated SASRec replay query")
        comparable["fine"]["train_step3_query_token"] = source["fine"]["train_step3_query_token"]
        saved = comparable["fine"]["additional_target"]
        if isinstance(saved, list):
            comparable["fine"]["additional_target"] = [n for n in saved if n != "step3_query_token"]
        else:
            comparable["fine"]["additional_target"] = ",".join(n for n in saved.split(",") if n != "step3_query_token")
        tokenizer = trainer.processing_class
        query_token_id(tokenizer)
        vocab = tokenizer.get_vocab()
        del vocab[QUERY_TOKEN]
        comparable["tokenizer_vocab_sha256"] = identity_hash(vocab)
        if fullrank_mode and comparable.get("dataset_files") == source.get("dataset_files") and comparable.get("data_args") == source.get("data_args"):
            # Adding <|query_emb|> changes HF datasets map fingerprint; raw files, data_args,
            # vocab (minus <|query_emb|>), and per-sample prompt_sha256 remain strictly pinned.
            comparable["dataset_fingerprint"] = source["dataset_fingerprint"]
    resources=dict(current["resources"])
    if (resources.pop("CF_EMBEDDINGS_PATH")!=code["bundle_sha256"]
            or f["cf_embeddings_sha256"]!=code["bundle_sha256"] or "LIGHTGCN_PRETRAIN_PATH" in resources):
        raise ValueError("Wrong consumer CF inputs")
    resources["LIGHTGCN_PRETRAIN_PATH"]=ref_sha
    comparable["resources"]=resources
    comparable["source_sha256"]=code["producer"]
    arch = f.get("collab_proj_arch")
    ignore_ln = backend == "sasrec" and arch in ("ln_rms", "linear_ln", "linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated")
    legacy_output = None
    legacy_overrides = None
    if backend == "sasrec" and arch == "linear_ln":
        if current["stage1_files"] != source["stage1_files"]:
            raise ValueError("Linear+LayerNorm requires the original trajectory producer's Stage1 files")
        with safe_open(Path(model_path) / "model.safetensors", framework="pt", device="cpu") as weights:
            legacy_output = weights.get_tensor("collab_proj.2.weight")
    elif backend == "sasrec" and arch in ("linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated"):
        if current["stage1_files"] != source["stage1_files"]:
            raise ValueError(f"{arch} requires the original trajectory producer's Stage1 files")
        with safe_open(Path(model_path) / "model.safetensors", framework="pt", device="cpu") as weights:
            legacy_output = weights.get_tensor("collab_proj.2.weight")
            legacy_overrides = {
                "collab_proj.0.weight": weights.get_tensor("collab_proj.0.weight"),
            }
            if f.get("collab_warmstart_path"):
                for k in (
                    "recommendation_single_query_proj.0.weight",
                    "recommendation_single_query_proj.layer_norm.weight",
                    "recommendation_single_query_proj.layer_norm.bias",
                    "recommendation_single_query_proj.2.weight",
                ):
                    legacy_overrides[k] = weights.get_tensor(k)
    producer_has_cl = bool(source["fine"].get("enable_infonce_loss", False))
    producer_has_collab = bool(source["fine"].get("enable_gnn_injection", False))
    comparable["initialized_modules_sha256"]=hash_modules(
        trainer.model,
        include_frozen_infonce=(producer_has_cl and not f.get("enable_infonce_loss", False)),
        include_frozen_collab=(producer_has_collab and arm == "off"),
        cf_reference_state=ref, ignore_sasrec_gate=backend=="sasrec",
        ignore_collab_layer_norm=ignore_ln, legacy_collab_output_weight=legacy_output, ignore_replay_query=dedicated_query,
        legacy_override_tensors=legacy_overrides)
    if arm=="off":
        comparable.pop("cf_replacement_proof", None)
        if "full_injection_cl_initialized_modules_sha256" in source:
            comparable["full_injection_cl_initialized_modules_sha256"]=hash_modules(
                trainer.model, include_frozen_infonce=True, include_frozen_collab=True,
                cf_reference_state=ref, ignore_sasrec_gate=backend=="sasrec",
                ignore_collab_layer_norm=ignore_ln, legacy_collab_output_weight=legacy_output, ignore_replay_query=dedicated_query,
                legacy_override_tensors=legacy_overrides)
    differences=[k for k in comparable.keys()|source.keys() if comparable.get(k)!=source.get(k)]
    if differences:
        changed_fine = sorted(key for key in comparable["fine"].keys() | source["fine"].keys()
                              if comparable["fine"].get(key) != source["fine"].get(key))
        raise ValueError(f"Non-CF replay identity differences: {differences}; fine keys: {changed_fine}")
    folder=Path(trainer.args.output_dir).parent/"loading_reports"
    folder.mkdir(exist_ok=True,parents=True)
    atomic_json(folder/f"cf_replay_rank{trainer.accelerator.process_index}.json",{
        "arm":arm,"backend":backend,"bundle_sha256":code["bundle_sha256"],
        "reused_manifest_sha256":store.manifest_sha256,"rows":len(store.index),
        "consumer_identity":current,"producer_identity_sha256":identity_hash(source),
        "matched_non_cf_initialization":True,"frozen_tensor_shapes":actual_cf,
        "projection_change": arch if ignore_ln else None,
        "dedicated_query": dedicated_query,
        "producer_hash_only_tensor": "collab_proj.2.weight" if legacy_output is not None else None,
        "token_archive_generated_by":"original LightGCN Stage1","replay_preparation_generate_calls":0})
    return store
