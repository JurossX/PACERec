"""Prepare wrapper-free training inputs from the same ON-generated reasoning text."""
from pathlib import Path

from ...model.recommendation.prompt_candidates import WRAPPER, parse_pool
from .trajectory_store import TrajectoryStore, digest, identity_hash
from .wrapper_ablation import strip_response_wrappers


def off_prompt(text):
    return strip_response_wrappers(text.replace(" " + WRAPPER + "\n", "\n"))


def checked_on_source(trainer, identity):
    fine = trainer.finetuning_args
    src = Path(fine.generated_replay_trajectory_source).resolve()
    if digest(src / "manifest.json") != fine.generated_replay_trajectory_source_sha256:
        raise ValueError("Shared candidate trajectory source digest mismatch")
    store = TrajectoryStore(src)
    producer = store.manifest["identity"]
    for k in ("stage1_files", "resources", "tokenizer_vocab_sha256", "seed", "sample_count", "world_size"):
        if identity[k] != producer[k]:
            raise ValueError("ON/OFF replay identity mismatch: " + k)
    keys = ("enable_gnn_injection", "enable_interleave_tokens", "enable_item_token_injection",
            "enable_user_token_injection")
    if (not all(producer["fine"].get(k) is True and identity["fine"].get(k) is False for k in keys)
            or producer["fine"].get("prompt_candidate_pool_size") != fine.prompt_candidate_pool_size
            or identity["fine"]["train_lightgcn_encoder"]
            or producer["fine"].get("generated_replay_trajectory_source")):
        raise ValueError("Expected fresh ON generation and a completely disabled OFF consumer")
    if any(p.requires_grad for name, p in trainer.model.named_parameters() if "collab_proj" in name):
        raise RuntimeError("OFF collab_proj must be frozen")
    return store


def derive_batch(store, trainer, indices, inputs):
    host = trainer._get_ranking_host_model()
    tokenizer = trainer.processing_class
    prompts = trainer._extract_training_prompt_token_ids(
        inputs["input_ids"], inputs.get("attention_mask"), inputs.get("recommendation_query_labels", inputs["labels"]))
    rows = []
    for idx, prompt, uid, target in zip(indices, prompts, inputs["user_id"].tolist(),
                                         inputs["target_item_id"].tolist(), strict=True):
        name, offset, pos = store.index[idx]
        key = (name, offset)
        if key not in store._batches:
            # Use lookup for checksum, sample identity and the normal shard read cache.
            import json
            with (store.directory / name).open("rb") as f:
                f.seek(offset)
                batch = json.loads(f.readline())
        else:
            batch = store._batches[key]
        row = batch["rows"][pos]
        on = row["payload"]
        start = on["interleave_response_start_position"]
        on = store.lookup(idx, on["input_ids"][:start], uid, target)
        def decode(ids):
            return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        on_prompt = decode(on["input_ids"][:start])
        text = decode(prompt)
        pool, _, _ = parse_pool(text, trainer.finetuning_args.prompt_candidate_pool_size, False)
        if off_prompt(on_prompt) != text or pool != row["candidate_item_ids"] or on["label_fallback"]:
            raise ValueError(f"OFF prompt, candidate order or provenance differs for row {idx}")
        raw = row["generated_response_ids"]
        reason = on["failure_reason"]
        if reason:
            clean = strip_response_wrappers(decode(raw))
            clean_ids = tokenizer.encode(clean, add_special_tokens=False)
            query = -1
        else:
            # ON replay normalizes entity markup after generation. Strip that exact training
            # response so ON and OFF see identical prose even for noncanonical raw markup.
            clean_ids, relative_query, error = trainer._prepare_response_for_full_replay(
                host, on["input_ids"][start:])
            if error or relative_query is None:
                raise ValueError(f"Lost shared query for row {idx}: {error}")
            query = len(prompt) + relative_query
            on_body = decode(on["input_ids"][start:]).replace("<|align_pad|>", "")
            if decode(clean_ids) != strip_response_wrappers(on_body):
                raise ValueError(f"OFF reasoning text changed for row {idx}")
        if strip_response_wrappers(decode(clean_ids)) != decode(clean_ids):
            raise ValueError(f"Unremoved response wrapper in row {idx}")
        rows.append(dict(sample_index=idx, user_id=uid, target_item_id=target,
                         prompt_sha256=identity_hash(prompt), candidate_item_ids=pool,
                         shared_on_raw_sha256=identity_hash(raw), candidate_payload_count=0,
                         payload=dict(input_ids=prompt + clean_ids, query_position=query, failure_reason=reason,
                                      interleave_response_start_position=len(prompt), label_fallback=False)))
    return rows
