"""Generate once from the unupdated Stage3 initializer, then replay tokens only."""
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import time
import hashlib

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from .trajectory_store import TrajectoryStore, atomic_json, digest, identity_hash, publish, read_batches


def initialized_modules_hash(model, include_frozen_infonce=False, include_frozen_collab=False,
                             cf_reference_state=None, ignore_sasrec_gate=False,
                             ignore_collab_layer_norm=False, legacy_collab_output_weight=None, ignore_replay_query=False,
                             legacy_override_tensors=None):
    """Base weights are covered by the Stage1 file hashes; audit all mutable modules plus CF."""
    h = hashlib.sha256()
    legacy_output_recorded = False

    def update(name, value):
        h.update(name.encode())
        h.update(str((value.shape, value.dtype)).encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

    for name, value in model.named_parameters():
        if ignore_replay_query and "step3_query_token" in name.split("."):
            continue
        if ignore_sasrec_gate and "recommendation_sasrec_gate" in name:
            continue
        if ignore_collab_layer_norm and "collab_proj" in name and ("layer_norm" in name or "in_norm" in name or "rms_gate" in name):
            continue
        include_infonce = (include_frozen_infonce and 'recommendation_infonce_proj' in name
                           and '.modules_to_save.' in name and '.original_module.' not in name)
        include_collab = (include_frozen_collab and 'collab_proj' in name
                          and '.modules_to_save.' in name and '.original_module.' not in name)
        if value.requires_grad or 'lightgcn_encoder' in name or include_infonce or include_collab:
            if cf_reference_state is not None and 'lightgcn_encoder' in name:
                key = next((key for key in cf_reference_state if name.endswith(key)), None)
                if key is None:
                    raise ValueError(f'Unexpected CF parameter in initialization proof: {name}')
                value = cf_reference_state[key].to(dtype=value.dtype)
            elif legacy_override_tensors is not None:
                short_name = name.removeprefix("base_model.model.").replace(".modules_to_save.default.", ".")
                if short_name in legacy_override_tensors:
                    value = legacy_override_tensors[short_name].to(dtype=value.dtype)
            update(name, value)
            if legacy_collab_output_weight is not None and "collab_proj" in name and name.endswith(".0.weight"):
                if legacy_output_recorded or legacy_collab_output_weight.shape != (value.shape[0], value.shape[0]):
                    raise ValueError("Cannot verify removed legacy projection against the trajectory producer")
                # Include the removed Stage1 tensor only when reconstructing the legacy producer hash.
                update(name.removesuffix("0.weight") + "2.weight", legacy_collab_output_weight.to(dtype=value.dtype))
                legacy_output_recorded = True
    if legacy_collab_output_weight is not None and not legacy_output_recorded:
        raise ValueError("No retained linear weight found in the trajectory initialization proof")
    return h.hexdigest()


def cache_identity(trainer, model_args):
    dataset = trainer.train_dataset
    base = getattr(dataset, 'dataset', dataset)
    fine = asdict(trainer.finetuning_args)
    for key in ('generated_replay_trajectory_dir', 'generated_replay_prepare_only'):
        fine.pop(key, None)
    model_path = Path(model_args.model_name_or_path).resolve()
    model_hashes = {p.name: digest(p) for p in sorted(model_path.iterdir())
                    if p.is_file() and (p.suffix in {'.json', '.safetensors', '.model', '.txt'})}
    source_root = Path(__file__).resolve().parents[2]
    resources = {}
    for key in ('GRAPH_ADJ_PATH', 'GRAPH_META_PATH', 'ITEM_TEXTS_PATH',
                'NEGATIVE_SAMPLING_TARGETS_PATH', 'LIGHTGCN_PRETRAIN_PATH'):
        value = os.environ.get(key)
        if value:
            resources[key] = digest(value)
    if fine.get('cf_embeddings_path'):
        resources['CF_EMBEDDINGS_PATH'] = digest(fine['cf_embeddings_path'])
    data = asdict(trainer.data_args)
    dataset_dir = Path(trainer.data_args.dataset_dir)
    dataset_info_path = dataset_dir / 'dataset_info.json'
    dataset_info = json.loads(dataset_info_path.read_text())
    dataset_files = {'dataset_info.json': digest(dataset_info_path)}
    for name in trainer.data_args.dataset:
        file_name = dataset_info[name]['file_name']
        dataset_files[file_name] = digest(dataset_dir / file_name)
    # Dataset-cache placement and preprocessing parallelism do not affect the examples.
    for key in ('overwrite_cache', 'preprocessing_num_workers', 'tokenized_path'):
        data.pop(key, None)
    result = {
        'sample_count': len(base), 'dataset_fingerprint': getattr(base, '_fingerprint', None),
        'data_args': data, 'dataset_files': dataset_files, 'stage1_files': model_hashes, 'resources': resources,
        'initialized_modules_sha256': initialized_modules_hash(trainer.model),
        'source_sha256': {str(p.relative_to(source_root)): digest(p)
                          for p in sorted(source_root.rglob('*.py'))},
        'fine': fine, 'seed': trainer.args.seed, 'data_seed': trainer.args.data_seed,
        'bf16': trainer.args.bf16, 'fp16': trainer.args.fp16,
        'world_size': trainer.accelerator.num_processes,
        'generation_kwargs': dict(trainer._generated_replay_cache_key([], 0, 0,
                                   trainer._get_generated_replay_generation_kwargs())[-1]),
        'tokenizer_vocab_sha256': identity_hash(trainer.processing_class.get_vocab()),
    }
    if getattr(trainer, '_trajectory_refresh_source', None) is not None:
        result['refresh_source'] = trainer._trajectory_refresh_source
    injection_off = all(fine.get(key) is False for key in
                        ('enable_gnn_injection', 'enable_item_token_injection', 'enable_user_token_injection'))
    if fine.get('generated_replay_trajectory_source') and fine.get('cf_backend') == 'bert4rec':
        from ...model.recommendation.cf_backend import load_bundle
        bundle = load_bundle(fine['cf_embeddings_path'], fine['cf_embeddings_sha256'])
        metadata = bundle['metadata']
        reference_path = metadata['reference_lightgcn_path']
        if digest(reference_path) != metadata['reference_lightgcn_sha256']:
            raise ValueError('Reference LightGCN changed during CF replacement')
        checkpoint = torch.load(reference_path, map_location='cpu', weights_only=True)
        reference = checkpoint.get('lightgcn_encoder_state_dict', checkpoint.get('model_state_dict', checkpoint))
        result['cf_replacement_proof'] = dict(
            producer_equivalent_modules_sha256=initialized_modules_hash(
                trainer.model, include_frozen_infonce=True, cf_reference_state=reference),
            reference_lightgcn_sha256=metadata['reference_lightgcn_sha256'],
            bundle_sha256=fine['cf_embeddings_sha256'])
    elif fine.get('generated_replay_trajectory_source') and not fine.get('enable_infonce_loss', False):
        # CL-off freezes its existing PEFT projection. Compare the original
        # producer's exact parameter set without unfreezing or changing weights.
        proof_key = ('full_injection_cl_initialized_modules_sha256' if injection_off
                     else 'cl_enabled_initialized_modules_sha256')
        result[proof_key] = initialized_modules_hash(
            trainer.model, include_frozen_infonce=True, include_frozen_collab=injection_off)
    elif fine.get('generated_replay_trajectory_source') and injection_off:
        # CL stays active; only collab_proj left the trainable parameter set.
        # Prove its frozen PEFT copy still has the producer's exact weights.
        result['injection_enabled_initialized_modules_sha256'] = initialized_modules_hash(
            trainer.model, include_frozen_collab=True)
    return result


def _barrier():
    if dist.is_initialized():
        dist.barrier()


def _verify_and_load_reusable_store(trainer, directory, identity):
    manifest_path = Path(directory) / 'manifest.json'
    if not manifest_path.exists():
        raise ValueError(f'Missing trajectory manifest at {manifest_path}')
    manifest = json.loads(manifest_path.read_text())
    stored = manifest['identity']
    for key in ('stage1_files', 'dataset_files', 'data_args', 'sample_count', 'seed', 'bf16', 'fp16', 'generation_kwargs'):
        if stored.get(key) != identity.get(key):
            raise ValueError(f'Trajectory reuse mismatch on {key}')
    stored_res = dict(stored.get('resources') or {})
    curr_res = dict(identity.get('resources') or {})
    curr_res.pop('CF_EMBEDDINGS_PATH', None)
    for key, val in curr_res.items():
        if stored_res.get(key) != val:
            raise ValueError(f'Trajectory reuse resource mismatch on {key}')
    expected_vocab_hash = identity['tokenizer_vocab_sha256']
    if getattr(trainer.finetuning_args, 'replay_query_token', False):
        vocab = dict(trainer.processing_class.get_vocab())
        vocab.pop('<|query_emb|>', None)
        expected_vocab_hash = identity_hash(vocab)
    if stored.get('tokenizer_vocab_sha256') != expected_vocab_hash:
        raise ValueError('Trajectory reuse tokenizer vocab mismatch')
    return TrajectoryStore(directory, stored)


def prepare_trajectories(trainer, model_args):
    fine = trainer.finetuning_args
    directory = Path(fine.generated_replay_trajectory_dir)
    directory.mkdir(parents=True, exist_ok=True)
    rank, world = trainer.accelerator.process_index, trainer.accelerator.num_processes
    identity = cache_identity(trainer, model_args)
    identity_digest = identity_hash(identity)
    if os.environ.get('ALLOW_PAIRED_ANCHOR_TRAJ_REUSE') == '1' and (directory / 'manifest.json').exists():
        _verify_and_load_reusable_store(trainer, directory, identity)
        print(f'TRAJECTORIES_READY rank={rank}: paired-anchor reuse verified', flush=True)
        return
    candidate_mode = getattr(fine, "prompt_candidate_pool_size", 0)
    candidate_off = candidate_mode and not fine.enable_gnn_injection
    shared = None
    if candidate_off:
        from .candidate_trajectory import checked_on_source, derive_batch
        shared = checked_on_source(trainer, identity)
    elif getattr(fine, 'generated_replay_trajectory_source', None):
        from .trajectory_import import import_source, load_import
        if rank == 0:
            import_source(fine.generated_replay_trajectory_source, directory,
                          fine.generated_replay_trajectory_source_sha256, identity)
        _barrier()
        load_import(directory, fine.generated_replay_trajectory_source_sha256, identity)
        print(f'TRAJECTORIES_READY rank={rank}: pinned external tokens verified; no generation', flush=True)
        return
    if (directory / 'manifest.json').exists():
        TrajectoryStore(directory, identity)
        print(f'TRAJECTORIES_READY rank={rank}: existing cache verified', flush=True)
        return
    lock = (directory / f'rank{rank}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        identity_file = directory / f'rank{rank}.identity.json'
        if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
            raise ValueError('Cannot resume trajectory generation after changing its inputs')
        atomic_json(identity_file, identity)
        shard = directory / f'rank{rank}.jsonl'
        completed = {batch['batch_index']: {'indices': [x['sample_index'] for x in batch['rows']],
                     'wall_seconds': batch['wall_seconds']} for _, batch in read_batches(shard, recover=True)}
        indices = list(range(rank, identity['sample_count'], world))
        batch_size = fine.per_device_generated_replay_batch_size
        chunks = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
        if set(completed) != set(range(len(completed))) or len(completed) > len(chunks):
            raise ValueError('Invalid partial generation batch sequence')
        for idx, batch in completed.items():
            if batch['indices'] != chunks[idx]:
                raise ValueError('Partial trajectory shard changed sample order')
        start = time.monotonic()
        previous_compute = sum(b.get('wall_seconds', 0) for b in completed.values())
        initial_hash = identity['initialized_modules_sha256']
        if getattr(trainer, 'optimizer', None) is not None or any(p.grad is not None for p in trainer.model.parameters()):
            raise RuntimeError('Pre-generation must occur before optimizer/backward initialization')
        with shard.open('ab') as stream:
            for batch_index in range(len(completed), len(chunks)):
                sample_indices = chunks[batch_index]
                features = [trainer.train_dataset[idx * trainer._num_negative_chunks] for idx in sample_indices]
                inputs = trainer._prepare_inputs(trainer.data_collator(features))
                started = time.monotonic()
                if shared is not None:
                    rows = derive_batch(shared, trainer, sample_indices, inputs)
                    statistics = {"generated_replay_generation_call_count": 0, "shared_on_rows": len(rows)}
                else:
                    if candidate_mode:
                        host = trainer._get_ranking_host_model()
                        host._candidate_prefill_audit = []
                        trainer._candidate_generated_rows = {}
                    with trainer.compute_loss_context_manager():
                        _, statistics = trainer._compute_generated_replay_training_loss(
                            trainer.model, inputs, prepare_only=True)
                    rows = []
                    for idx, payload, uid, target in zip(sample_indices, trainer._last_trajectory_examples,
                                                        inputs['user_id'].tolist(), inputs['target_item_id'].tolist()):
                        payload = {k: v for k, v in payload.items() if k != 'hidden_cache_key'}
                        rows.append({'sample_index': idx, 'user_id': uid, 'target_item_id': target,
                                     'prompt_sha256': identity_hash(payload['input_ids'][:payload['interleave_response_start_position']]),
                                     'payload': payload})
                    if candidate_mode:
                        from ...model.recommendation.prompt_candidates import parse_pool
                        by_pool = {tuple(a["candidate_item_ids"]): a for a in host._candidate_prefill_audit}
                        host._candidate_prefill_audit = None
                        for row in rows:
                            payload = row["payload"]
                            text = trainer.processing_class.decode(
                                payload["input_ids"][:payload["interleave_response_start_position"]],
                                skip_special_tokens=False, clean_up_tokenization_spaces=False)
                            pool, _, _ = parse_pool(text, candidate_mode, True)
                            audit = by_pool.get(tuple(pool))
                            if audit is None or len(audit["positions"]) != candidate_mode or payload["label_fallback"]:
                                raise RuntimeError(f"Missing true ON prefill or label fallback for row {row['sample_index']}")
                            row.update(candidate_item_ids=pool, candidate_payload_count=len(audit["positions"]),
                                       generated_response_ids=trainer._candidate_generated_rows[row["sample_index"]])
                torch.cuda.synchronize(trainer.args.device)
                batch = {'batch_index': batch_index, 'rows': rows, 'statistics': statistics,
                         'wall_seconds': time.monotonic() - started}
                stream.write((json.dumps(batch, separators=(',', ':')) + '\n').encode())
                stream.flush()
                os.fsync(stream.fileno())
                progress = {'rank': rank, 'completed_samples': min((batch_index + 1) * batch_size, len(indices)),
                            'total_samples': len(indices), 'completed_batches': batch_index + 1,
                            'compute_wall_seconds': previous_compute + time.monotonic() - start,
                            'statistics': statistics}
                atomic_json(directory / f'rank{rank}.progress.json', progress)
                print('TRAJECTORY_PROGRESS ' + json.dumps(progress), flush=True)
        if initialized_modules_hash(trainer.model) != initial_hash or any(p.grad is not None for p in trainer.model.parameters()):
            raise RuntimeError('Pre-generation modified model parameters or gradients')
        atomic_json(directory / f'rank{rank}.complete.json', {
            'identity_sha256': identity_digest, 'rank': rank, 'sample_count': len(indices),
            'compute_wall_seconds': previous_compute + time.monotonic() - start,
            'parameters_unchanged': True, 'optimizer_steps': 0})
    finally:
        lock.close()
    _barrier()
    if rank == 0:
        manifest = publish(directory, identity, world)
        print('TRAJECTORIES_READY ' + json.dumps({'samples': manifest['sample_count'],
              'statistics': manifest['statistics'], 'seconds': manifest['compute_wall_seconds']}), flush=True)
    _barrier()


class TrajectoryBindingCallback(TrainerCallback):
    def __init__(self, binding):
        self.binding = binding
        self.started = None

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        if args.should_save and self.started is not None:
            with (Path(args.output_dir) / 'epoch_timing.jsonl').open('a') as stream:
                stream.write(json.dumps({'epoch': state.epoch, 'global_step': state.global_step,
                                         'wall_seconds': time.monotonic() - self.started}) + '\n')
        return control

    def on_save(self, args, state, control, **kwargs):
        if args.should_save:
            atomic_json(Path(args.output_dir) / f'checkpoint-{state.global_step}' / 'trajectory_binding.json', self.binding)
        return control


def bind_trajectories(trainer, model_args):
    fine = trainer.finetuning_args
    if (os.environ.get('ALLOW_PAIRED_ANCHOR_TRAJ_REUSE') == '1'
            and not getattr(fine, 'generated_replay_trajectory_source', None)
            and (Path(fine.generated_replay_trajectory_dir) / 'manifest.json').exists()):
        store = _verify_and_load_reusable_store(
            trainer, Path(fine.generated_replay_trajectory_dir), cache_identity(trainer, model_args)
        )
    elif getattr(fine, 'generated_replay_trajectory_source', None) and not getattr(fine, 'prompt_candidate_pool_size', 0):
        from .trajectory_import import load_import
        store = load_import(fine.generated_replay_trajectory_dir,
                            fine.generated_replay_trajectory_source_sha256, cache_identity(trainer, model_args))
    else:
        identity = cache_identity(trainer, model_args)
        use_source_binding = bool(getattr(fine, "prompt_candidate_pool_size", 0)) or (
            fine.cf_backend in ("bert4rec", "sasrec") and bool(os.environ.get("RERANK50_SOURCE_BINDING"))
        )
        if use_source_binding:
            # Compare both complete code manifests to the pinned deployment;
            # every non-code identity field remains mandatory.
            with open(os.environ["RERANK50_SOURCE_BINDING"]) as f:
                code = json.load(f)
            if identity["source_sha256"] != code["consumer"]:
                raise ValueError("Unrecognized candidate training code")
            if fine.cf_backend in ("bert4rec", "sasrec"):
                from .rerank50_cf_tokens import bind_cf_tokens
                store = bind_cf_tokens(trainer, identity, code, initialized_modules_hash, model_args.model_name_or_path)
            else:
                identity["source_sha256"] = code["producer"]
                store = TrajectoryStore(fine.generated_replay_trajectory_dir, identity)
        else:
            store = TrajectoryStore(fine.generated_replay_trajectory_dir, identity)
    binding = {'manifest_sha256': store.manifest_sha256,
               'identity_sha256': store.manifest['identity_sha256'], 'sample_count': len(store.index)}
    if trainer.args.resume_from_checkpoint:
        saved = Path(trainer.args.resume_from_checkpoint) / 'trajectory_binding.json'
        if not saved.exists():
            raise ValueError('Checkpoint is not bound to this exact trajectory cache')
        previous = json.loads(saved.read_text())
        if previous != binding:
            from .trajectory_refresh import validate_transition
            validate_transition(trainer.args.resume_from_checkpoint, previous, store.manifest,
                                getattr(trainer, '_trajectory_refresh_source', None))
        if getattr(fine, "prompt_candidate_pool_size", 0):
            log = Path(trainer.args.output_dir) / "train_step_loss_log.jsonl"
            if log.is_file():
                step = json.loads(saved.with_name("trainer_state.json").read_text())["global_step"]
                with log.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row["optimizer_step"] < step:
                            trainer._train_step_report_index = row["train_step"]
    trainer._trajectory_store = store
    trainer.add_callback(TrajectoryBindingCallback(binding))
    if trainer.args.should_save:
        atomic_json(Path(trainer.args.output_dir) / 'trajectory_binding.json', binding)
    print(f'STATIC_REPLAY_BOUND rank={trainer.accelerator.process_index} samples={len(store.index)} '
          f'manifest={store.manifest_sha256}', flush=True)
