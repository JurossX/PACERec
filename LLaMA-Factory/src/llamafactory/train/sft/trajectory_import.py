"""Explicit reuse of immutable Stage1 tokens for a controlled CL/ECL comparison.

Producer code identity is retained verbatim; consumer code changes are recorded
separately, never disguised as a fresh generation by the modified model.
"""
import json
from pathlib import Path
import shutil

from .trajectory_store import TrajectoryStore, atomic_json, digest, identity_hash


def validate_consumer(source, current):
    old, new = source['fine'], current['fine']
    disable_cl = (old.get('enable_infonce_loss') is True and new.get('enable_infonce_loss') is False
                  and new.get('infonce_loss_weight') == 0
                  and new.get('contrastive_loss_mode', 'original') == 'original'
                  and old.get('infonce_projection_mode') == new.get('infonce_projection_mode') == 'separate')
    proof_key = 'cl_enabled_initialized_modules_sha256'
    injection_keys = ('enable_gnn_injection', 'enable_item_token_injection', 'enable_user_token_injection')
    retain_cl = (old.get('enable_infonce_loss') is True and new.get('enable_infonce_loss') is True
                 and old.get('infonce_loss_weight') == new.get('infonce_loss_weight')
                 and new.get('infonce_loss_weight', 0) > 0
                 and new.get('contrastive_loss_mode') == 'evidence_aware'
                 and old.get('infonce_projection_mode') == new.get('infonce_projection_mode') == 'separate')
    disable_injection = ((disable_cl or retain_cl) and old.get('train_lightgcn_encoder') is False
                         and new.get('train_lightgcn_encoder') is False
                         and all(old.get(k) is True and new.get(k) is False for k in injection_keys))
    cl_off_proof = 'full_injection_cl_initialized_modules_sha256'
    cl_on_proof = 'injection_enabled_initialized_modules_sha256'
    ablation_proof = cl_off_proof if disable_cl else cl_on_proof
    proof_keys = {proof_key, cl_off_proof, cl_on_proof, 'cf_replacement_proof'}
    strict_keys = (source.keys() | current.keys()) - {'source_sha256', 'fine'} - proof_keys
    replace_cf = new.get('cf_backend') == 'bert4rec' and old.get('cf_backend', 'lightgcn') in (None, 'lightgcn')
    study = bool(new.get('evidence_ranking_study', False))
    if study:
        if not (disable_cl and not disable_injection and not replace_cf
                and new.get('train_lightgcn_encoder') is False
                and all(new.get(k) is True for k in injection_keys)
                and new.get('generated_replay_trajectory_mode') == 'stage1_once'
                and new.get('recommendation_negative_sampling') in ('fixed_num','mixed_hard')):
            raise ValueError('Evidence ranking study requires frozen original CF, CL-off and full injection')
        strict_keys.difference_update({'seed','data_seed','initialized_modules_sha256','dataset_fingerprint'})
    elif replace_cf:
        proof = current.get('cf_replacement_proof', {})
        if (not disable_cl or disable_injection or old.get('train_lightgcn_encoder') is not False
                or new.get('train_lightgcn_encoder') is not False
                or not source.get('initialized_modules_sha256')
                or proof.get('producer_equivalent_modules_sha256') != source['initialized_modules_sha256']):
            raise ValueError('CF replacement initialization proof does not match producer weights')
        old_resources = dict(source.get('resources', {})); new_resources = dict(current.get('resources', {}))
        reference = old_resources.pop('LIGHTGCN_PRETRAIN_PATH', None)
        bundle = new_resources.pop('CF_EMBEDDINGS_PATH', None)
        if (not reference or reference != proof.get('reference_lightgcn_sha256') or not bundle
                or bundle != proof.get('bundle_sha256') or bundle != new.get('cf_embeddings_sha256')
                or old_resources != new_resources):
            raise ValueError('CF replacement resources do not match the pinned producer and consumer')
        strict_keys.difference_update({'initialized_modules_sha256', 'resources'})
    elif 'cf_replacement_proof' in current:
        raise ValueError('CF replacement proof requires an explicit BERT4Rec intervention')
    elif disable_injection or {cl_off_proof, cl_on_proof}.intersection(current):
        if (not disable_injection or proof_keys.intersection(current) != {ablation_proof}
                or not source.get('initialized_modules_sha256')
                or current.get(ablation_proof) != source['initialized_modules_sha256']):
            raise ValueError('No-injection initialization proof does not match producer weights')
        strict_keys.discard('initialized_modules_sha256')
    elif disable_cl and current.get(proof_key) == source.get('initialized_modules_sha256'):
        strict_keys.discard('initialized_modules_sha256')
    elif proof_key in current:
        raise ValueError('CL-off initialization proof does not match producer weights')
    changes = [k for k in strict_keys if source.get(k) != current.get(k)]
    allowed = {'contrastive_loss_mode', 'evidence_contrastive_interval', 'evidence_contrastive_scope',
               'generated_replay_trajectory_source', 'generated_replay_trajectory_source_sha256',
               # Eval-only interventions never affect Stage1 generated trajectories or Stage3 training.
               'recommendation_eval_evidence_intervention', 'recommendation_eval_evidence_seed'}
    study_keys={'evidence_ranking_study','enable_evidence_util_loss','evidence_util_loss_weight',
                'evidence_util_margin','hard_negative_topk','hard_negative_count'}
    if study:
        allowed.update(study_keys | {'recommendation_negative_sampling','gradient_monitor_steps'})
    elif not new.get('enable_evidence_util_loss') and new.get('recommendation_negative_sampling') != 'mixed_hard':
        allowed.update(k for k in study_keys if k not in old)
    if disable_cl:
        allowed.update({'enable_infonce_loss', 'infonce_loss_weight'})
    if replace_cf:
        allowed.update({'cf_backend', 'cf_embeddings_path', 'cf_embeddings_sha256'})
    if disable_injection:
        allowed.update(injection_keys)
        # This flag is new in the consumer. Its value must describe the same
        # all-off/all-on intervention as the legacy three switches.
        expected_interleave_tokens = all(new.get(k) is True for k in injection_keys)
        if new.get('enable_interleave_tokens', expected_interleave_tokens) is not expected_interleave_tokens:
            raise ValueError('enable_interleave_tokens does not match the legacy injection switches')
        allowed.add('enable_interleave_tokens')
        if new.get('collab_proj_learning_rate') is None:
            allowed.add('collab_proj_learning_rate')
    elif 'enable_interleave_tokens' in new:
        expected_interleave_tokens = all(new.get(k) is True for k in injection_keys)
        if new['enable_interleave_tokens'] is not expected_interleave_tokens:
            raise ValueError('enable_interleave_tokens does not match the legacy injection switches')
        allowed.add('enable_interleave_tokens')
    disable_bpr = (old.get('enable_bpr_loss') is True and new.get('enable_bpr_loss') is False
                   and new.get('bpr_loss_weight') == 0
                   and old.get('enable_full_item_ce_loss') is True and new.get('enable_full_item_ce_loss') is True
                   and new.get('enable_infonce_loss') is False and new.get('infonce_loss_weight') == 0
                   and new.get('contrastive_loss_mode', 'original') == 'original')
    if disable_bpr:
        allowed.update({'enable_bpr_loss', 'bpr_loss_weight'})
    changes += ['fine.' + k for k in old.keys() | new.keys()
                if k not in allowed and old.get(k) != new.get(k)]
    if changes:
        raise ValueError(f'External Stage1 trajectory inputs changed: {sorted(changes)}')
    audit = {
        'consumer_identity_sha256': identity_hash(current),
        'producer_identity_sha256': identity_hash(source),
        'changed_code': sorted(k for k in source['source_sha256'].keys() | current['source_sha256'].keys()
                               if source['source_sha256'].get(k) != current['source_sha256'].get(k)),
        'training_only_overrides': {k: {'producer': old.get(k), 'consumer': new.get(k)}
                                   for k in sorted(allowed) if old.get(k) != new.get(k)},
    }
    if study:
        audit['training_seed_override'] = {'producer':source.get('seed'),'consumer':current.get('seed')}
        audit['consumer_initialization_sha256'] = current['initialized_modules_sha256']
        audit['fixed_stage1_files'] = current['stage1_files']
        audit['dataset_fingerprint_change']={'producer':source.get('dataset_fingerprint'),'consumer':current.get('dataset_fingerprint'),'validation':'raw dataset files, tokenizer, data_args pinned; per-sample token prompt hash checked at replay lookup'}
    if replace_cf:
        audit['intervention'] = 'Fixed producer prose; frozen BERT4Rec replaces CF for injection, sampling scores and ranking; CL off'
        audit['cf_replacement_proof'] = current['cf_replacement_proof']
    if disable_injection:
        audit['intervention'] = 'fixed producer tokens; disable item/user graph payload replacement during replay'
        audit['producer_equivalent_initialization_sha256'] = current[ablation_proof]
        if retain_cl:
            audit['configured_contrastive_loss_mode'] = 'evidence_aware'
            audit['effective_contrastive_loss_mode'] = 'original'
            audit['contrastive_fallback_reason'] = 'No injected evidence; negative Evidence branch is skipped.'
    return audit


def import_source(source, destination, manifest_sha256, current):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError('Keep external trajectory source separate from experiment output')
    if digest(source / 'manifest.json') != manifest_sha256:
        raise ValueError('External trajectory manifest SHA256 mismatch')
    store = TrajectoryStore(source)
    audit = validate_consumer(store.manifest['identity'], current)
    audit.update(source=str(source), manifest_sha256=manifest_sha256)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'manifest.json').exists():
        return load_import(destination, manifest_sha256, current)
    for name in store.manifest['shards']:
        target = destination / name
        if target.exists() and digest(target) != store.manifest['shards'][name]:
            raise ValueError('Refusing to overwrite a different trajectory shard')
        if not target.exists():
            shutil.copyfile(source / name, target)
        if digest(target) != store.manifest['shards'][name]:
            raise ValueError('Trajectory copy failed integrity check')
    atomic_json(destination / 'source_import.json', audit)
    # Publish source manifest bytes unchanged, only after all shards are verified.
    temporary = destination / 'manifest.import.tmp'
    shutil.copyfile(source / 'manifest.json', temporary)
    temporary.replace(destination / 'manifest.json')
    return load_import(destination, manifest_sha256, current)


def load_import(directory, manifest_sha256, current):
    directory = Path(directory)
    if digest(directory / 'manifest.json') != manifest_sha256:
        raise ValueError('Imported trajectory manifest changed')
    store = TrajectoryStore(directory)
    expected = validate_consumer(store.manifest['identity'], current)
    audit = json.loads((directory / 'source_import.json').read_text())
    if any(audit.get(k) != v for k, v in expected.items()) or audit.get('manifest_sha256') != manifest_sha256:
        raise ValueError('Imported trajectory consumer identity changed; use a new run')
    return store
