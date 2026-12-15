"""Explicit, portable CF initialization; historical tensor names remain compatible."""
import hashlib
import json
from pathlib import Path

import torch


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_bundle(path, expected_sha256, backend="bert4rec"):
    if not expected_sha256 or file_sha256(path) != expected_sha256:
        raise ValueError('CF embedding bundle SHA256 mismatch')
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle.get('backend') != backend or bundle.get('schema_version') != 1:
        raise ValueError('Unsupported CF embedding bundle')
    tables = bundle['state_dict']
    for name, size in [('user', bundle['num_users']), ('item', bundle['num_items'])]:
        value = tables[f'embedding_{name}.weight']
        if value.shape != (size, 128) or not torch.isfinite(value).all() or not value.norm(dim=1).gt(0).all():
            raise ValueError(f'Invalid CF {name} embeddings')
    return bundle


def configure_cf(config, fine, model_args):
    """Resolve adapter metadata before constructing the base model for export."""
    saved_backend = getattr(config, 'cf_backend', 'lightgcn')
    if saved_backend in ('bert4rec', 'sasrec') and fine.cf_backend not in (None, saved_backend):
        raise ValueError('Cannot reinterpret saved frozen tables as another CF backend')
    metadata = None
    for adapter in model_args.adapter_name_or_path or []:
        path = Path(adapter) / 'cf_config.json'
        if path.is_file():
            saved = json.loads(path.read_text())
            if metadata is not None and metadata != saved:
                raise ValueError('Adapters use different CF models')
            metadata = saved
    if metadata is not None:
        if fine.cf_backend is not None and fine.cf_backend != metadata['cf_backend']:
            raise ValueError('Configured CF backend disagrees with saved adapter')
        config.cf_backend = metadata['cf_backend']
        config.cf_metadata = metadata['cf_metadata']
    elif fine.cf_backend is not None:
        config.cf_backend = fine.cf_backend
    else:
        config.cf_backend = getattr(config, 'cf_backend', 'lightgcn')
    if config.cf_backend not in ('lightgcn', 'bert4rec', 'sasrec'):
        raise ValueError('Unsupported saved CF backend')
    if config.cf_backend == 'sasrec':
        saved = getattr(config, 'cf_metadata', None) or {}
        if fine.cf_embeddings_path:
            if saved.get('bundle_sha256', fine.cf_embeddings_sha256) != fine.cf_embeddings_sha256:
                raise ValueError('SASRec bundle disagrees with saved checkpoint')
            config.cf_metadata = dict(saved, bundle_path=str(Path(fine.cf_embeddings_path).resolve()),
                                      bundle_sha256=fine.cf_embeddings_sha256)
        if not getattr(config, 'cf_metadata', None) or not config.cf_metadata.get('bundle_path'):
            raise ValueError('SASRec requires the event-state bundle')
        saved_mode = (metadata or {}).get('sasrec_evidence_mode', getattr(config, 'sasrec_evidence_mode', None))
        requested_mode = getattr(fine, 'sasrec_evidence_mode', None)
        if (metadata is not None or saved_backend == 'sasrec') and requested_mode and saved_mode != requested_mode:
            raise ValueError('SASRec Evidence mode disagrees with the saved model')
        config.sasrec_evidence_mode = requested_mode or saved_mode or 'sequence'
        saved_gate = bool((metadata or {}).get('sasrec_gate', getattr(config, 'sasrec_gate', False)))
        requested_gate = getattr(fine, 'sasrec_gate', None)
        if (metadata is not None or saved_backend == 'sasrec') and requested_gate not in (None, saved_gate):
            raise ValueError('SASRec gate disagrees with the saved model')
        config.sasrec_gate = saved_gate if requested_gate is None else requested_gate
        if config.sasrec_gate and config.sasrec_evidence_mode != 'sequence':
            raise ValueError('SASRec gate requires the sequence evidence mode')
        if fine.enable_recommendation_train and (
            fine.train_lightgcn_encoder or fine.enable_infonce_loss or fine.infonce_loss_weight != 0
        ):
            raise ValueError('SASRec requires frozen CF and CL off')
        return
    if fine.cf_embeddings_path:
        if config.cf_backend != 'bert4rec' or metadata is not None or model_args.adapter_name_or_path:
            raise ValueError('External CF initialization is only allowed for a new BERT4Rec run')
        bundle = load_bundle(fine.cf_embeddings_path, fine.cf_embeddings_sha256)
        config.cf_metadata = dict(bundle['metadata'], bundle_sha256=fine.cf_embeddings_sha256,
                                  num_users=bundle['num_users'], num_items=bundle['num_items'], dim=128)
    if config.cf_backend == 'bert4rec' and not getattr(config, 'cf_metadata', None):
        raise ValueError('BERT4Rec requires an explicit bundle or saved CF metadata')
    if config.cf_backend == 'bert4rec' and fine.enable_recommendation_train:
        if fine.train_lightgcn_encoder or fine.enable_infonce_loss or fine.infonce_loss_weight != 0:
            raise ValueError('BERT4Rec training requires frozen CF tables and CL off')


def initialize_cf(model, fine, is_trainable):
    if getattr(getattr(model, 'config', None), 'cf_backend', 'lightgcn') == 'sasrec':
        from .sasrec_evidence import SASRecEvidence

        options = model.config.cf_metadata
        bundle = load_bundle(options['bundle_path'], options['bundle_sha256'], backend='sasrec')
        if hasattr(model, 'get_base_model'):
            base = model.get_base_model()
        else:
            base = model
        install_sasrec(base, bundle, SASRecEvidence(bundle), model.config.sasrec_evidence_mode)
        if is_trainable and fine.cf_embeddings_path and model.config.sasrec_gate:
            gate = base.recommendation_sasrec_gate
            modules = [gate.original_module, *gate.modules_to_save.values()] if hasattr(gate, 'original_module') else [gate]
            for module in modules:
                module.reset_parameters()
        return
    if not fine.cf_embeddings_path:
        return
    if not is_trainable:
        raise ValueError('Evaluation/export must load saved CF weights, not external initialization')
    bundle = load_bundle(fine.cf_embeddings_path, fine.cf_embeddings_sha256)
    _install_tables(model, bundle)


def install_sasrec(model, bundle, provider, mode):
    if mode not in ('table', 'sequence', 'own_state'):
        raise ValueError('Unsupported SASRec Evidence mode')
    if model.cf_backend == 'lightgcn':
        from .qwen3_5 import FrozenCFEncoder

        encoder = model.lightgcn_encoder
        model.lightgcn_encoder = FrozenCFEncoder(model.num_users, model.num_items, model.lightgcn_dim,
                                                 model.lightgcn_layers).to(encoder.embedding_item.weight.device)
    _install_tables(model, bundle)
    model.cf_backend = 'sasrec'
    model.config.cf_backend = 'sasrec'
    model.config.sasrec_evidence_mode = mode
    model.sasrec_evidence = provider


def _install_tables(model, bundle):
    if (model.num_users, model.num_items) != (bundle['num_users'], bundle['num_items']):
        raise ValueError('CF user/item IDs do not match this graph/catalog')
    encoder = model.lightgcn_encoder
    modules = []
    if hasattr(encoder, 'original_module'):
        modules.append(encoder.original_module)
        modules.extend(encoder.modules_to_save.values())
    else:
        modules.append(encoder)
    for module in modules:
        # The reference CF loader preserves both PEFT copies in fp32, including
        # original_module. Avoid a silent BF16 round trip in this frozen table.
        module.to(dtype=torch.float32)
        module.load_state_dict(bundle['state_dict'], strict=True)
        module.requires_grad_(False)
    model._frozen_lightgcn_cache = None
    model._recommendation_item_table_cache = None


def save_cf_config(model, output_dir):
    config = model.config
    if getattr(config, 'cf_backend', 'lightgcn') == 'bert4rec':
        path = Path(output_dir) / 'cf_config.json'
        path.write_text(json.dumps(dict(cf_backend=config.cf_backend, cf_metadata=config.cf_metadata), indent=2)+'\n')
    elif getattr(config, 'cf_backend', 'lightgcn') == 'sasrec':
        path = Path(output_dir) / 'cf_config.json'
        path.write_text(json.dumps(dict(cf_backend=config.cf_backend, cf_metadata=config.cf_metadata,
                                        sasrec_evidence_mode=config.sasrec_evidence_mode, sasrec_gate=config.sasrec_gate), indent=2)+'\n')
