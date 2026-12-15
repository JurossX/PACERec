"""Explicit checkpoint -> trajectory version transition, with full resume auditing."""
import json
import math
from pathlib import Path

import torch
from transformers import TrainerCallback

from .trajectory_store import atomic_json, digest


def checkpoint_identity(checkpoint, world_size):
    checkpoint = Path(checkpoint).resolve()
    names = ['adapter_config.json', 'adapter_model.safetensors', 'trainer_state.json',
             'optimizer.pt', 'scheduler.pt', 'trajectory_binding.json']
    names += ['rng_state.pth'] if world_size == 1 else [f'rng_state_{r}.pth' for r in range(world_size)]
    hashes = {name: digest(checkpoint / name) for name in names}
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    epoch, step = float(state['epoch']), int(state['global_step'])
    if (epoch < 1 or not math.isclose(epoch, round(epoch), abs_tol=1e-6)
            or checkpoint.name != f'checkpoint-{step}' or step <= 0):
        raise ValueError('Trajectory refresh requires a complete epoch checkpoint')
    return {'checkpoint': str(checkpoint), 'files_sha256': hashes, 'epoch': round(epoch),
            'global_step': step, 'max_steps': state['max_steps'],
            'parent_binding': json.loads((checkpoint / 'trajectory_binding.json').read_text())}


def assert_state_equal(actual, expected, label):
    if torch.is_tensor(expected):
        if not torch.is_tensor(actual) or actual.dtype != expected.dtype or not torch.equal(actual.cpu(), expected.cpu()):
            raise ValueError(f'Restored state differs: {label}')
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f'Restored state keys differ: {label}')
        for key in expected:
            assert_state_equal(actual[key], expected[key], f'{label}.{key}')
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise ValueError(f'Restored state length differs: {label}')
        for i, value in enumerate(expected):
            assert_state_equal(actual[i], value, f'{label}[{i}]')
    elif actual != expected:
        raise ValueError(f'Restored state differs: {label}: {actual!r} != {expected!r}')


def verify_adapter_weights(model, checkpoint):
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    saved = load_file(str(Path(checkpoint) / 'adapter_model.safetensors'))
    actual = get_peft_model_state_dict(model)
    assert_state_equal(actual, saved, 'adapter_and_saved_modules')
    return len(saved)


class ResumeAuditCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, model=None, optimizer=None, lr_scheduler=None, **kwargs):
        source = Path(args.resume_from_checkpoint)
        saved = json.loads((source / 'trainer_state.json').read_text())
        if state.global_step != saved['global_step'] or state.max_steps != saved['max_steps']:
            raise ValueError('Resume changed global step or total training budget')
        tensors = verify_adapter_weights(model, source)
        assert_state_equal(optimizer.state_dict(), torch.load(source / 'optimizer.pt', map_location='cpu', weights_only=True), 'optimizer')
        assert_state_equal(lr_scheduler.state_dict(), torch.load(source / 'scheduler.pt', map_location='cpu', weights_only=True), 'scheduler')
        report = {'passed': True, 'checkpoint': str(source), 'global_step': state.global_step,
                  'max_steps': state.max_steps, 'num_train_epochs': args.num_train_epochs,
                  'adapter_tensors_equal': tensors, 'optimizer_equal': True, 'scheduler_equal': True,
                  'learning_rates': [group['lr'] for group in optimizer.param_groups],
                  'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}
        rank = self.trainer.accelerator.process_index
        atomic_json(Path(args.output_dir) / f'resume_audit_rank{rank}.json', report)
        print('REFRESH_RESUME_AUDIT ' + json.dumps(report), flush=True)
        return control


def load_refresh_checkpoint(trainer):
    fine = trainer.finetuning_args
    identity = checkpoint_identity(fine.generated_replay_refresh_checkpoint, trainer.accelerator.num_processes)
    if trainer.args.ignore_data_skip or trainer.args.max_steps > 0:
        raise ValueError('Refresh must retain the original epoch/data/scheduler budget')
    if float(trainer.args.num_train_epochs) <= identity['epoch']:
        raise ValueError('No remaining epochs after trajectory refresh')
    if not fine.generated_replay_prepare_only and not trainer.args.resume_from_checkpoint:
        raise ValueError('Checkpoint trajectories require a full training resume')
    trainable = {name: p.requires_grad for name, p in trainer.model.named_parameters()}
    trainer._load_from_checkpoint(identity['checkpoint'])
    if {name: p.requires_grad for name, p in trainer.model.named_parameters()} != trainable:
        raise ValueError('Loading refresh weights changed parameter freezing')
    tensors = verify_adapter_weights(trainer.model, identity['checkpoint'])
    trainer._trajectory_refresh_source = identity
    # Preparation is a separate no-optimizer process. Trainer.train will restore
    # the complete state again (possibly a newer checkpoint) when training starts.
    trainer.state.global_step = identity['global_step']
    trainer.state.epoch = identity['epoch']
    trainer.state.max_steps = identity['max_steps']
    if not fine.generated_replay_prepare_only:
        trainer.add_callback(ResumeAuditCallback(trainer))
    print('REFRESH_WEIGHTS_VERIFIED ' + json.dumps({'checkpoint': identity['checkpoint'],
          'epoch': identity['epoch'], 'tensors_equal': tensors}), flush=True)


def validate_transition(resume, previous_binding, manifest, source):
    if (source is None or Path(resume).resolve() != Path(source['checkpoint'])
            or previous_binding != source['parent_binding']
            or manifest['identity'].get('refresh_source') != source):
        raise ValueError('Checkpoint is not bound to this exact trajectory cache or approved refresh source')
    print(f'TRAJECTORY_VERSION_TRANSITION at_step={source["global_step"]} '
          f'after_epoch={source["epoch"]}', flush=True)


def audit_restored_rng(trainer, checkpoint):
    import random
    import numpy as np
    from transformers.trainer import safe_globals
    rank, world = trainer.accelerator.process_index, trainer.accelerator.num_processes
    path = Path(checkpoint) / (f'rng_state_{rank}.pth' if world > 1 else 'rng_state.pth')
    with safe_globals():
        saved = torch.load(path, map_location='cpu', weights_only=True)
    numpy_state = np.random.get_state()
    if (random.getstate() != saved['python'] or numpy_state[0] != saved['numpy'][0]
            or not np.array_equal(numpy_state[1], saved['numpy'][1])
            or numpy_state[2:] != saved['numpy'][2:]):
        raise ValueError('Restored Python/NumPy RNG differs')
    assert_state_equal(torch.random.get_rng_state(), saved['cpu'], 'cpu_rng')
    assert_state_equal(torch.cuda.get_rng_state_all() if world > 1 else torch.cuda.get_rng_state(), saved['cuda'], 'cuda_rng')
    report_path = Path(trainer.args.output_dir) / f'resume_audit_rank{rank}.json'
    report = json.loads(report_path.read_text())
    report.update(rng_equal=True, rng_sha256=digest(path))
    atomic_json(report_path, report)
    print(f'REFRESH_RNG_VERIFIED rank={rank} checkpoint={checkpoint}', flush=True)
