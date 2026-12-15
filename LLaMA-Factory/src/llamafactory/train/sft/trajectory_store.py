"""Versioned, durable token trajectories. This module has no CUDA dependencies."""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def identity_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def read_batches(path, recover=False):
    """Only an incomplete final write may be truncated during preparation recovery."""
    path = Path(path)
    if not path.exists():
        return
    with path.open('r+b' if recover else 'rb') as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                if not line.endswith(b'\n'):
                    raise ValueError('Uncommitted final trajectory batch')
                batch = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if recover and not stream.read(1):
                    stream.seek(offset)
                    stream.truncate()
                    stream.flush()
                    os.fsync(stream.fileno())
                    break
                raise ValueError(f'Corrupt trajectory shard at {path}:{offset}') from None
            yield offset, batch


def validate_payload(row):
    payload = row['payload']
    ids, start, query = payload['input_ids'], payload['interleave_response_start_position'], payload['query_position']
    if not isinstance(ids, list) or not all(type(x) is int and x >= 0 for x in ids):
        raise ValueError('Invalid trajectory token IDs')
    if not 0 <= start <= len(ids) or identity_hash(ids[:start]) != row['prompt_sha256']:
        raise ValueError('Trajectory prompt boundary/hash mismatch')
    if payload.get('failure_reason') is None and not start <= query < len(ids):
        raise ValueError('Trajectory query is outside the generated response')
    if set(payload) != {'input_ids', 'query_position', 'failure_reason', 'label_fallback',
                        'interleave_response_start_position'}:
        raise ValueError('Trajectory payload must contain tokens/positions only')


def publish(directory, identity, world_size):
    directory = Path(directory)
    seen, shards, stats, timings = set(), {}, {}, []
    for rank in range(world_size):
        name = f'rank{rank}.jsonl'
        path = directory / name
        done = json.loads((directory / f'rank{rank}.complete.json').read_text())
        if done['identity_sha256'] != identity_hash(identity):
            raise ValueError('Preparation identity mismatch')
        timings.append(done)
        for _, batch in read_batches(path):
            for row in batch['rows']:
                idx = row['sample_index']
                if idx in seen or idx % world_size != rank:
                    raise ValueError('Duplicate/mispartitioned trajectory')
                validate_payload(row)
                seen.add(idx)
            for key, value in batch['statistics'].items():
                if key != 'generated_replay_generation_batch_size':
                    stats[key] = stats.get(key, 0) + value
        shards[name] = digest(path)
    if seen != set(range(identity['sample_count'])):
        raise ValueError('Trajectory coverage is not exactly the full training dataset')
    manifest = {'schema_version': 1, 'identity': identity, 'identity_sha256': identity_hash(identity),
                'shards': shards, 'sample_count': len(seen), 'statistics': stats,
                'worker_timings': timings,
                'compute_wall_seconds': max(x['compute_wall_seconds'] for x in timings)}
    atomic_json(directory / 'manifest.json', manifest)
    return manifest


class TrajectoryStore:
    def __init__(self, directory, expected_identity=None):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        if self.manifest.get('schema_version') != 1:
            raise ValueError('Unsupported trajectory schema')
        identity = self.manifest['identity']
        if identity_hash(identity) != self.manifest['identity_sha256']:
            raise ValueError('Trajectory identity checksum mismatch')
        if expected_identity is not None and identity != expected_identity:
            differing = sorted(k for k in identity.keys() | expected_identity.keys()
                               if identity.get(k) != expected_identity.get(k))
            raise ValueError(f'Trajectory source/configuration mismatch: {differing}')
        self.index, self._batches = {}, OrderedDict()
        for name, checksum in self.manifest['shards'].items():
            if Path(name).name != name:
                raise ValueError('Invalid trajectory shard name')
            path = self.directory / name
            if digest(path) != checksum:
                raise ValueError(f'Trajectory shard checksum mismatch: {name}')
            for offset, batch in read_batches(path):
                for pos, row in enumerate(batch['rows']):
                    idx = row['sample_index']
                    if idx in self.index:
                        raise ValueError('Duplicate trajectory sample index')
                    validate_payload(row)
                    self.index[idx] = (name, offset, pos)
        if set(self.index) != set(range(identity['sample_count'])):
            raise ValueError('Incomplete trajectory coverage')
        if len(self.index) != self.manifest['sample_count']:
            raise ValueError('Trajectory count mismatch')
        self.manifest_sha256 = digest(self.directory / 'manifest.json')

    def lookup(self, sample_index, prompt_ids, user_id, target_item_id):
        if sample_index not in self.index:
            raise ValueError(f'Missing static trajectory for sample {sample_index}')
        name, offset, pos = self.index[sample_index]
        key = (name, offset)
        if key not in self._batches:
            with (self.directory / name).open('rb') as stream:
                stream.seek(offset)
                self._batches[key] = json.loads(stream.readline())
            if len(self._batches) > 16:
                self._batches.popitem(last=False)
        self._batches.move_to_end(key)
        row = self._batches[key]['rows'][pos]
        if (row['sample_index'] != sample_index or row['user_id'] != user_id
                or row['target_item_id'] != target_item_id
                or row['prompt_sha256'] != identity_hash(prompt_ids)):
            raise ValueError(f'Static trajectory sample/prompt mismatch: {sample_index}')
        return dict(row['payload'], input_ids=list(row['payload']['input_ids']))
