"""Generate one optimizer window together; replay its original microbatches separately."""
from collections import deque
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ...model.recommendation.in_batch import build_candidates, gather_candidate_pairs


def combine_batches(batches, pad_token_id):
    merged = {}
    sizes = [batch['input_ids'].shape[0] for batch in batches]
    if any(batch.keys() != batches[0].keys() for batch in batches):
        raise ValueError('Replay window microbatches must have the same input fields.')
    for key in batches[0]:
        values = [batch[key] for batch in batches]
        if torch.is_tensor(values[0]):
            if key in {'input_ids', 'attention_mask', 'labels', 'recommendation_query_labels',
                       'recommendation_history_item_ids'}:
                width = max(value.shape[1] for value in values)
                fill = (-1 if key == 'recommendation_history_item_ids' else
                        pad_token_id if key == 'input_ids' else (0 if key == 'attention_mask' else -100))
                values = [F.pad(value, (0, width - value.shape[1]), value=fill) for value in values]
            merged[key] = torch.cat(values, dim=0)
        elif all(value == values[0] for value in values):
            merged[key] = values[0]
        else:
            raise ValueError(f'Cannot merge replay window input {key}.')
    return merged, sizes


class ReplayWindowMixin:
    def _window_generation_enabled(self):
        fine = self.finetuning_args
        return (getattr(fine, 'generated_replay_batch_across_accumulation', False)
                and fine.recommendation_train_query_source == 'generated_replay'
                and fine.enable_recommendation_train
                and not getattr(fine, 'generated_replay_paired_ce', False)
                and not getattr(fine, 'generated_replay_query_hidden_cache', False))

    def _queue_replay_window(self, batches):
        if not self._window_generation_enabled():
            return
        if getattr(self, '_prepared_replay_window', None):
            raise RuntimeError('Previous replay window was not fully consumed before the optimizer step.')
        self._pending_replay_window = batches

    def _prepare_replay_window(self, model):
        batches = getattr(self, '_pending_replay_window', None)
        if not batches:
            return
        merged, sizes = combine_batches(batches, self.processing_class.pad_token_id or 0)
        merged = self._prepare_inputs(merged)
        in_batch = getattr(self.finetuning_args, 'recommendation_negative_sampling', 'fixed_num') == 'in_batch'
        self._in_batch_candidate_pool = None
        self._in_batch_history_pool = None
        self._in_batch_sampling_seed = int(self.args.seed) + 1000003 * int(self.state.global_step)
        self._in_batch_window_counts = None
        if in_batch:
            host = self._get_ranking_host_model()
            # Gather metadata before any generated-query-dependent return/branch.
            self._in_batch_candidate_pool = gather_candidate_pairs(
                torch.stack((merged['user_id'], merged['target_item_id']), dim=1), host.num_users, host.num_items)
            if self.finetuning_args.in_batch_sampling_strategy == 'history_global':
                history = merged.get('recommendation_history_item_ids')
                present = torch.tensor(int(history is not None), device=merged['user_id'].device)
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(present, op=dist.ReduceOp.MIN)
                if not present.item():
                    raise ValueError('history_global requires current-sample history metadata; '
                                     'rebuild the preprocessed dataset with overwrite_cache=true (no packing).')
                users = merged['user_id'][:, None].expand_as(history)
                history_pairs = torch.stack((users.reshape(-1), history.reshape(-1)), dim=1)
                self._in_batch_history_pool = gather_candidate_pairs(
                    history_pairs, host.num_users, host.num_items)[:, 1]
        with self.compute_loss_context_manager():
            replay, stats = self._compute_generated_replay_training_loss(model, merged, prepare_only=True)
        from .evidence_epoch_cache import attach_epoch_cache
        attach_epoch_cache(self, replay)
        self._evidence_util_window_count = None
        if getattr(self.finetuning_args, 'enable_evidence_util_loss', False):
            positions = replay['recommendation_query_positions']
            valid = (replay['target_item_id'].ge(0) & positions.ge(0)
                     & positions.lt(replay['input_ids'].shape[1])
                     & replay['evidence_util_donors'].ge(0).any(dim=1))
            count = valid.sum()
            if self.args.average_tokens_across_devices and dist.is_available() and dist.is_initialized():
                dist.all_reduce(count, op=dist.ReduceOp.SUM)
            self._evidence_util_window_count = int(count.item())
        prepared = deque()
        offset = 0
        for index, size in enumerate(sizes):
            part = {key: value[offset:offset + size] if torch.is_tensor(value) else value
                    for key, value in replay.items()}
            # Drop padding belonging only to other microbatches; preserve alignment holes.
            used = part['attention_mask'].any(dim=0).nonzero().flatten()
            width = int(used[-1]) + 1 if used.numel() else 1
            for key in ('input_ids', 'attention_mask'):
                part[key] = part[key][:, :width].contiguous()
            # Charge window preparation once. Counts/timings still sum to the actual work.
            part_stats = {key: value if index == 0 or key == 'generated_replay_generation_batch_size' else 0
                          for key, value in stats.items()}
            prepared.append((part, part_stats))
            offset += size
        if in_batch:
            counts = torch.zeros(2, dtype=torch.long, device=merged['input_ids'].device)
            for part, _ in prepared:
                positions = part['recommendation_query_positions']
                valid = part['target_item_id'].ge(0) & positions.ge(0) & positions.lt(part['input_ids'].shape[1])
                candidates = build_candidates(part['user_id'][valid], part['target_item_id'][valid],
                    self._in_batch_candidate_pool, self.finetuning_args.in_batch_negative_filter,
                    host.user_positive_items, host.item_positive_users,
                    strategy=self.finetuning_args.in_batch_sampling_strategy,
                    history_pool=self._in_batch_history_pool, num_users=host.num_users,
                    sampling_seed=self._in_batch_sampling_seed)
                counts += torch.stack((candidates.bpr_mask.any(1).sum(), candidates.infonce_mask.any(1).sum()))
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            self._in_batch_window_counts = dict(zip(('bpr', 'infonce'), counts.tolist()))
        self._prepared_replay_window = prepared
        self._prepared_replay_step = int(self.state.global_step)
        self._pending_replay_window = None

    def _forward_prepared_replay(self, model, inputs):
        if self._prepared_replay_step != int(self.state.global_step):
            raise RuntimeError('Refusing to use generated CoT after an optimizer update.')
        replay, stats = self._prepared_replay_window.popleft()
        for key in ('user_id', 'target_item_id'):
            if not torch.equal(replay[key], inputs[key].to(replay[key].device)):
                raise RuntimeError(f'Replay window microbatch order mismatch: {key}.')
        for key in ('bpr_negative_sample_index', 'bpr_negative_chunk_index', 'bpr_negative_epoch', 'bpr_negative_seed'):
            if key in inputs:
                replay[key] = inputs[key]
        start = time.perf_counter()
        # Attach only after slicing: pool rows are candidates, not microbatch samples.
        if self._in_batch_candidate_pool is not None:
            replay['recommendation_negative_candidate_pairs'] = self._in_batch_candidate_pool
            if self._in_batch_history_pool is not None:
                replay['recommendation_negative_history_pool'] = self._in_batch_history_pool
                replay['recommendation_negative_sampling_seed'] = self._in_batch_sampling_seed
        with self._generated_replay_generation_context(self._get_ranking_host_model()):
            outputs = model(**replay)
        if not self._prepared_replay_window:
            self._in_batch_candidate_pool = None
            self._in_batch_history_pool = None
        loss = self._connect_trainable_parameters_to_loss(outputs.loss, model)
        outputs.loss = loss
        stats['generated_replay_replay_forward_seconds'] = time.perf_counter() - start
        for key, value in stats.items():
            setattr(outputs, key, torch.tensor(float(value), device=loss.device))
        return loss, outputs
