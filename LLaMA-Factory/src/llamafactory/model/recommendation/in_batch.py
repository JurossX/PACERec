"""ID-only candidate sharing and masked objectives for one optimizer window."""
from dataclasses import dataclass
import random

import torch
import torch.distributed as dist
from torch.nn import functional as F


STAT_FIELDS = ("query_count", "negative_count", "filtered_count", "duplicate_count",
               "zero_query_count", "negative_min", "negative_max")
EXTRA_POOL_FIELDS = ("item_pool_size", "user_pool_size", "requested_negatives")
EXTRA_COUNT_FIELDS = tuple(f"{name}_{field}" for name in ("bpr", "infonce")
                          for field in ("eligible_count", "shortfall_query_count"))
IN_BATCH_METRICS = ("in_batch_pool_size",) + tuple(
    f"in_batch_{loss}_{field}" for loss in ("bpr", "infonce")
    for field in (*STAT_FIELDS, "negative_mean")
) + tuple(f"in_batch_{key}" for key in EXTRA_POOL_FIELDS + EXTRA_COUNT_FIELDS)


def gather_candidate_pairs(pairs, num_users, num_items):
    """All ranks participate, even with zero local candidates. No embedding gather."""
    pairs = pairs.detach().to(dtype=torch.long).reshape(-1, 2)
    pairs = pairs[(pairs >= 0).all(dim=1)]
    if dist.is_available() and dist.is_initialized():
        length = torch.tensor([len(pairs)], device=pairs.device, dtype=torch.long)
        lengths = [torch.empty_like(length) for _ in range(dist.get_world_size())]
        dist.all_gather(lengths, length)
        sizes = [int(n.item()) for n in lengths]
        padded = pairs.new_full((max(1, max(sizes)), 2), -1)
        padded[:len(pairs)] = pairs
        gathered = [torch.empty_like(padded) for _ in sizes]
        dist.all_gather(gathered, padded)
        pairs = torch.cat([part[:n] for part, n in zip(gathered, sizes)])
    # Validate after gathering so malformed IDs cause every rank to fail together.
    if ((pairs[:, 0] >= num_users) | (pairs[:, 1] >= num_items)).any():
        raise ValueError("In-batch candidate ID is outside the graph tables.")
    return pairs


@dataclass
class Candidates:
    item_ids: torch.Tensor
    user_ids: torch.Tensor
    bpr_mask: torch.Tensor
    infonce_mask: torch.Tensor
    stats: dict


def build_candidates(user_ids, target_ids, pool, filter_mode="next_item_only",
                     user_positive_items=None, item_positive_users=None, *,
                     strategy="target_only", history_pool=None, num_users=None, sampling_seed=0):
    """Deduplicate IDs, retaining all target relations of repeated pool users."""
    if strategy == "history_global":
        if filter_mode != "all_positives":
            raise ValueError("history_global requires all_positives filtering.")
        return _build_history_global_candidates(user_ids, target_ids, pool, history_pool, num_users,
                                                user_positive_items, item_positive_users, sampling_seed)
    if strategy != "target_only":
        raise ValueError(f"Unknown in-batch sampling strategy: {strategy}")
    if filter_mode not in {"next_item_only", "all_positives"}:
        raise ValueError(f"Unknown in-batch filter: {filter_mode}")
    pairs = pool.detach().cpu().tolist()
    users = sorted({u for u, _ in pairs})
    items = sorted({i for _, i in pairs})
    target_users = {}
    for u, i in pairs:
        target_users.setdefault(i, set()).add(u)
    if torch.is_tensor(user_ids):
        user_ids = user_ids.detach().cpu().tolist()
    if torch.is_tensor(target_ids):
        target_ids = target_ids.detach().cpu().tolist()
    bpr_rows, info_rows = [], []
    for u, i in zip(user_ids, target_ids):
        banned_items = {i}
        banned_users = {u} | target_users.get(i, set())
        if filter_mode == "all_positives":
            banned_items |= (user_positive_items or {}).get(u, set())
            banned_users |= (item_positive_users or {}).get(i, set())
        bpr_rows.append([v not in banned_items for v in items])
        info_rows.append([v not in banned_users for v in users])
    n = len(user_ids)
    bpr = torch.tensor(bpr_rows, dtype=torch.bool, device=pool.device).reshape(n, len(items))
    info = torch.tensor(info_rows, dtype=torch.bool, device=pool.device).reshape(n, len(users))
    stats = {"pool_size": len(pairs)}
    for name, mask, ids in (("bpr", bpr, items), ("infonce", info, users)):
        counts = mask.sum(dim=1)
        stats.update({
            f"{name}_query_count": n,
            f"{name}_negative_count": int(counts.sum().item()),
            f"{name}_filtered_count": n * len(ids) - int(counts.sum().item()),
            f"{name}_duplicate_count": n * (len(pairs) - len(ids)),
            f"{name}_zero_query_count": int((counts == 0).sum().item()),
            f"{name}_negative_min": int(counts.min().item()) if n else 0,
            f"{name}_negative_max": int(counts.max().item()) if n else 0,
        })
    return Candidates(torch.tensor(items, device=pool.device, dtype=torch.long),
                      torch.tensor(users, device=pool.device, dtype=torch.long), bpr, info, stats)


def _build_history_global_candidates(user_ids, target_ids, pool, history_pool, num_users,
                                     user_positive_items, item_positive_users, sampling_seed):
    """Sample K distinct negatives after filtering; K is the global window row count.

    BPR samples current-window history/targets, InfoNCE samples all users. A local
    RNG keyed by window seed, user, target and objective preserves samples across
    microbatch splits, ranks and checkpoint recomputation without advancing the
    training RNG. Scarce pools return all eligible IDs, never duplicate padding.
    """
    if history_pool is None or num_users is None:
        raise ValueError("history_global requires the window history pool and global user count.")
    if int(num_users) <= 0:
        raise ValueError("history_global requires a nonempty global user table.")
    user_ids = user_ids.detach().cpu().tolist() if torch.is_tensor(user_ids) else user_ids
    target_ids = target_ids.detach().cpu().tolist() if torch.is_tensor(target_ids) else target_ids
    raw_items = pool[:, 1].detach().cpu().tolist() + history_pool.detach().cpu().reshape(-1).tolist()
    items = sorted(set(raw_items))
    if any(i < 0 for i in items):
        raise ValueError("Gathered history pool must not contain padding/negative item IDs.")
    k, n = len(pool), len(user_ids)
    stats = {"pool_size": k}
    sampled, extras = {}, {}
    for name, source in (("bpr", items), ("infonce", range(int(num_users)))):
        rows, eligible_counts, filtered = [], [], 0
        for u, t in zip(user_ids, target_ids):
            banned = ({t} | (user_positive_items or {}).get(u, set()) if name == "bpr"
                      else {u} | (item_positive_users or {}).get(t, set()))
            eligible = [value for value in source if value not in banned]
            eligible_counts.append(len(eligible))
            filtered += len(source) - len(eligible)
            seed = int(sampling_seed) & 0x7FFFFFFFFFFFFFFF
            for value in (u, t, 0 if name == "bpr" else 1):
                seed = (seed * 6364136223846793005 + int(value) + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
            rows.append(random.Random(seed).sample(eligible, min(k, len(eligible))))
        ids = sorted({value for row in rows for value in row})
        index = {value: i for i, value in enumerate(ids)}
        mask = torch.zeros((n, len(ids)), dtype=torch.bool, device=pool.device)
        for i, row in enumerate(rows):
            if row:
                mask[i, [index[value] for value in row]] = True
        counts = [len(row) for row in rows]
        stats.update({f"{name}_query_count": n, f"{name}_negative_count": sum(counts),
                      f"{name}_filtered_count": filtered,
                      f"{name}_duplicate_count": n * (len(raw_items) - len(items)) if name == "bpr" else 0,
                      f"{name}_zero_query_count": sum(c == 0 for c in counts),
                      f"{name}_negative_min": min(counts, default=0),
                      f"{name}_negative_max": max(counts, default=0)})
        extras[f"{name}_eligible_count"] = sum(eligible_counts)
        extras[f"{name}_shortfall_query_count"] = sum(c < k for c in counts)
        sampled[name] = (torch.tensor(ids, dtype=torch.long, device=pool.device), mask)
    stats.update(item_pool_size=len(items), user_pool_size=int(num_users), requested_negatives=k)
    stats.update(extras)
    return Candidates(sampled["bpr"][0], sampled["infonce"][0],
                      sampled["bpr"][1], sampled["infonce"][1], stats)


def masked_bpr_loss(positive_scores, negative_scores, mask):
    counts = mask.sum(dim=1)
    active = counts > 0
    if not active.any():
        return (positive_scores.sum() + negative_scores.sum()) * 0, 0
    per_query = F.softplus(negative_scores - positive_scores[:, None]).masked_fill(~mask, 0).sum(dim=1)
    return (per_query[active] / counts[active]).mean(), int(active.sum().item())


def masked_infonce_loss(positive_scores, negative_scores, mask, temperature):
    active = mask.any(dim=1)
    if not active.any():
        return (positive_scores.sum() + negative_scores.sum()) * 0, 0
    logits = torch.cat((positive_scores[active, None],
                        negative_scores[active].masked_fill(~mask[active], -torch.inf)), dim=1) / temperature
    labels = torch.zeros(int(active.sum().item()), device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits, labels), len(labels)
