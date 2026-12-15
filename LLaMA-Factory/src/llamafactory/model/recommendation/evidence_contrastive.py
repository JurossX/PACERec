"""Paired Step1 item and Step2 user interventions on identical replay tokens.

No additional decoding, trainable module, target-item supervision, or independent
loss weight is introduced. The negative branch stays in the autograd graph.
"""
import hashlib
import time

import torch
from torch.nn import functional as F


EVIDENCE_METRICS = (
    "evidence_pair_count", "evidence_unpaired_count", "evidence_replaced_token_count",
    "evidence_positive_score_sum", "evidence_negative_score_sum", "evidence_score_gap_sum",
    "evidence_positive_wins", "evidence_branch_calls", "evidence_branch_seconds",
    "evidence_item_replaced_count", "evidence_user_replaced_count",
)


def choose_wrong_user(num_users, excluded, *, seed, user_id, item_id, occurrence):
    """Uniform deterministic selection without consuming training/negative-sampling RNG.

    Exclusions come only from the training graph: recipient, true neighbor, and
    every known interactor of this Evidence item. Unobserved is not proven negative.
    """
    candidates = [i for i in range(num_users) if i not in excluded]
    if not candidates:
        return None
    # Local generator avoids perturbing LoRA dropout, data order, or ordinary CL.
    import random
    digest = hashlib.sha256(f"{seed}:{user_id}:{item_id}:{occurrence}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big")).choice(candidates)


def evidence_cross_entropy(logits, wrong_scores, valid_mask, temperature):
    """Append s(q-, e_u)/tau to existing [positive, sampled negative users]."""
    if temperature <= 0 or logits.ndim != 2 or logits.shape[1] < 1:
        raise ValueError("Invalid contrastive logits or temperature")
    if wrong_scores.shape != logits.shape[:1] or valid_mask.shape != wrong_scores.shape:
        raise ValueError("Evidence scores/mask must preserve the original query rows")
    # The caller supplies already temperature-scaled ordinary CL logits.
    extra = (wrong_scores.float() / temperature).masked_fill(~valid_mask.bool(), -torch.inf)
    combined = torch.cat((logits.float(), extra[:, None]), dim=1)
    return F.cross_entropy(combined, torch.zeros(len(logits), device=logits.device, dtype=torch.long))


class EvidenceContrastiveMixin:
    def _evidence_kind_active(self, kind):
        scope = getattr(self, "evidence_contrastive_scope", "item_and_user")
        return (scope in ("item_and_user", kind + "_only")
                and bool(getattr(self, f"enable_{kind}_token_injection", True))
                and not self._is_interleave_payload_zeroed(kind))

    def _evidence_injection_active(self):
        return (bool(getattr(self, "enable_graph_injection", False))
                and not bool(getattr(self, "disable_item_injection", False))
                and any(self._evidence_kind_active(kind) for kind in ("item", "user")))

    def _should_pair_evidence(self, labels, kwargs):
        if (not self.training or labels is not None
                or getattr(self, "contrastive_loss_mode", "original") != "evidence_aware"
                or not bool(getattr(self, "enable_infonce_loss", False))
                or not bool(getattr(self, "enable_recommendation_train", False))
                or not kwargs.get("compute_recommendation_loss", True)
                or kwargs.get("_evidence_pair_child", False)
                or kwargs.get("recommendation_query_positions") is None
                or kwargs.get("recommendation_ce_only", False)
                or not self._evidence_injection_active()):
            return False
        if getattr(self, "recommendation_negative_sampling", "fixed_num") != "fixed_num":
            raise ValueError("Evidence-aware v1 requires fixed_num user negatives")
        if self._get_gnn_injection_mode() != "direct":
            raise ValueError("Evidence-aware v1 requires direct injection")
        if kwargs.get("interleave_payload_override") is not None:
            raise ValueError("Cannot combine training ECL with a payload override")
        interval = int(getattr(self, "evidence_contrastive_interval", 1))
        return int(kwargs.get("evidence_optimizer_step", 0)) % interval == 0

    def _forward_evidence_pair(self, inputs):
        """Both forwards live inside ONE DDP/PEFT outer forward and one backward.

        Explicit per-call corruption avoids mutable injection flags leaking into
        gradient-checkpoint recomputation or subsequent generation/evaluation.
        """
        if inputs.get("past_key_values") is not None or inputs.get("inputs_embeds") is not None:
            raise ValueError("ECL requires full token replay without an input KV cache")
        positions = inputs["recommendation_query_positions"]
        negative_inputs = dict(inputs, _evidence_pair_child=True, compute_recommendation_loss=False,
                               use_cache=False, return_dict=True, interleave_cache=None,
                               recommendation_query_positions=None,
                               evidence_corruption_seed=(int(inputs.get("bpr_negative_seed", 42))
                                                         + int(inputs.get("evidence_optimizer_step", 0))))
        # Preserve RNG so the extra branch cannot change ordinary negative draws
        # or dropout masks in the positive branch. Both branches use identical RNG.
        device = inputs["input_ids"].device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        start = time.perf_counter()
        with torch.random.fork_rng(devices=devices):
            negative = self.forward(**negative_inputs)
        hidden = negative.last_hidden_state
        if hidden is None:
            raise RuntimeError("ECL negative forward did not return query hidden states")
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        positions = positions.to(hidden.device)
        query = hidden[rows, positions.clamp(0, hidden.shape[1] - 1)]
        counts = negative.evidence_diagnostics["replaced_by_row"]
        valid = torch.tensor(counts, device=hidden.device).gt(0) & positions.ge(0) & positions.lt(hidden.shape[1])
        audit = negative.evidence_diagnostics
        del negative, hidden
        negative_seconds = time.perf_counter() - start
        positive = self.forward(**dict(inputs, _evidence_pair_child=True,
                                      evidence_negative_query=query, evidence_pair_mask=valid))
        diagnostics = positive.evidence_diagnostics or {}
        diagnostics.update(evidence_branch_calls=1, evidence_branch_seconds=negative_seconds,
                           evidence_replaced_token_count=sum(counts), corruption_records=audit["records"])
        for kind in ("item", "user"):
            diagnostics[f"evidence_{kind}_replaced_count"] = sum(r['kind'] == kind for r in audit['records'])
        # This is negative-forward CPU wall time, not a synchronized CUDA profiler.
        positive.evidence_diagnostics = diagnostics
        return positive

    def _corrupt_evidence_payload(self, payload, record, lightgcn_item_embs, lightgcn_user_embs,
                                  target_user_ids, target_dtype, device, seed, state):
        kind = record.get("kind")
        requested_kind = state.get("kind_filter") if isinstance(state, dict) else None
        if requested_kind is not None and kind != requested_kind:
            return payload
        if kind not in ("item", "user") or not self._evidence_kind_active(kind):
            return payload
        if record.get("status") != "success_" + kind:
            return payload
        row = int(record["batch_idx"])
        uid, item = int(target_user_ids[row]), int(record["source_item_id"])
        if kind == "item":
            table = lightgcn_item_embs
            excluded = set(self.user_positive_items.get(uid, set())) | {item}
            targets = state.get('target_item_ids')
            if targets is not None:
                excluded.add(int(targets[row]))
        else:
            table = lightgcn_user_embs
            excluded = set(self.item_positive_users.get(item, set())) | {uid, int(record["embedding_id"])}
        # Separate item/user random streams, preserving training RNG state.
        wrong = choose_wrong_user(len(table), excluded, seed=f"{seed}:{kind}", user_id=uid,
                                  item_id=item, occurrence=record["occurrence_idx"])
        if wrong is None:
            state["unavailable_tokens"] += 1
            return payload
        replacement = self._project_collab_features_for_llm(
            table[wrong:wrong + 1], target_dtype, num_tokens=int(payload.shape[0])
        )
        state["replaced_by_row"][row] += 1
        state["records"].append(dict(batch_idx=row, kind=kind, step=1 if kind == 'item' else 2,
                                    item_id=item, user_id=uid,
                                    **{f"correct_{kind}_id": int(record["embedding_id"]), f"wrong_{kind}_id": wrong}))
        record["evidence_intervention"] = "wrong_step1_item" if kind == "item" else "wrong_step2_user"
        record["correct_embedding_id"] = record["embedding_id"]
        record["embedding_id"] = wrong
        return replacement.to(device=device, dtype=target_dtype)
