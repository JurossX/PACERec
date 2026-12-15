"""Frozen SASRec payloads indexed by observed history and source interaction."""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache

import torch
from torch.nn import functional as F


class SASRecEvidence:
    def __init__(self, bundle):
        self.states = bundle["event_states"]
        self.items = bundle["state_dict"]["embedding_item.weight"]
        self.normalized_states = F.normalize(self.states, dim=-1)
        self.offsets = bundle["user_offsets"].tolist()
        self.item_ids = bundle["event_item_ids"].tolist()
        self.clocks = bundle["event_timestamps"].tolist()
        self.train_ends = bundle["train_ends"].tolist()
        self.alternate_states = bundle["alternate_states"]
        pairs = bundle["alternate_pairs"].tolist()
        self.alternates = {tuple(pair): index for index, pair in enumerate(pairs)}
        if not (
            self.states.shape == (len(self.item_ids), 128)
            and len(self.clocks) == len(self.item_ids) == self.offsets[-1]
            and len(self.offsets) == len(self.train_ends) + 1
            and self.offsets[0] == 0
            and torch.isfinite(self.states).all()
            and self.alternate_states.shape == (len(pairs), 128)
            and len(self.alternates) == len(pairs)
            and torch.isfinite(self.alternate_states).all()
        ):
            raise ValueError("Invalid SASRec event table")
        self.positions = []
        self.donors = defaultdict(list)
        for uid, train_end in enumerate(self.train_ends):
            start, end = self.offsets[uid:uid + 2]
            items = self.item_ids[start:end]
            clocks = self.clocks[start:end]
            if not (
                start < train_end <= end
                and len(set(items)) == len(items)
                and all(0 <= item < len(self.items) for item in items)
                and clocks == sorted(clocks)
            ):
                raise ValueError(f"Invalid SASRec timeline for user {uid}")
            positions = {item: index for index, item in enumerate(items, start)}
            self.positions.append(positions)
            for item, index in positions.items():
                if index < train_end:
                    self.donors[item].append((uid, index))

    def history_end(self, uid, visible):
        if not visible or not 0 <= uid < len(self.positions):
            return None
        end = self.positions[uid].get(visible[-1])
        if end is None:
            return None
        start = end + 1 - len(visible)
        if start < self.offsets[uid] or tuple(self.item_ids[start:end + 1]) != visible:
            return None
        return start, end

    def visible_state(self, uid, start, end):
        if start == self.offsets[uid]:
            return self.states[end]
        index = self.alternates.get((start, end))
        return None if index is None else self.alternate_states[index]

    @lru_cache(maxsize=4096)
    def select_neighbor(self, uid, own_start, own_end, item):
        cutoff = self.clocks[own_end]
        eligible = [(donor, event) for donor, event in self.donors.get(item, ())
                    if donor != uid and self.clocks[event] < cutoff]
        if not eligible:
            return None
        users, source_positions = zip(*eligible)
        query = F.normalize(self.visible_state(uid, own_start, own_end), dim=0)
        similarity = self.normalized_states[list(source_positions)] @ query
        winner = int(similarity.argmax())
        donor, source = users[winner], source_positions[winner]
        observed_end = bisect_left(self.clocks, cutoff, source, self.train_ends[donor]) - 1
        return donor, source, observed_end, len(eligible)

    def resolve(self, uid, visible, item, kind, mode):
        if kind not in ("item", "user") or mode not in ("table", "sequence", "own_state"):
            raise ValueError("Unknown SASRec Evidence kind or mode")
        history = self.history_end(uid, visible)
        if history is None:
            return None, {"reason": "unmatched_visible_history"}
        own_start, own_end = history
        if self.visible_state(uid, own_start, own_end) is None:
            return None, {"reason": "missing_sasrec_history_state"}
        if item not in visible:
            return None, {"reason": "source_not_in_visible_history"}
        record = {"target_user_id": uid, "sasrec_mode": mode,
                  "cutoff_timestamp": self.clocks[own_end]}
        if kind == "item":
            source = self.positions[uid][item]
            state = self.items[item] if mode == "table" else self.visible_state(uid, own_start, source)
            if state is None:
                return None, dict(record, reason="missing_sasrec_source_state")
            record.update(embedding_id=item, sasrec_item_table_row=item + 1,
                          source_timestamp=self.clocks[source],
                          source_position=source - self.offsets[uid])
        elif mode == "own_state":
            state = self.visible_state(uid, own_start, own_end)
            record.update(embedding_id=uid, selected_user_id=uid, neighbor_count=0,
                          source_position=own_end - self.offsets[uid],
                          source_timestamp=self.clocks[own_end],
                          vector_position=own_end - self.offsets[uid],
                          vector_timestamp=self.clocks[own_end])
        else:
            selection = self.select_neighbor(uid, own_start, own_end, item)
            if selection is None:
                return None, dict(record, reason="no_eligible_sasrec_donor")
            donor, source, end, count = selection
            vector_position = end if mode == "table" else source
            state = self.states[vector_position]
            record.update(embedding_id=donor, selected_user_id=donor, neighbor_count=count,
                          source_position=source - self.offsets[donor],
                          source_timestamp=self.clocks[source],
                          vector_position=vector_position - self.offsets[donor],
                          vector_timestamp=self.clocks[vector_position])
        return state.unsqueeze(0), record
