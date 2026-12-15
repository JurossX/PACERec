"""Materialize frozen SASRec (Full CE) states using visible prefixes and training donors."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch


ROOT = Path("/workspace/users/luozihuan/data/ms/ms_qwen35_static_replay")
MS = ROOT.parent
SASREC = MS / "code/sasrec_loo"
DEFAULT_CHECKPOINT = SASREC / "runs/sasrec_ml1m_loo_full_ce_grid_eval5_pat10/final_best_full_test/best_model.pt"
sys.path.insert(0, str(SASREC))
from sasrec import SASRec
from data_utils import make_eval_sequence


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def history(row):
    return [int(text.split("#", 1)[0]) for text in row["historical_item_seq"].split(" | ")]


def read_events(train_path, visible_path, timestamps_path):
    indexed = defaultdict(dict)
    windows = defaultdict(set)
    for row in json.loads(train_path.read_text()):
        uid = int(row["user_id"])
        visible = history(row)
        stop = int(row["target_position"])
        start = stop - len(visible)
        windows[uid].add((start, stop - 1))
        train_items = visible + [int(row["target_item"].split("#", 1)[0])]
        for pos, item in enumerate(train_items, start):
            if indexed[uid].setdefault(pos, item) != item:
                raise ValueError(f"Inconsistent training event {uid}/{pos}")
    clocks = {}
    with timestamps_path.open() as stream:
        for line in stream:
            uid, item, _, stamp = (int(value) for value in line.split("::"))
            clocks[uid, item] = stamp
    test_history = {int(row["user_id"]): history(row) for row in json.loads(visible_path.read_text())}
    if set(indexed) != set(range(6040)) or set(indexed) != set(test_history):
        raise ValueError("User ID coverage differs from the catalog")
    for uid in sorted(indexed):
        entries = indexed[uid]
        start, end = min(entries), max(entries)
        train_items = [entries[pos] for pos in range(start, end + 1)]
        observed = test_history[uid]
        first = train_items.index(observed[0])
        overlap = min(len(observed), len(train_items) - first)
        if train_items[first:first + overlap] != observed[:overlap]:
            raise ValueError(f"Inconsistent visible test prefix for user {uid}")
        all_items = train_items + observed[overlap:]
        stamps = [clocks[uid, item] for item in all_items]
        if stamps != sorted(stamps) or len(set(all_items)) != len(all_items):
            raise ValueError(f"Non-chronological or repeated events for user {uid}")
        required = {(a - start, b - start) for a, b in windows[uid]}
        required.add((first, first + len(observed) - 1))
        last_test = first + len(observed) - 1
        yield all_items, stamps, len(train_items), last_test, required


@torch.inference_mode()
def build(checkpoint: Path, output: Path, meta_output: Path | None, device: str):
    sources = {
        "checkpoint": checkpoint,
        "training": MS / "data_ms/ml1m_loo_train_18120.json",
        "test_visible_history": MS / "data_ms/ml1m_loo_test.json",
        "timestamps": MS / "data_ms/ood/ratings_reindexed.dat",
    }
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    model = SASRec(3884, config["max_len"], config["hidden_size"], config["num_blocks"],
                   config["num_heads"], config["dropout"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    rows, alternate_rows, pairs = [], [], []
    offsets, all_items, all_stamps, train_ends, user_ends = [0], [], [], [], []
    for items, stamps, train_count, last_test, required in read_events(
        sources["training"], sources["test_visible_history"], sources["timestamps"]
    ):
        base = len(all_items)
        all_items.extend(items)
        all_stamps.extend(stamps)
        offsets.append(len(all_items))
        train_ends.append(base + train_count)
        user_ends.append(base + last_test)
        for end in range(len(items)):
            rows.append(make_eval_sequence(items[:end + 1], max_len=model.max_len))
        alternate_keys = sorted({(start, end) for start, stop in required if start > 0
                                 for end in range(start, stop + 1)})
        for start, end in alternate_keys:
            pairs.append((base + start, base + end))
            alternate_rows.append(make_eval_sequence(items[start:end + 1], max_len=model.max_len))

    def encode(sequences):
        parts = []
        for i in range(0, len(sequences), 512):
            tokens = torch.tensor(sequences[i:i + 512], device=device)
            parts.append(model.sequence_features(tokens)[:, -1].float().cpu())
        return torch.cat(parts) if parts else torch.empty(0, 128)

    states = encode(rows)
    alternates = encode(alternate_rows)
    print(f"Encoded {len(states)} canonical prefixes and {len(alternates)} alternate visible prefixes.", flush=True)
    bundle = {
        "backend": "sasrec", "schema_version": 1, "num_users": 6040, "num_items": 3883, "dim": 128,
        "state_dict": {
            "embedding_item.weight": model.item_embedding.weight[1:].float().cpu().clone(),
            "embedding_user.weight": states[torch.tensor(train_ends) - 1],
        },
        "event_states": states, "user_offsets": torch.tensor(offsets),
        "event_item_ids": torch.tensor(all_items), "event_timestamps": torch.tensor(all_stamps),
        "train_ends": torch.tensor(train_ends), "test_visible_ends": torch.tensor(user_ends),
        "alternate_pairs": torch.tensor(pairs).reshape(-1, 2), "alternate_states": alternates,
        "metadata": {
            "checkpoint_epoch": ckpt["epoch"], "max_len": model.max_len, "loss": config.get("loss"),
            "sources": {key: {"path": str(path), "sha256": sha(path)} for key, path in sources.items()},
            "donors": "training interactions strictly earlier than the last visible request event",
        },
    }
    temp = output.with_suffix(".tmp")
    torch.save(bundle, temp)
    temp.replace(output)
    digest = sha(output)
    meta_payload = {
        "path": str(output.resolve()),
        "sha256": digest,
        "backend": "sasrec",
        "num_users": bundle["num_users"],
        "num_items": bundle["num_items"],
        "dim": bundle["dim"],
        "metadata": bundle["metadata"],
    }
    if meta_output is not None:
        meta_output.write_text(json.dumps(meta_payload, indent=2) + "\n")
    print(json.dumps(meta_payload, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--meta-output", type=Path, default=None)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".tmp").exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    build(args.checkpoint, args.output, args.meta_output, args.device)
