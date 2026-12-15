"""Stronger-optimization GPU 2 3-epoch SASRec (Full CE) + mean_norm (T=0.06) run.

Zero architecture changes relative to `a2_paired_fullce_meannorm_t006_3ep`; amplifies
recommendation optimization (`full_item_ce_loss_weight=0.10`, `learning_rate=3e-4`,
`lora_learning_rate=5e-5`, `warmup_steps=200`, `cosine`, `collab_proj_clip=0.15`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import subprocess
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parent
MS = ROOT.parent
LLF_SRC = RUNS / "fullrank_sasrec_gpu2_a2_balanced_nomiss_3ep_s42/runtime/LLaMA-Factory/src"

STAGE1 = Path("/workspace/users/luozihuan/data/ms/ms_qwen3.5/runs/qwen35_20261010_062546/stage1_merged")
BUNDLE_META = RUNS / "fullrank_sasrec_fullce_gpu1_ablation_3ep_s42/sasrec_fullce_evidence.meta.json"
TRAIN_18120 = MS / "data_ms/ml1m_loo_train_18120.json"
TEST_JSON = MS / "data_ms/ml1m_loo_test.json"

ON_TRAJ = RUNS / "lightgcn_on_off_recheck_ep3_s42_20261118/on/trajectories"
ON_BASE_STAGE3 = RUNS / "fullrank_sasrec_own_state_4tok_s42/configs/stage3.yaml"
ON_BASE_EXPORT = RUNS / "fullrank_sasrec_own_state_4tok_s42/configs/stage3_export.yaml"
ON_BASE_EVAL = RUNS / "fullrank_sasrec_own_state_4tok_s42/configs/test600.yaml"

REF_PREDS = {
    "a2_paired_fullce_3ep_l2": RUNS / "fullrank_sasrec_fullce_gpu1_ablation_3ep_s42/a2_paired_fullce_3ep/evals/test6040_correct/generated_predictions.jsonl",
    "a2_paired_fullce_meannorm_t006_base": RUNS / "fullrank_sasrec_fullce_gpu2_meannorm_t006_3ep_s42/a2_paired_fullce_meannorm_t006_3ep/evals/test6040_correct/generated_predictions.jsonl",
    "off_qt_fullce_3ep_l2": RUNS / "fullrank_sasrec_fullce_gpu1_ablation_3ep_s42/off_qt_fullce_3ep/evals/test6040/generated_predictions.jsonl",
    "sasrec_fullce_native": MS / "code/sasrec_loo/runs/sasrec_ml1m_loo_full_ce_grid_eval5_pat10/final_best_full_test/test_predictions.jsonl",
}

CLI = "/workspace/users/luozihuan/data/envs/ms2/bin/llamafactory-cli"
BS = 64
REPLAY_BS = 16
ARM = "a2_paired_fullce_meannorm_t006_strong_3ep"

SHARED_LOCKED = dict(
    model_name_or_path=str(STAGE1),
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3.0,
    lora_learning_rate=5.0e-5,
    learning_rate=3.0e-4,
    full_item_ce_loss_weight=0.10,
    full_item_ce_temperature=0.06,
    warmup_steps=200,
    lr_scheduler_type="cosine",
    generated_replay_batch_across_accumulation=False,
    save_strategy="epoch",
    save_total_limit=4,
    overwrite_output_dir=False,
    overwrite_cache=True,
    seed=42,
    cf_backend="sasrec",
)


def load_cf_bundle_meta() -> tuple[str, str]:
    if not BUNDLE_META.is_file():
        raise FileNotFoundError(f"Missing CF bundle meta file: {BUNDLE_META}")
    meta = json.loads(BUNDLE_META.read_text())
    return str(Path(meta["path"]).resolve()), str(meta["sha256"])


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        Path(tmp_name).replace(path)
    finally:
        tmp = Path(tmp_name)
        if tmp.exists():
            tmp.unlink()


def state(status: str, **more: Any) -> None:
    payload = dict(status=status, utc=dt.datetime.now(dt.timezone.utc).isoformat(), **more)
    atomic_write(OUT / "state.json", json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(payload, flush=True)


def base_env(
    arm_dir: Path,
    replay_bs: int | None = None,
    eval_no_miss: bool = False,
    eval_early_stop: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "MASTER_PORT",
        "RERANK50_SOURCE_BINDING",
        "COLLAB_PROJ_LR_DECAY_MODE",
        "COLLAB_PROJ_LR_MIN_RATIO",
        "PYTHONHOME",
        "LIGHTGCN_PRETRAIN_PATH",
        "DISABLE_VERSION_CHECK",
        "DISABLE_ITEM_INJECTION",
        "DISABLE_COLLABORATIVE",
        "ZERO_ITEM_INTERLEAVE_PAYLOAD",
        "ZERO_USER_INTERLEAVE_PAYLOAD",
    ):
        env.pop(key, None)

    graph_data_root = "/workspace/users/luozihuan/data/ms/data_ms"
    env.update(
        CUDA_VISIBLE_DEVICES="2",
        NPROC_PER_NODE="1",
        FORCE_TORCHRUN="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONPATH=str(LLF_SRC),
        GRAPH_DATA_ROOT=graph_data_root,
        GRAPH_ADJ_PATH=f"{graph_data_root}/norm_adj.pt",
        GRAPH_META_PATH=f"{graph_data_root}/norm_adj.meta.json",
        ITEM_TEXTS_PATH=f"{graph_data_root}/movie_descriptions.dat",
        NEGATIVE_SAMPLING_TARGETS_PATH=f"{graph_data_root}/ml1m_loo_18120_interleave_only.json",
        LIGHTGCN_TRAIN_SOURCE="pretrained",
        DISABLE_AUTO_INTERLEAVE_WRAPPER_INSERTION="0",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        ALLOW_PAIRED_ANCHOR_TRAJ_REUSE="1",
        COLLAB_PROJ_MAX_GRAD_NORM="0.15",
        COLLAB_PROJ_CLIP_START_STEP="200",
        COLLAB_PROJ_WEIGHT_DECAY="0.01",
        EVAL_NO_MISS_RECOVERY="1" if eval_no_miss else "0",
        EVAL_EARLY_STOP_ON_QUERY="1" if eval_early_stop else "0",
        EVAL_FAST_WRAPPER_SCAN="1" if eval_early_stop else "0",
        EVAL_DECODE_BACKEND="eager",
        PAIRED_REPLAY_TWO_PASS="1",
        RECOMMENDATION_ITEM_NORM_MODE="mean_norm",
        HF_DATASETS_CACHE=str(Path(arm_dir) / "datasets_cache"),
        TOKENIZERS_PARALLELISM="false",
        WANDB_DISABLED="true",
        WANDB_MODE="offline",
        PYTHONUNBUFFERED="1",
    )
    if replay_bs is not None:
        env["RECOMMENDATION_EVAL_REPLAY_BATCH_SIZE"] = str(replay_bs)
    else:
        env.pop("RECOMMENDATION_EVAL_REPLAY_BATCH_SIZE", None)
    return env


def run_cli(cmd: str, cfg: dict[str, Any], cfg_path: Path, log_path: Path, env: dict[str, str]) -> None:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    t0 = time.time()
    with log_path.open("w") as log:
        rc = subprocess.run([CLI, cmd, str(cfg_path)], stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env).returncode
    if rc != 0:
        tail = log_path.read_text()[-3000:] if log_path.is_file() else ""
        raise RuntimeError(f"{cmd} failed rc={rc}; see {log_path}\n{tail}")
    print(f"[{cmd}] {cfg_path.parent.parent.name}/{cfg_path.name} done in {(time.time() - t0) / 60:.1f}m", flush=True)


def train_cfg(bundle_path: str, bundle_sha: str) -> dict[str, Any]:
    arm_dir = OUT / ARM
    cfg = yaml.safe_load(ON_BASE_STAGE3.read_text())
    cfg.update(
        **SHARED_LOCKED,
        output_dir=str(arm_dir / "stage3"),
        run_name="fullrank_sasrec_fullce_gpu2_a2_meannorm_t006_strong_3ep_stage3",
        cf_embeddings_path=bundle_path,
        cf_embeddings_sha256=bundle_sha,
        generated_replay_trajectory_dir=str(ON_TRAJ.resolve()),
        collab_proj_learning_rate=2.0e-3,
        enable_interleave_tokens=True,
        enable_gnn_injection=True,
        enable_item_token_injection=True,
        enable_user_token_injection=True,
        sasrec_evidence_mode="own_state",
        collab_proj_arch="linear_ln_rms_4tok",
        generated_replay_paired_ce=True,
        generated_replay_paired_ce_beta=0.60,
        generated_replay_paired_ce_gamma=0.45,
        generated_replay_paired_ce_margin=0.30,
    )
    return cfg


def export_cfg() -> dict[str, Any]:
    arm_dir = OUT / ARM
    cfg = yaml.safe_load(ON_BASE_EXPORT.read_text())
    cfg.update(
        model_name_or_path=str(STAGE1),
        adapter_name_or_path=str(arm_dir / "stage3"),
        export_dir=str(arm_dir / "exports/ep3_final"),
    )
    return cfg


def eval_cfg(tag: str, saved_preds: Path | None = None, mode: str = "correct") -> dict[str, Any]:
    arm_dir = OUT / ARM
    cfg = yaml.safe_load(ON_BASE_EVAL.read_text())
    cfg.update(
        model_name_or_path=str(arm_dir / "exports/ep3_final"),
        save_dir=str(arm_dir / "evals" / tag),
        overwrite_output_dir=True,
        eval_dataset="ml1m_loo_test",
        max_samples=6040,
        batch_size=BS,
        max_new_tokens=2048,
        seed=42,
    )
    if saved_preds is not None:
        cfg["recommendation_eval_predictions_path"] = str(saved_preds)
    if mode == "none":
        cfg["recommendation_eval_evidence_intervention"] = "none"
    elif mode == "shuffle":
        cfg["recommendation_eval_payload_override"] = "shuffle"
    elif mode != "correct":
        raise ValueError(f"Unknown eval mode {mode}")
    return cfg


def latest_ckpt(d: Path) -> Path | None:
    cks = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return cks[-1] if cks else None


def run_train(bundle_path: str, bundle_sha: str) -> None:
    arm_dir = OUT / ARM
    stage3_dir = arm_dir / "stage3"
    marker = arm_dir / "stage3.complete"
    if marker.exists():
        print(f"[train] {ARM} already complete", flush=True)
        return
    state("RUNNING", arm=ARM, step="train_gpu2")
    cfg = train_cfg(bundle_path, bundle_sha)
    ck = latest_ckpt(stage3_dir) if stage3_dir.is_dir() else None
    if ck is not None:
        ts_path = ck / "trainer_state.json"
        if ts_path.is_file() and json.loads(ts_path.read_text()).get("should_training_stop", False):
            raise RuntimeError(f"Refusing to resume finished checkpoint {ck}")
        cfg["resume_from_checkpoint"] = str(ck)
        print(f"[train] {ARM} resuming from {ck} on GPU 2", flush=True)
    else:
        print(f"[train] {ARM} starting fresh 3.0 ep on GPU 2 (mean_norm, T=0.06, ce_w=0.10, lr=3e-4/5e-5, cosine)", flush=True)
    env = base_env(arm_dir)
    env["MS35_TRAINABLE_AUDIT_PATH"] = str(arm_dir / "stage3_trainable.json")
    run_cli("train", cfg, arm_dir / "configs/train_stage3.yaml", arm_dir / "train_stage3.log", env)
    marker.write_text(dt.datetime.now(dt.timezone.utc).isoformat() + "\n")


def run_export() -> None:
    arm_dir = OUT / ARM
    merged = arm_dir / "exports/ep3_final"
    if (merged / "model.safetensors").is_file() and (merged / "export_verification.json").is_file():
        return
    state("RUNNING", arm=ARM, step="export_ep3_final")
    run_cli("export", export_cfg(), arm_dir / "configs/export_ep3_final.yaml", arm_dir / "export_ep3_final.log", base_env(arm_dir))


def run_eval(tag: str, mode: str = "correct", saved_preds: Path | None = None) -> Path:
    arm_dir = OUT / ARM
    save_dir = arm_dir / "evals" / tag
    preds = save_dir / "generated_predictions.jsonl"
    res_json = save_dir / "results.json"
    if preds.is_file() and (save_dir / "all_results.json").is_file() and sum(1 for l in preds.open() if l.strip()) == 6040:
        return preds
    state("RUNNING", arm=ARM, step=tag)
    cfg = eval_cfg(tag, saved_preds=saved_preds, mode=mode)
    replay_bs = REPLAY_BS if saved_preds is not None else None
    run_cli(
        "eval",
        cfg,
        arm_dir / "configs" / f"eval_{tag}.yaml",
        arm_dir / "evals" / f"{tag}.log",
        base_env(arm_dir, replay_bs=replay_bs, eval_no_miss=True, eval_early_stop=True),
    )
    cnt = sum(1 for l in preds.open() if l.strip())
    if cnt != 6040:
        raise RuntimeError(f"{ARM}/{tag}: expected 6040 rows, got {cnt}")
    if res_json.is_file():
        r = json.loads(res_json.read_text())
        miss_cnt = float(r.get("predict_ranking_query_missing_count", -1))
        exc_cnt = float(r.get("predict_ranking_row_exception_count", -1))
        print(
            f"[eval:{ARM}/{tag}] N@20={r.get('predict_ranking_ndcg@20', 0):.4f} "
            f"HR@1={r.get('predict_ranking_hr@1', 0):.4f} miss={miss_cnt} exc={exc_cnt} "
            f"tier2={r.get('predict_no_miss_tier2_step3_header_anchored', 0)} "
            f"tier3_regen={r.get('predict_no_miss_tier3_regenerated', 0)} "
            f"tier3_fb={r.get('predict_no_miss_tier3_deterministic_fallback', 0)}",
            flush=True,
        )
        if exc_cnt != 0.0 or miss_cnt != 0.0:
            raise RuntimeError(f"{ARM}/{tag}: zero-miss invariant failed: miss={miss_cnt}, exc={exc_cnt}")
    return preds


def load_ranks(path: Path):
    rows = [json.loads(l) for l in Path(path).open() if l.strip()]
    ranks = np.full(len(rows), np.inf)
    exc = 0
    item_cnts, user_cnts = [], []
    for i, r in enumerate(rows):
        if "ranking_target_item_rank" in r:
            if r.get("ranking_query_available") and r.get("ranking_target_item_rank") is not None:
                ranks[i] = float(r["ranking_target_item_rank"])
                diag = r.get("ranking_evidence_payload_diagnostics") or {}
                if "item" in diag:
                    item_cnts.append(int(diag["item"]["count"]))
                if "user" in diag:
                    user_cnts.append(int(diag["user"]["count"]))
            if r.get("ranking_error"):
                exc += 1
        elif r.get("rank") is not None:
            ranks[i] = float(r["rank"])
    tok = dict(
        item_med=float(np.median(item_cnts)) if item_cnts else 0.0,
        user_med=float(np.median(user_cnts)) if user_cnts else 0.0,
    )
    return ranks, np.isfinite(ranks), exc, tok


def metrics(ranks, valid):
    r = ranks[valid]
    g = 1.0 / np.log2(r + 1.0)
    out = dict(valid=int(valid.sum()), total=int(len(ranks)), mean_rank=float(r.mean()), mrr=float((1.0 / r).mean()))
    for k in (1, 5, 10, 20, 50):
        out[f"ndcg{k}"] = float(np.where(r <= k, g, 0.0).mean())
        out[f"hr{k}"] = float((r <= k).mean())
    return out


def bucket_metrics(ranks, valid) -> dict[str, Any]:
    freq = Counter()
    for row in json.loads(TRAIN_18120.read_text()):
        freq[int(row["target_item"].split("#", 1)[0])] += 1
    test_rows = json.loads(TEST_JSON.read_text())
    buckets = {"cold(0..5)": [], "mid(6..20)": [], "warm(>20)": []}
    for i, row in enumerate(test_rows):
        f = freq[int(row["target_item"].split("#", 1)[0])]
        bk = "cold(0..5)" if f <= 5 else ("mid(6..20)" if f <= 20 else "warm(>20)")
        buckets[bk].append(i)
    out = {}
    for bk, idxs in buckets.items():
        mask = np.zeros(len(ranks), dtype=bool)
        mask[idxs] = True
        m = metrics(ranks, valid & mask)
        out[bk] = dict(n=len(idxs), ndcg20=m["ndcg20"], ndcg10=m["ndcg10"], hr1=m["hr1"], hr20=m["hr20"], mrr=m["mrr"])
    return out


def paired(ra, rb, valid, k=20, n_boot=10000):
    a, b = ra[valid], rb[valid]
    ga = 1.0 / a if k == 0 else np.where(a <= k, 1.0 / np.log2(a + 1.0), 0.0)
    gb = 1.0 / b if k == 0 else np.where(b <= k, 1.0 / np.log2(b + 1.0), 0.0)
    d = ga - gb
    rng = np.random.default_rng(42)
    est = np.concatenate([d[rng.integers(0, len(d), size=(100, len(d)))].mean(axis=1) for _ in range(n_boot // 100)])
    lo, hi = float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))
    return dict(delta=float(d.mean()), ci95=[lo, hi], sig=bool(lo > 0 or hi < 0), n=int(len(d)))


def update_summary():
    candidates = [
        (f"{ARM}_correct", OUT / ARM / "evals/test6040_correct/generated_predictions.jsonl"),
        (f"{ARM}_none", OUT / ARM / "evals/test6040_none/generated_predictions.jsonl"),
        (f"{ARM}_shuffle", OUT / ARM / "evals/test6040_shuffle/generated_predictions.jsonl"),
    ]
    for nm, p in REF_PREDS.items():
        candidates.append((nm, p))

    R = {nm: load_ranks(p) for nm, p in candidates if Path(p).is_file()}
    summary = dict(
        updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        item_norm_mode="mean_norm",
        full_item_ce_temperature=0.06,
        full_item_ce_loss_weight=0.10,
        learning_rate=3.0e-4,
        lora_learning_rate=5.0e-5,
        lr_scheduler_type="cosine",
        metrics={
            k: dict(**metrics(v[0], v[1]), buckets=bucket_metrics(v[0], v[1]), row_exceptions=v[2], tok=v[3])
            for k, v in R.items()
        },
        comparisons={},
    )
    base = f"{ARM}_correct"
    if base in R:
        for other in list(R):
            if other == base:
                continue
            m = R[base][1] & R[other][1]
            summary["comparisons"][f"{base}_vs_{other}"] = {
                f"ndcg{k}" if k else "mrr": paired(R[base][0], R[other][0], m, k)
                for k in (1, 5, 10, 20, 0)
            }
    atomic_write(OUT / "summary_6040.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def run_dry_run() -> None:
    bundle_path, bundle_sha = load_cf_bundle_meta()
    if not Path(bundle_path).is_file():
        raise FileNotFoundError(f"Missing CF bundle: {bundle_path}")
    for d in (STAGE1, ON_TRAJ, LLF_SRC):
        if not d.is_dir():
            raise FileNotFoundError(f"Missing directory: {d}")
    for f in (Path(CLI), ON_BASE_STAGE3, ON_BASE_EXPORT, ON_BASE_EVAL, TRAIN_18120, TEST_JSON, *REF_PREDS.values()):
        if not f.is_file():
            raise FileNotFoundError(f"Missing file: {f}")

    tc = train_cfg(bundle_path, bundle_sha)
    ec = export_cfg()
    vc = eval_cfg("test6040_correct", mode="correct")
    assert float(tc["full_item_ce_loss_weight"]) == 0.10
    assert float(tc["learning_rate"]) == 3.0e-4
    assert float(tc["lora_learning_rate"]) == 5.0e-5
    assert float(tc["full_item_ce_temperature"]) == 0.06
    assert tc["lr_scheduler_type"] == "cosine"
    assert int(tc["gradient_accumulation_steps"]) == 4
    for cfg in (tc, ec, vc):
        yaml.safe_dump(cfg, sort_keys=False)

    env_tr = base_env(OUT / ARM)
    env_ev = base_env(OUT / ARM, eval_no_miss=True, eval_early_stop=True)
    assert env_tr.get("CUDA_VISIBLE_DEVICES") == "2"
    assert env_tr.get("NPROC_PER_NODE") == "1"
    assert env_tr.get("FORCE_TORCHRUN") == "0"
    assert env_ev.get("CUDA_VISIBLE_DEVICES") == "2"
    assert env_ev.get("NPROC_PER_NODE") == "1"
    assert env_ev.get("FORCE_TORCHRUN") == "0"
    assert env_ev.get("EVAL_EARLY_STOP_ON_QUERY") == "1"
    assert env_ev.get("EVAL_FAST_WRAPPER_SCAN") == "1"
    assert env_ev.get("EVAL_DECODE_BACKEND") == "eager"
    assert env_tr.get("PAIRED_REPLAY_TWO_PASS") == "1"
    assert env_tr.get("RECOMMENDATION_ITEM_NORM_MODE") == "mean_norm"

    print(
        f"[DRY-RUN OK] arm={ARM} gpu={env_tr['CUDA_VISIBLE_DEVICES']} accum={tc['gradient_accumulation_steps']} "
        f"norm={env_tr['RECOMMENDATION_ITEM_NORM_MODE']} two_pass={env_tr['PAIRED_REPLAY_TWO_PASS']} "
        f"eval_early_stop={env_ev['EVAL_EARLY_STOP_ON_QUERY']} fast_scan={env_ev['EVAL_FAST_WRAPPER_SCAN']} "
        f"ce_w={tc['full_item_ce_loss_weight']} rec_lr={tc['learning_rate']} lora_lr={tc['lora_learning_rate']} "
        f"temp={tc['full_item_ce_temperature']} sched={tc['lr_scheduler_type']} refs={len(REF_PREDS)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        run_dry_run()
        return

    lock = (OUT / "controller.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another controller is running", flush=True)
        return
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be '2', got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")

        bundle_path, bundle_sha = load_cf_bundle_meta()
        print(f"[Init] {ARM} | gpu=2 | bundle={bundle_path} sha256={bundle_sha[:16]}... | ce_w=0.10 rec_lr=3e-4 lora_lr=5e-5 T=0.06", flush=True)

        run_train(bundle_path, bundle_sha)
        run_export()
        pc = run_eval("test6040_correct", mode="correct")
        run_eval("test6040_none", mode="none", saved_preds=pc)
        run_eval("test6040_shuffle", mode="shuffle", saved_preds=pc)

        state("RUNNING", step="summary")
        summary = update_summary()
        a2_n20 = summary["metrics"].get(f"{ARM}_correct", {}).get("ndcg20")
        none_n20 = summary["metrics"].get(f"{ARM}_none", {}).get("ndcg20")
        shuf_n20 = summary["metrics"].get(f"{ARM}_shuffle", {}).get("ndcg20")
        state(
            "COMPLETE",
            a2_meannorm_t006_strong_ndcg20=a2_n20,
            a2_meannorm_t006_strong_none_ndcg20=none_n20,
            a2_meannorm_t006_strong_shuffle_ndcg20=shuf_n20,
            summary=str(OUT / "summary_6040.json"),
        )
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        state("FAILED", error=f"{type(exc).__name__}: {str(exc)[:1500]}")
        raise


if __name__ == "__main__":
    main()
