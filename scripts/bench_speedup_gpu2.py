#!/usr/bin/env python3
"""GPU 2 single-GPU speedup benchmark for the 3 env-gated optimizations:
1. EVAL_FAST_WRAPPER_SCAN=1
2. EVAL_DECODE_BACKEND=cuda_graph
3. PAIRED_REPLAY_TWO_PASS=1
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parent
LLF_SRC = RUNS / "fullrank_sasrec_gpu2_a2_balanced_nomiss_3ep_s42/runtime/LLaMA-Factory/src"
CLI = "/workspace/users/luozihuan/data/envs/ms2/bin/llamafactory-cli"

BASE_EVAL_RUN = RUNS / "fullrank_sasrec_fullce_gpu2_meannorm_t006_3ep_s42/a2_paired_fullce_meannorm_t006_3ep"
MODEL_DIR = BASE_EVAL_RUN / "exports/ep3_final"
BASE_EVAL_YAML = BASE_EVAL_RUN / "configs/eval_test6040_correct.yaml"
REF_EVAL_JSONL = RUNS / "eval_speed_bench_gpu2/bs64_base_256/save/generated_predictions.jsonl"

STAGE1 = Path("/workspace/users/luozihuan/data/ms/ms_qwen3.5/runs/qwen35_20261010_062546/stage1_merged")
BUNDLE_META = RUNS / "fullrank_sasrec_fullce_gpu1_ablation_3ep_s42/sasrec_fullce_evidence.meta.json"
ON_TRAJ = RUNS / "lightgcn_on_off_recheck_ep3_s42_20261118/on/trajectories"
ON_BASE_STAGE3 = RUNS / "fullrank_sasrec_own_state_4tok_s42/configs/stage3.yaml"
REF_TRAIN_SUMMARY = RUNS / "train_speed_bench_gpu2/bench_train_summary.json"

GPU = "2"
N_EVAL_SAMPLES = 256
MAX_TRAIN_STEPS = 30
FULL_3EP_STEPS = 3399


def base_env(cache_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "MASTER_PORT", "RERANK50_SOURCE_BINDING", "COLLAB_PROJ_LR_DECAY_MODE",
        "COLLAB_PROJ_LR_MIN_RATIO", "PYTHONHOME", "LIGHTGCN_PRETRAIN_PATH",
        "DISABLE_VERSION_CHECK", "DISABLE_ITEM_INJECTION", "DISABLE_COLLABORATIVE",
        "ZERO_ITEM_INTERLEAVE_PAYLOAD", "ZERO_USER_INTERLEAVE_PAYLOAD",
        "EVAL_EARLY_STOP_ON_QUERY", "EVAL_FAST_WRAPPER_SCAN",
        "EVAL_DECODE_BACKEND", "PAIRED_REPLAY_TWO_PASS",
    ):
        env.pop(key, None)
    graph_data_root = "/workspace/users/luozihuan/data/ms/data_ms"
    env.update(
        CUDA_VISIBLE_DEVICES=GPU,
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
        EVAL_NO_MISS_RECOVERY="1",
        RECOMMENDATION_ITEM_NORM_MODE="mean_norm",
        HF_DATASETS_CACHE=str(cache_dir),
        TOKENIZERS_PARALLELISM="false",
        WANDB_DISABLED="true",
        WANDB_MODE="offline",
        PYTHONUNBUFFERED="1",
    )
    if extra:
        env.update(extra)
    return env


def run_with_gpu_poll(cmd: list[str], log_path: Path, env: dict[str, str]) -> tuple[int, float, int, float]:
    stop_event = threading.Event()
    vram_samples: list[int] = []
    util_samples: list[int] = []

    def poll_gpu() -> None:
        while not stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-i", GPU],
                    text=True,
                ).strip()
                m, u = [int(x.strip()) for x in out.split(",")]
                vram_samples.append(m)
                util_samples.append(u)
            except Exception:
                pass
            stop_event.wait(1.0)

    poller = threading.Thread(target=poll_gpu, daemon=True)
    poller.start()
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as logf:
        rc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env).returncode
    elapsed = time.time() - t0
    stop_event.set()
    poller.join(timeout=3.0)
    peak_vram = max(vram_samples) if vram_samples else 0
    avg_util = round(float(np.mean(util_samples)), 1) if util_samples else 0.0
    return rc, elapsed, peak_vram, avg_util


def load_rows(path: Path, n: int) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) != n:
        raise RuntimeError(f"Expected {n} rows from {path}, got {len(rows)}")
    return rows


def run_eval_arm(name: str, extra_env: dict[str, str], ref_rows: list[dict[str, Any]]) -> dict[str, Any]:
    arm_dir = OUT / name
    save_dir = arm_dir / "save"
    cfg_path = arm_dir / "eval.yaml"
    log_path = arm_dir / "eval.log"
    arm_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(BASE_EVAL_YAML.read_text())
    cfg.update(
        model_name_or_path=str(MODEL_DIR),
        save_dir=str(save_dir),
        overwrite_output_dir=True,
        max_samples=N_EVAL_SAMPLES,
        batch_size=64,
        max_new_tokens=2048,
        seed=42,
    )
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = base_env(arm_dir / "datasets_cache", extra_env)

    print(f"[eval] starting {name} ...", flush=True)
    rc, elapsed, peak_vram, avg_util = run_with_gpu_poll([CLI, "eval", str(cfg_path)], log_path, env)
    preds_path = save_dir / "generated_predictions.jsonl"
    if rc != 0 or not preds_path.is_file():
        tail = log_path.read_text(errors="ignore")[-2000:] if log_path.is_file() else ""
        return {"name": name, "status": "FAILED", "rc": rc, "elapsed_sec": round(elapsed, 2), "tail": tail}

    rows = load_rows(preds_path, len(ref_rows))
    ranks = np.array([float(r["ranking_target_item_rank"]) for r in rows])
    ref_ranks = np.array([float(r["ranking_target_item_rank"]) for r in ref_rows])
    g = np.where(ranks <= 20, 1.0 / np.log2(ranks + 1.0), 0.0)
    rg = np.where(ref_ranks <= 20, 1.0 / np.log2(ref_ranks + 1.0), 0.0)
    exact_match = int((ranks == ref_ranks).sum())
    max_abs_diff = int(np.max(np.abs(ranks - ref_ranks)))
    avg_chars = round(float(np.mean([len(r.get("predict", "")) for r in rows])), 1)

    log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
    cg_matches = re.findall(r"EVAL_DECODE_BACKEND=cuda_graph stats: captures=(\d+) replays=(\d+) fallbacks=(\d+)", log_txt)
    cg_stats = None
    if cg_matches:
        cg_stats = {
            "last_captures": int(cg_matches[-1][0]),
            "last_replays": int(cg_matches[-1][1]),
            "last_fallbacks": int(cg_matches[-1][2]),
        }

    res = {
        "name": name,
        "status": "OK",
        "elapsed_sec": round(elapsed, 2),
        "projected_6040_min": round(elapsed * 6040.0 / N_EVAL_SAMPLES / 60.0, 1),
        "peak_vram_mib": peak_vram,
        "avg_gpu_util_pct": avg_util,
        "ndcg20": float(g.mean()),
        "ref_ndcg20": float(rg.mean()),
        "ndcg20_diff": float(g.mean() - rg.mean()),
        "exact_rank_match": exact_match,
        "exact_rank_match_pct": round(100.0 * exact_match / len(rows), 2),
        "max_abs_rank_diff": max_abs_diff,
        "avg_predict_chars": avg_chars,
        "fast_scan_logged": "EVAL_FAST_WRAPPER_SCAN=1 active" in log_txt,
        "cuda_graph_logged": "EVAL_DECODE_BACKEND=cuda_graph active" in log_txt,
        "cuda_graph_stats": cg_stats,
    }
    print(f"[eval] {name} done: {res['elapsed_sec']}s ({res['projected_6040_min']}m/6040), exact={exact_match}/256, max_diff={max_abs_diff}, vram={peak_vram} MiB", flush=True)
    return res


def run_train_arm(name: str, extra_env: dict[str, str]) -> dict[str, Any]:
    meta = json.loads(BUNDLE_META.read_text())
    bundle_path, bundle_sha = str(Path(meta["path"]).resolve()), str(meta["sha256"])

    arm_dir = OUT / name
    arm_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = arm_dir / "train.yaml"
    log_path = arm_dir / "train.log"

    cfg = yaml.safe_load(ON_BASE_STAGE3.read_text())
    cfg.update(
        model_name_or_path=str(STAGE1),
        output_dir=str(arm_dir / "stage3"),
        run_name=f"speedup_bench_{name}",
        cf_embeddings_path=bundle_path,
        cf_embeddings_sha256=bundle_sha,
        generated_replay_trajectory_dir=str(ON_TRAJ.resolve()),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        max_steps=MAX_TRAIN_STEPS,
        logging_steps=10,
        save_strategy="no",
        overwrite_output_dir=True,
        overwrite_cache=True,
        gradient_checkpointing=True,
        use_reentrant_gc=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lora_learning_rate=5.0e-5,
        learning_rate=3.0e-4,
        collab_proj_learning_rate=2.0e-3,
        full_item_ce_loss_weight=0.10,
        full_item_ce_temperature=0.06,
        warmup_steps=200,
        lr_scheduler_type="cosine",
        generated_replay_batch_across_accumulation=False,
        seed=42,
        cf_backend="sasrec",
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
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = base_env(arm_dir / "datasets_cache", extra_env)

    print(f"[train] starting {name} ...", flush=True)
    rc, elapsed, peak_vram, avg_util = run_with_gpu_poll([CLI, "train", str(cfg_path)], log_path, env)
    if rc != 0:
        tail = log_path.read_text(errors="ignore")[-2000:] if log_path.is_file() else ""
        return {"name": name, "status": "FAILED", "rc": rc, "elapsed_sec": round(elapsed, 2), "peak_vram_mib": peak_vram, "tail": tail}

    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    ts_re = re.compile(
        r"\[INFO\|(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*?Train loss breakdown \(step=(\d+)\): "
        r"total=([0-9.\-]+), lm=([0-9.\-]+), lm_weighted=[0-9.\-]+, bpr=([0-9.\-]+), full_item_ce=([0-9.\-]+)"
    )
    steps = {}
    for m in ts_re.finditer(txt):
        steps[int(m.group(2))] = {
            "ts": dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"),
            "total": float(m.group(3)),
            "lm": float(m.group(4)),
            "bpr": float(m.group(5)),
            "full_item_ce": float(m.group(6)),
        }
    sec_per_step = (steps[30]["ts"] - steps[10]["ts"]).total_seconds() / 20.0
    proj_3ep_hours = round((sec_per_step * FULL_3EP_STEPS) / 3600.0, 2)
    m_p = re.findall(r"'paired_ce_real': '([^']+)', 'paired_ce_zero': '([^']+)'", txt)
    paired_ce_real = float(m_p[-1][0]) if m_p else None
    paired_ce_zero = float(m_p[-1][1]) if m_p else None

    res = {
        "name": name,
        "status": "OK",
        "elapsed_sec": round(elapsed, 2),
        "sec_per_step_10_30": round(sec_per_step, 3),
        "projected_3ep_hours": proj_3ep_hours,
        "peak_vram_mib": peak_vram,
        "avg_gpu_util_pct": avg_util,
        "step30_total_loss": steps[30]["total"],
        "step30_lm_loss": steps[30]["lm"],
        "step30_bpr_loss": steps[30]["bpr"],
        "step30_full_item_ce": steps[30]["full_item_ce"],
        "step30_paired_ce_real": paired_ce_real,
        "step30_paired_ce_zero": paired_ce_zero,
    }
    print(f"[train] {name} done: {res['sec_per_step_10_30']}s/step ({proj_3ep_hours}h/3ep), vram={peak_vram} MiB, loss={res['step30_total_loss']}", flush=True)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ref_rows = load_rows(REF_EVAL_JSONL, N_EVAL_SAMPLES)
    summary: dict[str, Any] = {
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gpu": GPU,
        "eval_results": [],
        "train_results": [],
    }

    def save() -> None:
        summary["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    summary["eval_results"].append(
        run_eval_arm("eval_bs64_stop_fastscan", {"EVAL_EARLY_STOP_ON_QUERY": "1", "EVAL_FAST_WRAPPER_SCAN": "1", "EVAL_DECODE_BACKEND": "eager"}, ref_rows)
    )
    save()

    summary["eval_results"].append(
        run_eval_arm("eval_bs64_stop_fastscan_cg", {"EVAL_EARLY_STOP_ON_QUERY": "1", "EVAL_FAST_WRAPPER_SCAN": "1", "EVAL_DECODE_BACKEND": "cuda_graph"}, ref_rows)
    )
    save()

    summary["train_results"].append(
        run_train_arm("train_bs4_acc4_twopass", {"PAIRED_REPLAY_TWO_PASS": "1"})
    )
    save()
    print("[ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
