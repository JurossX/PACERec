# PACERec

Core framework and pipeline scripts for **PACERec** (Qwen3.5-based recommendation with dual-sided collaborative evidence injection, paired counterfactual CE replay, and full-catalog ranking).

## Repository Structure

```text
PACERec/
├── LLaMA-Factory/src/llamafactory/
│   ├── model/recommendation/      # Qwen3.5 recommendation host, SASRec/LightGCN evidence,
│   │                              # paired wrapper insertion, mean_norm scoring, decode graph
│   └── train/sft/                 # Paired replay trainer, early-stop eval, no-miss recovery
├── scripts/
│   ├── build_sasrec_fullce_evidence.py   # Build frozen SASRec (Full CE) evidence bundle
│   ├── run_fullce_ablation_gpu1.py       # Full-CE ablation pipeline
│   ├── run_meannorm_t006_strong_gpu2.py  # Strong optimization + mean_norm (T=0.06) pipeline
│   └── bench_speedup_gpu2.py             # Single-GPU eval/train speedup benchmark
└── configs/
    ├── stage3.yaml                # Stage 3 LoRA + collaborative projection training template
    ├── stage3_export.yaml         # Model export config template
    ├── test600.yaml               # 600-user validation/eval template
    └── full6040.yaml              # Full 6,040-user test evaluation template
```

## Key Environment Switches

- `RECOMMENDATION_ITEM_NORM_MODE=mean_norm`: Mean-normalized item scoring head.
- `PAIRED_REPLAY_TWO_PASS=1`: Memory-bounded 2-pass paired replay (`real` + `zero` without redundant probe pass).
- `EVAL_EARLY_STOP_ON_QUERY=1`: Stop generation per-row once the Step 3 query anchor validates.
- `EVAL_FAST_WRAPPER_SCAN=1`: Fast tail-token prefilter for interleave wrapper insertion during evaluation.
- `EVAL_NO_MISS_RECOVERY=1`: Zero-miss query anchor recovery during evaluation.
