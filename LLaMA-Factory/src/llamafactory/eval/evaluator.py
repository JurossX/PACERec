# Copyright 2025 the LlamaFactory team.
#
# This code is inspired by the Dan's test library.
# https://github.com/hendrycks/test/blob/master/evaluate_flan.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MIT License
#
# Copyright (c) 2020 Dan Hendrycks
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm, trange
from transformers.utils import cached_file

from ..data import get_template_and_fix_tokenizer
from ..extras.constants import CHOICES, SUBJECTS
from ..extras import logging
from ..extras.misc import get_device_count
from ..hparams import TrainingArguments, get_eval_args
from ..model import load_model, load_tokenizer
from ..train.sft import run_sft
from .template import get_eval_template


if TYPE_CHECKING:
    from numpy.typing import NDArray


logger = logging.get_logger(__name__)


def _safe_load_json(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning_rank0(f"Failed to load JSON from {path}: {exc}")
        return {}


def _build_recommendation_metrics_from_predictions(prediction_path: str, query_failure_policy: str = "zero") -> Dict[str, float]:
    if query_failure_policy not in ("zero", "exclude"):
        raise ValueError("query_failure_policy must be zero or exclude.")
    if not os.path.exists(prediction_path):
        return {}

    numeric_lists: Dict[str, List[float]] = {
        **{f"ranking_{metric}@{k}": [] for k in (10, 20, 50) for metric in ("hit", "ndcg")},
        "ranking_user_rating_ge3_ndcg@10": [],
        "ranking_user_rating_ge3_ndcg@20": [],
    }
    query_available_count = 0
    query_missing_count = 0
    row_count = 0

    try:
        with open(prediction_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                row = json.loads(line)
                if not isinstance(row, dict):
                    continue

                row_count += 1
                query_available = bool(row.get("ranking_query_available", False))
                if query_available:
                    query_available_count += 1
                else:
                    query_missing_count += 1
                if not query_available and query_failure_policy == "exclude":
                    continue

                for key in numeric_lists.keys():
                    value = row.get(key, None)
                    if isinstance(value, (int, float)):
                        numeric_lists[key].append(float(value))
    except Exception as exc:
        logger.warning_rank0(
            "Failed to build recommendation metrics from generated predictions "
            f"at {prediction_path}: {exc}"
        )
        return {}

    if row_count == 0:
        return {}
    if query_failure_policy == "exclude" and query_available_count == 0:
        raise ValueError("No valid generated ranking queries; evaluation cannot be scored.")

    metrics: Dict[str, float] = {
        "predict_ranking_query_available_count": float(query_available_count),
        "predict_ranking_query_missing_count": float(query_missing_count),
        "predict_ranking_query_missing_rate": float(query_missing_count / max(row_count, 1)),
        "predict_samples": float(row_count),
        "predict_ranking_excludes_missing_queries": float(query_failure_policy == "exclude"),
        "predict_ranking_attempted_count": float(row_count),
        "predict_ranking_evaluated_count": float(query_available_count if query_failure_policy == "exclude" else row_count),
        "predict_ranking_excluded_count": float(query_missing_count if query_failure_policy == "exclude" else 0),
    }
    for key, values in numeric_lists.items():
        if values:
            metrics[f"predict_{key}"] = float(np.mean(values))

    return metrics


def _save_recommendation_eval_summary(save_dir: str, query_failure_policy: str = "zero") -> None:
    all_results_path = os.path.join(save_dir, "all_results.json")
    generated_predictions_path = os.path.join(save_dir, "generated_predictions.jsonl")
    results_json_path = os.path.join(save_dir, "results.json")
    results_log_path = os.path.join(save_dir, "results.log")

    merged_metrics = _safe_load_json(all_results_path)
    fallback_metrics = _build_recommendation_metrics_from_predictions(generated_predictions_path, query_failure_policy)
    ranking_metric_keys = {
        key
        for key in fallback_metrics.keys()
        if key.startswith("predict_ranking_") or key == "predict_samples"
    }
    for key, value in fallback_metrics.items():
        if key in ranking_metric_keys:
            merged_metrics[key] = value
        else:
            merged_metrics.setdefault(key, value)

    if not merged_metrics:
        logger.warning_rank0(
            "Recommendation eval finished but no metrics were found in either all_results.json "
            "or generated_predictions.jsonl. Skipping recommendation summary export."
        )
        return

    ranking_first_keys = [
        "predict_ranking_ndcg@10",
        "predict_ranking_ndcg@20",
        "predict_ranking_user_rating_ge3_ndcg@10",
        "predict_ranking_user_rating_ge3_ndcg@20",
        "predict_ranking_query_available_count",
        "predict_ranking_query_missing_count",
        "predict_ranking_query_missing_rate",
        "predict_ranking_positive_empty_count",
        "predict_ranking_user_rating_ge3_positive_empty_count",
    ]
    selected_keys = [key for key in ranking_first_keys if key in merged_metrics]
    remaining_predict_keys = sorted(
        key for key in merged_metrics.keys() if key.startswith("predict_") and key not in set(selected_keys)
    )
    ordered_keys = selected_keys + remaining_predict_keys

    score_info = "\n".join(f"{key}: {merged_metrics[key]}" for key in ordered_keys)
    if not score_info:
        score_info = "No `predict_*` recommendation metrics were found."

    with open(results_json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(merged_metrics, f, indent=2, ensure_ascii=False)

    with open(results_log_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(score_info + "\n")

    timestamp_label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    metrics_history_dir = os.path.join(save_dir, "metrics_history")
    os.makedirs(metrics_history_dir, exist_ok=True)
    timestamped_results_path = os.path.join(
        metrics_history_dir, f"recommendation_metrics_{timestamp_label}.json"
    )
    timestamped_log_path = os.path.join(
        metrics_history_dir, f"recommendation_metrics_{timestamp_label}.log"
    )
    with open(timestamped_results_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(merged_metrics, f, indent=2, ensure_ascii=False)
    with open(timestamped_log_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(score_info + "\n")

    if merged_metrics != _safe_load_json(all_results_path):
        with open(all_results_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(merged_metrics, f, indent=2, ensure_ascii=False)

    logger.info_rank0(f"Saved recommendation eval summary to {results_json_path}")
    logger.info_rank0(f"Saved recommendation eval log to {results_log_path}")
    logger.info_rank0(
        f"Saved timestamped recommendation metrics to {timestamped_results_path} and {timestamped_log_path}"
    )
    logger.info_rank0("\n" + score_info)


class Evaluator:
    def __init__(self, model_args, data_args, eval_args, finetuning_args) -> None:
        self.model_args = model_args
        self.data_args = data_args
        self.eval_args = eval_args
        self.finetuning_args = finetuning_args
        self.tokenizer = load_tokenizer(self.model_args)["tokenizer"]
        self.tokenizer.padding_side = "right"  # avoid overflow issue in batched inference for llama2
        self.template = get_template_and_fix_tokenizer(self.tokenizer, self.data_args)
        self.model = load_model(self.tokenizer, self.model_args, self.finetuning_args)
        self.eval_template = get_eval_template(self.eval_args.lang)
        self.choice_inputs = [self.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in CHOICES]

    @torch.inference_mode()
    def batch_inference(self, batch_input: Dict[str, "torch.Tensor"]) -> List[str]:
        logits = self.model(**batch_input).logits
        lengths = torch.sum(batch_input["attention_mask"], dim=-1)
        word_probs = torch.stack([logits[i, lengths[i] - 1] for i in range(len(lengths))], dim=0)
        choice_probs = torch.nn.functional.softmax(word_probs[:, self.choice_inputs], dim=-1).detach()
        return [chr(ord("A") + offset.item()) for offset in torch.argmax(choice_probs, dim=-1)]

    def eval(self) -> None:
        eval_task = self.eval_args.task.split("_")[0]
        eval_split = self.eval_args.task.split("_")[1]

        mapping = cached_file(
            path_or_repo_id=os.path.join(self.eval_args.task_dir, eval_task),
            filename="mapping.json",
            cache_dir=self.model_args.cache_dir,
            token=self.model_args.hf_hub_token,
        )

        with open(mapping, encoding="utf-8") as f:
            categorys: Dict[str, Dict[str, str]] = json.load(f)

        category_corrects = {subj: np.array([], dtype="bool") for subj in SUBJECTS}
        pbar = tqdm(categorys.keys(), desc="Processing subjects", position=0)
        results = {}
        for subject in pbar:
            dataset = load_dataset(
                path=os.path.join(self.eval_args.task_dir, eval_task),
                name=subject,
                cache_dir=self.model_args.cache_dir,
                download_mode=self.eval_args.download_mode,
                token=self.model_args.hf_hub_token,
                trust_remote_code=self.model_args.trust_remote_code,
            )
            pbar.set_postfix_str(categorys[subject]["name"])
            inputs, outputs, labels = [], [], []
            for i in trange(len(dataset[eval_split]), desc="Formatting batches", position=1, leave=False):
                support_set = (
                    dataset["train"].shuffle().select(range(min(self.eval_args.n_shot, len(dataset["train"]))))
                )
                messages = self.eval_template.format_example(
                    target_data=dataset[eval_split][i],
                    support_set=support_set,
                    subject_name=categorys[subject]["name"],
                )

                input_ids, _ = self.template.encode_oneturn(tokenizer=self.tokenizer, messages=messages)
                inputs.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids)})
                labels.append(messages[-1]["content"])

            for i in trange(
                0, len(inputs), self.eval_args.batch_size, desc="Predicting batches", position=1, leave=False
            ):
                batch_input = self.tokenizer.pad(
                    inputs[i : i + self.eval_args.batch_size], return_attention_mask=True, return_tensors="pt"
                ).to(self.model.device)
                preds = self.batch_inference(batch_input)
                outputs += preds

            corrects = np.array(outputs) == np.array(labels)
            category_name = categorys[subject]["category"]
            category_corrects[category_name] = np.concatenate([category_corrects[category_name], corrects], axis=0)
            category_corrects["Average"] = np.concatenate([category_corrects["Average"], corrects], axis=0)
            results[subject] = {str(i): outputs[i] for i in range(len(outputs))}

        pbar.close()
        self._save_results(category_corrects, results)

    def _save_results(self, category_corrects: Dict[str, "NDArray"], results: Dict[str, Dict[int, str]]) -> None:
        score_info = "\n".join(
            [
                f"{category_name:>15}: {100 * np.mean(category_correct):.2f}"
                for category_name, category_correct in category_corrects.items()
                if len(category_correct)
            ]
        )
        print(score_info)
        if self.eval_args.save_dir is not None:
            os.makedirs(self.eval_args.save_dir, exist_ok=bool(self.eval_args.overwrite_output_dir))
            with open(os.path.join(self.eval_args.save_dir, "results.json"), "w", encoding="utf-8", newline="\n") as f:
                json.dump(results, f, indent=2)

            with open(os.path.join(self.eval_args.save_dir, "results.log"), "w", encoding="utf-8", newline="\n") as f:
                f.write(score_info)


def _run_recommendation_eval(model_args, data_args, eval_args, finetuning_args, generating_args) -> None:
    if finetuning_args.stage != "sft":
        raise ValueError("Recommendation eval currently only supports `stage: sft`.")

    if eval_args.save_dir is None:
        raise ValueError("Recommendation eval requires `save_dir` (or legacy alias `output_dir`).")

    if data_args.eval_dataset is None:
        if data_args.dataset is None:
            raise ValueError("Recommendation eval requires `eval_dataset` or `dataset`.")
        data_args.eval_dataset = list(data_args.dataset)
        logger.warning_rank0(
            "Recommendation eval did not receive `eval_dataset`; falling back to `dataset` for prediction."
        )

    if not bool(getattr(finetuning_args, "enable_recommendation_eval", False)):
        logger.warning_rank0(
            "Recommendation eval is running with `enable_recommendation_eval=false`. "
            "Generation will still run, but ranking top-k / NDCG metrics will not be exported."
        )

    training_args = TrainingArguments(
        output_dir=eval_args.save_dir,
        overwrite_output_dir=bool(eval_args.overwrite_output_dir),
        do_predict=True,
        predict_with_generate=True,
        per_device_eval_batch_size=int(eval_args.batch_size),
        dataloader_num_workers=int(eval_args.dataloader_num_workers),
        remove_unused_columns=False,
        seed=int(eval_args.seed),
        bf16=bool(eval_args.bf16),
        fp16=bool(eval_args.fp16),
        logging_strategy="no",
        save_strategy="no",
        eval_strategy="no",
        report_to=[],
    )
    # Recommendation generation needs the decoder and graph/query modules on
    # the same device. torchrun shards samples, rather than sharding the model.
    model_args.device_map = {"": training_args.device}
    run_sft(model_args, data_args, training_args, finetuning_args, generating_args, callbacks=[])
    if training_args.process_index == 0:
        _save_recommendation_eval_summary(eval_args.save_dir, finetuning_args.recommendation_eval_query_failure_policy)


def run_eval(args: Optional[Dict[str, Any]] = None) -> None:
    model_args, data_args, eval_args, finetuning_args, generating_args = get_eval_args(args)
    if str(eval_args.task).strip().lower() == "recommendation":
        if args is None and get_device_count() > 1 and "LOCAL_RANK" not in os.environ:
            from .. import launcher
            process = subprocess.run([
                sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc_per_node", str(get_device_count()), launcher.__file__,
                "--eval", *sys.argv[1:],
            ])
            raise SystemExit(process.returncode)
        _run_recommendation_eval(model_args, data_args, eval_args, finetuning_args, generating_args)
    else:
        Evaluator(model_args, data_args, eval_args, finetuning_args).eval()
