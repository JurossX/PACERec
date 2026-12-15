# Copyright 2024 HuggingFace Inc., THUDM, and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library and the THUDM's ChatGLM implementation.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/summarization/run_summarization.py
# https://github.com/THUDM/ChatGLM-6B/blob/main/ptuning/main.py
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

import re
from pathlib import Path
import numpy as np
import torch
import Levenshtein
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Optional, Any, List, Set

from importlib.util import find_spec

from ...extras.constants import IGNORE_INDEX
from ...extras.misc import numpify
from ...extras.packages import is_rouge_available

if TYPE_CHECKING:
    from transformers import EvalPrediction, PreTrainedTokenizer

if find_spec("jieba") is not None:
    import jieba  # type: ignore

if find_spec("nltk") is not None:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

if is_rouge_available():
    from rouge_chinese import Rouge


def _resolve_default_item_catalog_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        for file_name in ("movie_descriptions.dat", "ml1m_description.dat"):
            candidate = parent / "data" / file_name
            if candidate.exists():
                return candidate

    return Path("/workspace/users/luozihuan/data/ms/data_ms/movie_descriptions.dat")


ITEM_CATALOG_PATH = _resolve_default_item_catalog_path()
TITLE_YEAR_PATTERN = re.compile(r"\s*\((?:\d{4}(?:/[IVX]+)?)\)\s*$", flags=re.IGNORECASE)
TRAILING_ARTICLE_PATTERN = re.compile(r"^(?P<body>.+),\s*(?P<article>The|A|An)$", flags=re.IGNORECASE)
AKA_PATTERN = re.compile(r"\(\s*a\.k\.a\.\s*(?P<alias>[^)]+)\)", flags=re.IGNORECASE)
PARENTHETICAL_PATTERN = re.compile(r"\([^)]*\)")
STEP3_HEADER_PATTERN = re.compile(r"(?:^|\n)\s*Step\s*3\s*\([^)]*\)\s*:\s*", flags=re.IGNORECASE)


def eval_logit_processor(logits: "torch.Tensor", labels: "torch.Tensor") -> "torch.Tensor":
    r"""
    Computes the token with the largest likelihood to reduce memory footprint.
    """
    if isinstance(logits, (list, tuple)):
        if logits[0].dim() == 3:  # (batch_size, seq_len, vocab_size)
            logits = logits[0]
        else:  # moe models have aux loss
            logits = logits[1]

    if logits.dim() != 3:
        raise ValueError("Cannot process the logits.")

    return torch.argmax(logits, dim=-1)


@dataclass
class ComputeAccuracy:
    r"""
    Computes accuracy and supports `batch_eval_metrics`.
    """

    def _dump(self) -> Optional[Dict[str, float]]:
        result = None
        if hasattr(self, "score_dict"):
            result = {k: float(np.mean(v)) for k, v in self.score_dict.items()}

        self.score_dict = {"accuracy": []}
        return result

    def __post_init__(self):
        self._dump()

    def __call__(self, eval_preds: "EvalPrediction", compute_result: bool = True) -> Optional[Dict[str, float]]:
        preds, labels = numpify(eval_preds.predictions), numpify(eval_preds.label_ids)
        for i in range(len(preds)):
            pred, label = preds[i, :-1], labels[i, 1:]
            label_mask = label != IGNORE_INDEX
            self.score_dict["accuracy"].append(np.mean(pred[label_mask] == label[label_mask]))

        if compute_result:
            return self._dump()


def extract_item_names(text: str) -> str:
    """
    核心提取逻辑：
    1. 截取 <item_name>...</item_name> 之间的内容
    2. 摘出 # 号后面的物品名称（如果没有 #，则保留全部）
    """
    items = extract_step3_item_records(text)
    extracted_names = []

    for item in items:
        name = item["item_name"]
        if name:
            extracted_names.append(name)

    return " ".join(extracted_names)


def extract_step3_item_records(text: str) -> List[Dict[str, str]]:
    step_3_matches = list(STEP3_HEADER_PATTERN.finditer(text))
    if len(step_3_matches) > 0:
        step_3_text = text[step_3_matches[-1].end() :]
    else:
        step_3_text = text

    raw_items = re.findall(r"<item_name>(.*?)</item_name>", step_3_text, flags=re.DOTALL | re.IGNORECASE)
    item_records: List[Dict[str, str]] = []

    for raw_item in raw_items:
        raw_item = raw_item.strip()
        item_id = ""
        item_name = raw_item
        if "#" in raw_item:
            item_id, item_name = raw_item.split("#", 1)

        item_records.append(
            {
                "raw": raw_item,
                "item_id": item_id.strip(),
                "item_name": item_name.strip(),
            }
        )

    return item_records


def extract_primary_step3_item(text: str) -> Dict[str, str]:
    item_records = extract_step3_item_records(text)
    step_3_matches = list(STEP3_HEADER_PATTERN.finditer(text))
    if len(step_3_matches) > 0:
        step_3_text = text[step_3_matches[-1].end() :]
    else:
        step_3_text = text

    primary_record = item_records[0] if len(item_records) > 0 else {"raw": "", "item_id": "", "item_name": ""}
    description_match = re.search(
        r"<item_description>(.*?)</item_description>",
        step_3_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    item_description = description_match.group(1).strip() if description_match is not None else ""

    combined_parts = []
    if primary_record["item_name"]:
        combined_parts.append(primary_record["item_name"])
    if item_description:
        combined_parts.append(item_description)

    return {
        **primary_record,
        "item_description": item_description,
        "combined_text": ". ".join(combined_parts).strip(),
    }


def strip_trailing_year(title: str) -> str:
    title = title.strip()
    while True:
        updated_title = TITLE_YEAR_PATTERN.sub("", title).strip()
        if updated_title == title:
            return updated_title

        title = updated_title


def extract_trailing_year(title: str) -> str:
    matched_year = TITLE_YEAR_PATTERN.search(title.strip())
    if matched_year is None:
        return ""

    matched_text = matched_year.group(0).strip()
    return matched_text[1:-1].strip()


def normalize_title_for_catalog(title: str) -> str:
    title = strip_trailing_year(title)
    matched_article = TRAILING_ARTICLE_PATTERN.match(title)
    if matched_article:
        title = f"{matched_article.group('article')} {matched_article.group('body')}"

    title = title.lower().strip()
    title = re.sub(r"[^a-z0-9]+", " ", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def generate_title_aliases(title: str) -> Set[str]:
    title_without_year = strip_trailing_year(title)
    aliases: Set[str] = set()

    def _add_alias(candidate: str):
        normalized = normalize_title_for_catalog(candidate)
        if normalized:
            aliases.add(normalized)

    _add_alias(title_without_year)

    primary_title = AKA_PATTERN.sub("", title_without_year).strip()
    _add_alias(primary_title)
    _add_alias(PARENTHETICAL_PATTERN.sub("", primary_title).strip())

    for match in AKA_PATTERN.finditer(title_without_year):
        alias_title = match.group("alias").strip()
        _add_alias(alias_title)
        _add_alias(PARENTHETICAL_PATTERN.sub("", alias_title).strip())

    return aliases


@dataclass
class ComputeSimilarity:
    r"""
    Computes text similarity scores and supports `batch_eval_metrics`.

    Wraps the tokenizer into metric functions, used in CustomSeq2SeqTrainer.
    """

    tokenizer: "PreTrainedTokenizer"

    item_catalog_path: Path = field(init=False, default=ITEM_CATALOG_PATH)
    item_id_to_canonical_title: Dict[str, str] = field(init=False, default_factory=dict)
    item_id_to_year: Dict[str, str] = field(init=False, default_factory=dict)
    normalized_alias_to_item_ids: Dict[str, Set[str]] = field(init=False, default_factory=dict)

    def _dump(self) -> Optional[Dict[str, float]]:
        result = None
        if hasattr(self, "score_dict"):
            result = {k: float(np.mean(v)) for k, v in self.score_dict.items()}

        self.score_dict = {
            "rouge-1": [],
            "rouge-2": [],
            "rouge-l": [],
            "bleu-4": [],
            "levenshtein_acc": [],
            "jaccard_sim": [],
            "exact_item_id_acc": [],
            "exact_item_name_acc": [],
            "item_name_resolved_acc": [],
            "item_name_ambiguous_rate": [],
        }
        return result

    def __post_init__(self):
        self._dump()
        self._load_item_catalog()

    def _load_item_catalog(self) -> None:
        if not self.item_catalog_path.exists():
            raise FileNotFoundError(f"MovieLens item catalog not found: {self.item_catalog_path}")

        self.item_id_to_canonical_title = {}
        self.item_id_to_year = {}
        self.normalized_alias_to_item_ids = {}

        with self.item_catalog_path.open("r", encoding="utf-8") as f:
            for raw_line in f:
                parts = raw_line.rstrip("\n").split("::")
                if len(parts) < 2:
                    continue

                item_id = parts[0].strip()
                canonical_title = parts[1].strip()
                if not item_id or not canonical_title:
                    continue

                self.item_id_to_canonical_title[item_id] = canonical_title
                self.item_id_to_year[item_id] = extract_trailing_year(canonical_title)
                for alias in generate_title_aliases(canonical_title):
                    self.normalized_alias_to_item_ids.setdefault(alias, set()).add(item_id)

    def _resolve_item_name_candidates(self, item_name: str) -> List[str]:
        normalized_title = normalize_title_for_catalog(item_name)
        if not normalized_title:
            return []

        candidate_ids = sorted(self.normalized_alias_to_item_ids.get(normalized_title, set()))
        title_year = extract_trailing_year(item_name)
        if title_year:
            year_filtered_ids = [
                item_id for item_id in candidate_ids if self.item_id_to_year.get(item_id, "") == title_year
            ]
            if len(year_filtered_ids) > 0:
                candidate_ids = year_filtered_ids

        return candidate_ids

    def __call__(self, eval_preds: "EvalPrediction", compute_result: bool = True) -> Optional[Dict[str, float]]:
        preds, labels = numpify(eval_preds.predictions), numpify(eval_preds.label_ids)

        preds = np.where(preds != IGNORE_INDEX, preds, self.tokenizer.pad_token_id)
        labels = np.where(labels != IGNORE_INDEX, labels, self.tokenizer.pad_token_id)

        decoded_preds = self.tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)

        pred_item_records = [extract_primary_step3_item(p) for p in decoded_preds]
        label_item_records = [extract_primary_step3_item(l) for l in decoded_labels]
        clean_preds_list = [record.get("combined_text", "") for record in pred_item_records]
        clean_labels_list = [record.get("combined_text", "") for record in label_item_records]

        # 遍历每对预测和标签，计算其他传统指标
        for i, (pred_record, label_record, clean_pred, clean_label) in enumerate(
            zip(pred_item_records, label_item_records, clean_preds_list, clean_labels_list)
        ):
            exact_item_id = (
                pred_record["item_id"] != ""
                and label_record["item_id"] != ""
                and pred_record["item_id"] == label_record["item_id"]
            )
            pred_item_id = pred_record["item_id"]
            label_item_id = label_record["item_id"]
            item_name_candidates: List[str] = []
            item_name_resolved = False
            item_name_ambiguous = False

            if pred_item_id != "":
                item_name_resolved = pred_item_id in self.item_id_to_canonical_title
                exact_item_name = (
                    item_name_resolved
                    and label_item_id != ""
                    and pred_item_id == label_item_id
                )
            else:
                item_name_candidates = self._resolve_item_name_candidates(clean_pred)
                item_name_resolved = len(item_name_candidates) == 1
                item_name_ambiguous = len(item_name_candidates) > 1
                exact_item_name = (
                    item_name_resolved
                    and label_item_id != ""
                    and item_name_candidates[0] == label_item_id
                )

            self.score_dict["exact_item_id_acc"].append(100.0 if exact_item_id else 0.0)
            self.score_dict["exact_item_name_acc"].append(100.0 if exact_item_name else 0.0)
            self.score_dict["item_name_resolved_acc"].append(100.0 if item_name_resolved else 0.0)
            self.score_dict["item_name_ambiguous_rate"].append(100.0 if item_name_ambiguous else 0.0)

            # 计算 Levenshtein Accuracy
            dist = Levenshtein.distance(clean_pred, clean_label)
            max_len = max(len(clean_pred), len(clean_label))
            lev_acc = 1.0 - (dist / max_len) if max_len > 0 else (1.0 if dist == 0 else 0.0)
            self.score_dict["levenshtein_acc"].append(round(lev_acc * 100, 4))

            # 计算 Jaccard Similarity (Token-level)
            pred_tokens = set(jieba.lcut(clean_pred)) if clean_pred else set()
            label_tokens = set(jieba.lcut(clean_label)) if clean_label else set()
            
            intersection = len(pred_tokens.intersection(label_tokens))
            union = len(pred_tokens.union(label_tokens))
            jaccard = (intersection / union) if union > 0 else (1.0 if not pred_tokens and not label_tokens else 0.0)
            self.score_dict["jaccard_sim"].append(round(jaccard * 100, 4))

            # 原有的 ROUGE 和 BLEU 计算
            hypothesis = list(jieba.cut(clean_pred))
            reference = list(jieba.cut(clean_label))

            if len(" ".join(hypothesis).split()) == 0 or len(" ".join(reference).split()) == 0:
                result = {"rouge-1": {"f": 0.0}, "rouge-2": {"f": 0.0}, "rouge-l": {"f": 0.0}}
            else:
                rouge = Rouge()
                scores = rouge.get_scores(" ".join(hypothesis), " ".join(reference))
                result = scores[0]

            for k, v in result.items():
                self.score_dict[k].append(round(v["f"] * 100, 4))

            bleu_score = sentence_bleu([list(clean_label)], list(clean_pred), smoothing_function=SmoothingFunction().method3)
            self.score_dict["bleu-4"].append(round(bleu_score * 100, 4))

        if compute_result:
            return self._dump()
