# Copyright 2025 the LlamaFactory team.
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

import os
from dataclasses import dataclass, field
from typing import Literal, Optional

from datasets import DownloadMode


@dataclass
class EvaluationArguments:
    r"""
    Arguments pertaining to specify the evaluation parameters.
    """

    task: str = field(
        metadata={"help": "Name of the evaluation task."},
    )
    task_dir: str = field(
        default="evaluation",
        metadata={"help": "Path to the folder containing the evaluation datasets."},
    )
    batch_size: int = field(
        default=4,
        metadata={"help": "The batch size per GPU for evaluation."},
    )
    per_device_eval_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Backward-compatible alias of `batch_size` for recommendation eval."},
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed to be used with data loaders."},
    )
    lang: Literal["en", "zh"] = field(
        default="en",
        metadata={"help": "Language used at evaluation."},
    )
    n_shot: int = field(
        default=5,
        metadata={"help": "Number of examplars for few-shot learning."},
    )
    save_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Path to save the evaluation results."},
    )
    output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Backward-compatible alias of `save_dir` for recommendation eval."},
    )
    overwrite_output_dir: bool = field(
        default=False,
        metadata={"help": "Whether or not to allow reusing an existing save directory for recommendation eval."},
    )
    bf16: bool = field(
        default=False,
        metadata={"help": "Whether or not to run recommendation eval with bf16 autocast."},
    )
    fp16: bool = field(
        default=False,
        metadata={"help": "Whether or not to run recommendation eval with fp16 autocast."},
    )
    dataloader_num_workers: int = field(
        default=0,
        metadata={"help": "The number of dataloader workers used by recommendation eval."},
    )
    download_mode: DownloadMode = field(
        default=DownloadMode.REUSE_DATASET_IF_EXISTS,
        metadata={"help": "Download mode used for the evaluation datasets."},
    )

    def __post_init__(self):
        if self.per_device_eval_batch_size is not None:
            self.batch_size = int(self.per_device_eval_batch_size)

        if self.output_dir is not None and self.save_dir is None:
            self.save_dir = self.output_dir

        if self.batch_size <= 0:
            raise ValueError("`batch_size` must be positive.")

        if self.dataloader_num_workers < 0:
            raise ValueError("`dataloader_num_workers` must be non-negative.")

        if self.bf16 and self.fp16:
            raise ValueError("`bf16` and `fp16` cannot both be enabled at the same time.")

        if self.save_dir is not None and os.path.exists(self.save_dir) and not self.overwrite_output_dir:
            raise ValueError("`save_dir` already exists, use another one or set `overwrite_output_dir=true`.")
