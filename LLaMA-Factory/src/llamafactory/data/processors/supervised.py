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

from collections import defaultdict
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from .processor_utils import greedy_knapsack, infer_seqlen


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer, ProcessorMixin

    from ...hparams import DataArguments
    from ..mm_plugin import AudioInput, ImageInput, VideoInput
    from ..template import Template


logger = logging.get_logger(__name__)


TARGET_ITEM_PATTERN = re.compile(r"^\s*(\d+)\s*#")


def _find_subsequence(sequence: Sequence[int], pattern: Sequence[int], start: int = 0) -> int:
    if not pattern or len(pattern) > len(sequence):
        return -1

    last_start = len(sequence) - len(pattern)
    for index in range(max(0, start), last_start + 1):
        if list(sequence[index : index + len(pattern)]) == list(pattern):
            return index

    return -1


def _mask_interleave_embedding_label_spans(
    input_ids: List[int], labels: List[int], tokenizer: "PreTrainedTokenizer"
) -> None:
    """Mask framework-owned embedding wrappers from LM loss.

    The item/user special tokens are payload slots, not text that the model should
    learn to emit. Their surrounding item-name and reasoning text remains trainable.
    Legacy semantic/collaborative wrappers are kept here for old datasets.
    """

    token_pieces = [
        tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        for token_id in input_ids
    ]
    decoded_text = "".join(token_pieces)
    token_offsets: List[Tuple[int, int]] = []
    decoded_offset = 0
    for token_piece in token_pieces:
        token_start = decoded_offset
        decoded_offset += len(token_piece)
        token_offsets.append((token_start, decoded_offset))

    # The interleave-only SFT stage must not spend LM capacity on either payload
    # wrapper. The special token and both wrapper tags are masked together.
    span_pairs = (
        ("<semantic_embs>", "</semantic_embs>"),
        ("<collab_embs>", "</collab_embs>"),
        ("<item_emb>", "</item_emb>"),
        ("<neighbor_emb>", "</neighbor_emb>"),
    )

    for start_text, end_text in span_pairs:
        search_from = 0
        while search_from < len(decoded_text):
            start_idx = decoded_text.find(start_text, search_from)
            if start_idx < 0:
                break
            end_start = start_idx + len(start_text)
            end_idx = decoded_text.find(end_text, end_start)
            if end_idx < 0:
                break
            span_end = end_idx + len(end_text)
            # Tokenizers may merge the closing item-name '>' with the opening '<' of
            # the embedding wrapper. Mask the whole overlapping token so no part of
            # the framework-owned wrapper receives LM supervision. This may also mask
            # the shared item-name boundary character, which is unavoidable at the
            # tokenizer level and is preferable to training the wrapper prefix.
            for label_idx, (token_start, token_end) in enumerate(token_offsets):
                if token_end > start_idx and token_start < span_end:
                    labels[label_idx] = IGNORE_INDEX
            search_from = span_end


def _encode_supervised_example(
    prompt: Sequence[Dict[str, str]],
    response: Sequence[Dict[str, str]],
    system: Optional[str],
    tools: Optional[str],
    images: Sequence["ImageInput"],
    videos: Sequence["VideoInput"],
    audios: Sequence["AudioInput"],
    template: "Template",
    tokenizer: "PreTrainedTokenizer",
    processor: Optional["ProcessorMixin"],
    cutoff_len: int,
    train_on_prompt: bool,
    mask_history: bool,
) -> Tuple[List[int], List[int], List[List[int]]]:
    # import ipdb; ipdb.set_trace()
    messages = template.mm_plugin.process_messages(prompt + response, images, videos, audios, processor)
    
    # for only one image
    selected_numbers = [] # size: (num_images, num_of_interleave_steps, num_of_interleave_tokens_in_each_step)
    for message in messages:
        if message.get("selected_numbers"):
            for selected_number in message["selected_numbers"][0]:
                selected_numbers.append(selected_number)
            del message["selected_numbers"]
            
    input_ids, labels = template.mm_plugin.process_token_ids([], [], images, videos, audios, tokenizer, processor)
    encoded_pairs = template.encode_multiturn(tokenizer, messages, system, tools)
    total_length = len(input_ids) + (1 if template.efficient_eos else 0)
    if mask_history:
        encoded_pairs = encoded_pairs[::-1]  # high priority for last turns

    for turn_idx, (source_ids, target_ids) in enumerate(encoded_pairs):
        if total_length >= cutoff_len:
            break

        source_len, target_len = infer_seqlen(len(source_ids), len(target_ids), cutoff_len - total_length)
        source_ids = source_ids[:source_len]
        target_ids = target_ids[:target_len]
        total_length += source_len + target_len

        if train_on_prompt:
            source_label = source_ids
        elif template.efficient_eos:
            source_label = [tokenizer.eos_token_id] + [IGNORE_INDEX] * (source_len - 1)
        else:
            source_label = [IGNORE_INDEX] * source_len

        if mask_history and turn_idx != 0:  # train on the last turn only
            target_label = [IGNORE_INDEX] * target_len
        else:
            target_label = target_ids

        if mask_history:  # reversed sequences
            input_ids = source_ids + target_ids + input_ids
            labels = source_label + target_label + labels
        else:
            input_ids += source_ids + target_ids
            labels += source_label + target_label

    if template.efficient_eos:
        input_ids += [tokenizer.eos_token_id]
        labels += [tokenizer.eos_token_id]

    _mask_interleave_embedding_label_spans(input_ids, labels, tokenizer)

    return input_ids, labels, selected_numbers


def _parse_target_item_id(target_item: Any) -> int:
    if target_item is None:
        return -1

    if isinstance(target_item, int):
        return target_item

    if isinstance(target_item, str):
        match = TARGET_ITEM_PATTERN.match(target_item)
        if match:
            return int(match.group(1))

        if target_item.strip().isdigit():
            return int(target_item.strip())

    return -1


def preprocess_supervised_dataset(
    examples: Dict[str, List[Any]],
    template: "Template",
    tokenizer: "PreTrainedTokenizer",
    processor: Optional["ProcessorMixin"],
    data_args: "DataArguments",
) -> Dict[str, List[Any]]:
    # build inputs with format `<bos> X Y <eos>` and labels with format `<ignore> ... <ignore> Y <eos>`
    # for multiturn examples, we only mask the prompt part in each prompt-response pair.
    model_inputs = defaultdict(list)
    for i in range(len(examples["_prompt"])):
        if len(examples["_prompt"][i]) % 2 != 1 or len(examples["_response"][i]) != 1:
            logger.warning_rank0(
                "Dropped invalid example: {}".format(examples["_prompt"][i] + examples["_response"][i])
            )
            continue

        input_ids, labels, selected_numbers = _encode_supervised_example(
            prompt=examples["_prompt"][i],
            response=examples["_response"][i],
            system=examples["_system"][i],
            tools=examples["_tools"][i],
            images=examples["_images"][i] or [],
            videos=examples["_videos"][i] or [],
            audios=examples["_audios"][i] or [],
            template=template,
            tokenizer=tokenizer,
            processor=processor,
            cutoff_len=data_args.cutoff_len,
            train_on_prompt=data_args.train_on_prompt,
            mask_history=data_args.mask_history,
        )
        model_inputs["input_ids"].append(input_ids)
        model_inputs["attention_mask"].append([1] * len(input_ids))
        model_inputs["labels"].append(labels)
        model_inputs["images"].append(examples["_images"][i])
        model_inputs["videos"].append(examples["_videos"][i])
        model_inputs["audios"].append(examples["_audios"][i])
        model_inputs["selected_numbers"].append(selected_numbers)
        model_inputs["user_id"].append(int(examples.get("user_id", [-1] * len(examples["_prompt"]))[i]))
        model_inputs["target_item_id"].append(
            _parse_target_item_id(examples.get("target_item", [None] * len(examples["_prompt"]))[i])
        )
        if "historical_item_seq" in examples:
            # Current record only: never substitute the user's union across training prefixes.
            history = str(examples["historical_item_seq"][i] or "")
            model_inputs["recommendation_history_item_ids"].append(
                sorted({int(value) for value in re.findall(r"(?<!\d)(\d+)\s*#", history)})
            )
        segt_category_labels = examples.get("segt_category_labels", [[]] * len(examples["_prompt"]))[i]
        model_inputs["segt_category_labels"].append(segt_category_labels or [])

    return model_inputs


def preprocess_packed_supervised_dataset(
    examples: Dict[str, List[Any]],
    template: "Template",
    tokenizer: "PreTrainedTokenizer",
    processor: Optional["ProcessorMixin"],
    data_args: "DataArguments",
) -> Dict[str, List[Any]]:
    # TODO: use `position_ids` to achieve packing
    # build inputs with format `<bos> X1 Y1 <eos> <bos> X2 Y2 <eos>`
    # and labels with format `<ignore> ... <ignore> Y1 <eos> <ignore> ... <ignore> Y2 <eos>`
    valid_num = 0
    batch_input_ids, batch_labels, batch_images, batch_videos, batch_audios = [], [], [], [], []
    lengths = []
    length2indexes = defaultdict(list)
    for i in range(len(examples["_prompt"])):
        if len(examples["_prompt"][i]) % 2 != 1 or len(examples["_response"][i]) != 1:
            logger.warning_rank0(
                "Dropped invalid example: {}".format(examples["_prompt"][i] + examples["_response"][i])
            )
            continue

        input_ids, labels, _ = _encode_supervised_example(
            prompt=examples["_prompt"][i],
            response=examples["_response"][i],
            system=examples["_system"][i],
            tools=examples["_tools"][i],
            images=examples["_images"][i] or [],
            videos=examples["_videos"][i] or [],
            audios=examples["_audios"][i] or [],
            template=template,
            tokenizer=tokenizer,
            processor=processor,
            cutoff_len=data_args.cutoff_len - 1,  # reserved for the padding token
            train_on_prompt=data_args.train_on_prompt,
            mask_history=data_args.mask_history,
        )
        length = len(input_ids)
        if length > data_args.cutoff_len:
            logger.warning_rank0(f"Dropped lengthy example with length {length} > {data_args.cutoff_len}.")
        else:
            lengths.append(length)
            length2indexes[length].append(valid_num)
            batch_input_ids.append(input_ids)
            batch_labels.append(labels)
            batch_images.append(examples["_images"][i] or [])
            batch_videos.append(examples["_videos"][i] or [])
            batch_audios.append(examples["_audios"][i] or [])
            valid_num += 1

    model_inputs = defaultdict(list)
    knapsacks = greedy_knapsack(lengths, data_args.cutoff_len - 1)  # reserved for the padding token
    for knapsack in knapsacks:
        packed_input_ids, packed_attention_masks, packed_labels = [], [], []
        packed_images, packed_videos, packed_audios = [], [], []
        for i, length in enumerate(knapsack):
            index = length2indexes[length].pop()
            packed_input_ids += batch_input_ids[index]
            packed_labels += batch_labels[index]
            packed_images += batch_images[index]
            packed_videos += batch_videos[index]
            packed_audios += batch_audios[index]
            if data_args.neat_packing:
                packed_attention_masks += [i + 1] * len(batch_input_ids[index])  # start from 1
            else:
                packed_attention_masks += [1] * len(batch_input_ids[index])

        if len(packed_input_ids) < data_args.cutoff_len:
            pad_length = data_args.cutoff_len - len(packed_input_ids)
            packed_input_ids += [tokenizer.pad_token_id] * pad_length
            packed_labels += [IGNORE_INDEX] * pad_length
            if data_args.neat_packing:
                packed_attention_masks += [0] * pad_length
            else:
                packed_attention_masks += [1] * pad_length  # more efficient flash_attn

        if len(packed_input_ids) != data_args.cutoff_len:
            raise ValueError("The length of packed example should be identical to the cutoff length.")

        model_inputs["input_ids"].append(packed_input_ids)
        model_inputs["attention_mask"].append(packed_attention_masks)
        model_inputs["labels"].append(packed_labels)
        model_inputs["images"].append(packed_images or None)
        model_inputs["videos"].append(packed_videos or None)
        model_inputs["audios"].append(packed_audios or None)
        model_inputs["user_id"].append(-1)
        model_inputs["target_item_id"].append(-1)

    return model_inputs


def print_supervised_dataset_example(example: Dict[str, List[int]], tokenizer: "PreTrainedTokenizer") -> None:
    valid_labels = list(filter(lambda x: x != IGNORE_INDEX, example["labels"]))
    print("input_ids:\n{}".format(example["input_ids"]))
    print("inputs:\n{}".format(tokenizer.decode(example["input_ids"], skip_special_tokens=False)))
    print("label_ids:\n{}".format(example["labels"]))
    print(f"labels:\n{tokenizer.decode(valid_labels, skip_special_tokens=False)}")
