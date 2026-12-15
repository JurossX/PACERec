"""Remove response wrappers before collation and LM token-count normalization.

The dataset and prompt IDs stay immutable, so indexed trajectory lookup still
uses the original sample identity. Clean text is retokenized: simply dropping
tokens would also drop the item-name closing '>' when BPE merges it with '<'.
"""
import re

from ...extras.constants import IGNORE_INDEX


_WRAPPERS = re.compile(
    r"<item_emb>.*?</item_emb>|<neighbor_emb>.*?</neighbor_emb>"
    r"|</?(?:item_emb|neighbor_emb)>|<\|(?:item|user)_emb\|>",
    re.DOTALL,
)


def wrapper_pattern(kinds=("item", "user")):
    parts = []
    for kind in kinds:
        wrapper = "item_emb" if kind == "item" else "neighbor_emb"
        parts.append(rf"<{wrapper}>.*?</{wrapper}>|</?{wrapper}>|<\|{kind}_emb\|>")
    return re.compile("|".join(parts) if parts else r"(?!)", re.DOTALL)


def strip_response_wrappers(text, kinds=("item", "user")):
    """Remove only selected wrapper spans; preserve all prose and whitespace."""
    return wrapper_pattern(kinds).sub("", text)


def disabled_injection_kinds(config, *, model=False):
    global_flag = "auto_interleave_wrapper_insertion" if model else "enable_interleave_tokens"
    graph_flag = "enable_graph_injection" if model else "enable_gnn_injection"
    if not bool(getattr(config, global_flag, True)) or not bool(getattr(config, graph_flag, True)):
        return ("item", "user")
    return tuple(kind for kind in ("item", "user")
                 if not bool(getattr(config, f"enable_{kind}_token_injection", True)))


def strip_supervised_response(feature, tokenizer, kinds=("item", "user")):
    """Preserve prompt IDs and project existing label masks onto cleaned text."""
    ids, labels = feature.get("input_ids"), feature.get("labels")
    # Generation-eval labels are a separate sequence, not a teacher-forced input.
    if ids is None or labels is None or len(ids) != len(labels):
        return feature
    active = [i for i, label in enumerate(labels) if label != IGNORE_INDEX]
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    headers = [i + len(header) for i in range(len(ids) - len(header) + 1)
               if list(ids[i:i + len(header)]) == header]
    if not headers:
        raise ValueError("Wrapper-free supervised input requires a Qwen assistant response boundary.")
    assistant_start = headers[-1]
    response_labels = [i for i in active if i >= assistant_start]
    start = response_labels[0] if response_labels else assistant_start
    # A response can begin with a masked wrapper before its first LM label.
    prelude = tokenizer.decode(ids[assistant_start:start], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
    pattern = wrapper_pattern(kinds)
    if pattern.search(prelude):
        start = assistant_start
    text = tokenizer.decode(ids[start:], skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
    matches = list(pattern.finditer(text))
    if not matches:
        return feature
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Response wrapper removal requires a fast tokenizer for label alignment.")
    original = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if original["input_ids"] != list(ids[start:]):
        raise ValueError("Cannot align supervised response tokens to text without changing label masks.")
    supervised = [False] * len(text)
    for label, (left, right) in zip(labels[start:], original["offset_mapping"]):
        if label != IGNORE_INDEX:
            supervised[left:right] = [True] * (right - left)
    keep = [True] * len(text)
    for match in matches:
        keep[match.start():match.end()] = [False] * (match.end() - match.start())
    cleaned = "".join(char for char, retain in zip(text, keep) if retain)
    clean_supervised = [value for value, retain in zip(supervised, keep) if retain]
    encoded = tokenizer(cleaned, add_special_tokens=False, return_offsets_mapping=True)
    clean_labels = [token if any(clean_supervised[left:right]) else IGNORE_INDEX
                    for token, (left, right) in zip(encoded["input_ids"], encoded["offset_mapping"])]
    if pattern.search(tokenizer.decode(encoded["input_ids"], skip_special_tokens=False)):
        raise ValueError("Response wrappers remain after supervised-input cleanup.")
    result = dict(feature)
    result["input_ids"] = list(ids[:start]) + encoded["input_ids"]
    result["labels"] = list(labels[:start]) + clean_labels
    if "attention_mask" in feature:
        if any(value != 1 for value in feature["attention_mask"]):
            raise ValueError("Strip response wrappers before padding or packed attention masks.")
        result["attention_mask"] = [1] * len(result["input_ids"])
    if "position_ids" in feature:
        raise ValueError("Strip response wrappers before position IDs are constructed.")
    return result


class ResponseWrapperFreeCollator:
    def __init__(self, data_collator, tokenizer, kinds=("item", "user")):
        self.data_collator = data_collator
        self.tokenizer = tokenizer
        self.kinds = kinds

    def __call__(self, features):
        return self.data_collator([strip_supervised_response(row, self.tokenizer, self.kinds) for row in features])
