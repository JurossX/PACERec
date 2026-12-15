"""A reserved token appended only to a causal ranking replay."""

QUERY_TOKEN = "<|query_emb|>"


def query_token_id(tokenizer):
    token_id = tokenizer.get_vocab().get(QUERY_TOKEN)
    if token_id is None or token_id not in tokenizer.all_special_ids:
        raise ValueError(f"{QUERY_TOKEN} must be a registered special token")
    if tokenizer.encode(QUERY_TOKEN, add_special_tokens=False) != [token_id]:
        raise ValueError(f"{QUERY_TOKEN} must encode as one token")
    return token_id


def expand_evidence_tokens(token_ids, anchor, response_start, evidence_token_ids, repeat=4):
    if repeat <= 1 or not evidence_token_ids:
        return list(token_ids), int(anchor)
    if not response_start <= anchor < len(token_ids):
        raise ValueError("Query anchor outside the assistant response")
    targets = {int(tid) for tid in evidence_token_ids if tid is not None}
    expanded = list(token_ids[:response_start])
    new_anchor = -1
    for idx in range(response_start, anchor + 1):
        tid = int(token_ids[idx])
        if tid in targets:
            expanded.extend([tid] * int(repeat))
        else:
            expanded.append(tid)
        if idx == anchor:
            new_anchor = len(expanded) - 1
    if new_anchor < response_start:
        raise ValueError("Failed to remap query anchor after evidence token expansion")
    return expanded, new_anchor


def append_query_readout(token_ids, anchor, response_start, token_id):
    if not response_start <= anchor < len(token_ids):
        raise ValueError("Query anchor outside the assistant response")
    if token_id in token_ids[:anchor + 1]:
        raise ValueError("Unexpected Query token in the original prefix")
    return [*token_ids[:anchor + 1], token_id], anchor + 1
