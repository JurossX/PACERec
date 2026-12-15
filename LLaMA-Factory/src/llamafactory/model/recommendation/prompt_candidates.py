"""Bind the candidate block in the user turn to the original LightGCN item table."""
import re

import torch


ITEM = "<|item_emb|>"
WRAPPER = "<item_emb>" + ITEM + "</item_emb>"
ENTRY = re.compile(r"(\d+)#(.+) " + re.escape(WRAPPER))
BARE_ENTRY = re.compile(r"(\d+)#([^<>\n]+)")


def pool_lines(text):
    if text.count("<candidate_pool>\n") != 1 or text.count("\n</candidate_pool>") != 1:
        raise ValueError("Expected exactly one complete candidate pool in the user prompt")
    before, body = text.split("<candidate_pool>\n")
    body, after = body.split("\n</candidate_pool>")
    return before, body.split("\n"), after


def parse_pool(text, size, injected):
    before, lines, after = pool_lines(text)
    pattern = ENTRY if injected else BARE_ENTRY
    ids = []
    for line in lines:
        match = pattern.fullmatch(line)
        if match is None:
            raise ValueError(f"Malformed candidate entry for injection={injected}: {line!r}")
        ids.append(int(match[1]))
    if len(ids) != size or len(set(ids)) != size:
        raise ValueError("Incomplete or duplicate candidate pool")
    return ids, before.count(ITEM), after.count(ITEM)


def apply_prompt_candidates(host, input_ids, hidden, boundaries, item_table, enabled):
    tok = host.tokenizer
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    ids_by_row, pos_by_row = [], []
    for row, stop in zip(input_ids.detach().cpu().tolist(), boundaries, strict=True):
        turns = [j for j, token in enumerate(row[:stop]) if token == im_start]
        user_turns = [j for j in turns if tok.decode(row[j+1:j+3], clean_up_tokenization_spaces=False) == "user\n"]
        if len(user_turns) != 1:
            raise ValueError("Candidate input requires exactly one user turn")
        start = user_turns[0] + 3
        end = row.index(im_end, start, stop)
        tokens = row[start:end]
        user_text = tok.decode(tokens, clean_up_tokenization_spaces=False, skip_special_tokens=False)
        ids, before, after = parse_pool(user_text, host.prompt_candidate_pool_size, enabled)
        slots = [start+j for j, token in enumerate(tokens) if token == host.item_emb_id]
        if len(slots) != before + (len(ids) if enabled else 0) + after:
            raise ValueError("Candidate tokenization and payload count disagree")
        ids_by_row.append(ids)
        pos_by_row.append(slots[before:before+len(ids)] if enabled else [])
    if enabled:
        if item_table is None:
            raise RuntimeError("No live graph table for prompt candidate injection")
        item_ids = torch.tensor(ids_by_row, device=item_table.device)
        vectors = host._project_collab_features_for_llm(item_table[item_ids].flatten(0,1), hidden.dtype)
        positions = torch.tensor(pos_by_row, device=hidden.device)
        rows = torch.arange(len(positions), device=hidden.device)[:,None].expand_as(positions)
        hidden = hidden.index_put((rows, positions), vectors.reshape(*positions.shape, -1).to(hidden))
    if getattr(host, "_candidate_prefill_audit", None) is not None:
        for ids, positions in zip(ids_by_row, pos_by_row, strict=True):
            host._candidate_prefill_audit.append(dict(candidate_item_ids=ids, positions=positions))
    return hidden


def displayed_pool(host, tokens):
    # Read only the original user turn, even if the generated answer echoes the candidate list.
    tok = host.tokenizer
    user_header = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    start = next(i + len(user_header) for i in range(len(tokens))
                 if tokens[i:i+len(user_header)] == user_header)
    end = tokens.index(tok.convert_tokens_to_ids("<|im_end|>"), start)
    user_text = tok.decode(tokens[start:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    enabled = bool(host.enable_graph_injection and host.enable_item_token_injection)
    ids, _, _ = parse_pool(user_text, host.prompt_candidate_pool_size, enabled)
    return ids


def pool_scores(queries, item_table, ids):
    if queries.ndim != 2 or ids.ndim != 2 or ids.shape[0] != len(queries) or item_table.ndim != 2:
        raise ValueError("Incompatible candidate batch")
    if queries.shape[1] != 128 or item_table.shape[1] != 128:
        raise ValueError("Expected single-head 128D query and items")
    if ids.min() < 0 or ids.max() >= len(item_table):
        raise ValueError("Displayed movie outside the item table")
    return (queries.float().unsqueeze(1) * item_table[ids].float()).sum(-1)


def pool_labels(ids, targets):
    matches = ids.eq(targets[:, None])
    if not matches.sum(1).eq(1).all():
        raise ValueError("Target must occur exactly once in the displayed pool")
    return matches.long().argmax(dim=1)
