"""DDP handling for the immutable graph loaded independently on each rank."""

import torch


def exclude_static_graph_from_ddp(model: torch.nn.Module) -> list[str]:
    """Keep sparse graph adjacency buffers out of DDP's dense broadcast.

    Call after PEFT wrapping so names include the actual wrapper prefixes.
    Trainable parameters and all other buffers retain their normal DDP sync.
    """
    names = [
        name for name, buffer in model.named_buffers()
        if name.rsplit(".", 1)[-1] == "norm_adj_matrix"
        and buffer.layout != torch.strided
        and not buffer.requires_grad
    ]
    if names:
        ignored = set(getattr(model, "_ddp_params_and_buffers_to_ignore", ()))
        ignored.update(names)
        model._ddp_params_and_buffers_to_ignore = sorted(ignored)
    return names
