"""Query-conditioned mixture of the LLM query and actually injected SASRec states."""
import torch
from torch import nn
from torch.nn import functional as F


class SASRecGate(nn.Module):
    def __init__(self, hidden_size, dim):
        super().__init__()
        self.selector = nn.Parameter(torch.zeros(dim, hidden_size))
        self.mixture = nn.Parameter(torch.zeros(1, hidden_size))

    @torch.no_grad()
    def reset_parameters(self):
        self.selector.zero_()
        self.mixture.zero_()

    def forward(self, hidden, query, evidence, mask):
        vectors = F.normalize(evidence.float(), dim=-1)
        key = F.linear(hidden.to(self.selector), self.selector).float()
        logits = (vectors * key[:, None]).sum(-1).masked_fill(~mask, -1e9)
        weights = logits.softmax(-1) * mask
        context = F.normalize((vectors * weights[..., None]).sum(1), dim=-1)
        gate = F.linear(hidden.to(self.mixture), self.mixture).float().sigmoid()
        mixed = F.normalize((1 - gate) * query.float() + gate * context, dim=-1)
        return torch.where(mask.any(-1, keepdim=True), mixed, query.float()).to(query.dtype)
