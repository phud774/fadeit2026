"""UmBERTo encoder + endpoint/width multi-label span head."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

from .labels import LABELS


class SpanClassifier(nn.Module):
    def __init__(self, backbone: str, max_span_width: int = 20, width_dim: int = 64,
                 pretrained: bool = True):
        super().__init__()
        self.encoder = (AutoModel.from_pretrained(backbone) if pretrained
                        else AutoModel.from_config(AutoConfig.from_pretrained(backbone)))
        self.width = nn.Embedding(max_span_width + 1, width_dim)
        self.classifier = nn.Linear(2 * self.encoder.config.hidden_size + width_dim,
                                    len(LABELS))

    def forward(self, input_ids, attention_mask, endpoints):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        batch = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        start = hidden[batch, endpoints[..., 0]]
        end = hidden[batch, endpoints[..., 1]]
        widths = endpoints[..., 2]
        return self.classifier(torch.cat((start, end, self.width(widths)), dim=-1))


def focal_loss(logits, targets, mask, gamma: float = 2.0, alpha: float | None = None):
    if gamma < 0 or alpha is not None and not 0 <= alpha <= 1:
        raise ValueError("invalid focal loss parameters")
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = torch.sigmoid(logits)
    pt = targets * probability + (1 - targets) * (1 - probability)
    loss = ((1 - pt) ** gamma) * bce
    if alpha is not None:
        loss = loss * (alpha * targets + (1 - alpha) * (1 - targets))
    mask = mask.unsqueeze(-1).to(loss.dtype)
    return (loss * mask).sum() / (mask.sum() * logits.shape[-1]).clamp(min=1)
