"""The loss, the optimisers and the learning rate curve. Both candidates use the same ones."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from beat.batches import Batch

SOFTNESS = 3.0  # moves within about 3 points of winning chance share the credit
VALUE_WEIGHT = 0.5
WARMUP, DECAY_FROM = 0.02, 0.5  # shares of the training time


def loss(scores: Tensor, value: Tensor, batch: Batch) -> Tensor:
    """Push the score of good moves up, in proportion to how good Stockfish says they are."""
    goal = (batch.worth / SOFTNESS).masked_fill(~batch.real, -torch.inf).softmax(1)
    chance = scores.log_softmax(1).gather(1, batch.moves)
    best = batch.worth.masked_fill(~batch.real, 0).amax(1) / 100
    return -(goal * chance).sum(1).mean() + VALUE_WEIGHT * F.binary_cross_entropy_with_logits(value, best)


def optimisers(model: nn.Module, kind: str) -> list[torch.optim.Optimizer]:
    trained = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if kind == "language":
        lora = [p for name, p in trained if "lora_" in name]
        rest = [p for name, p in trained if "lora_" not in name]
        return [torch.optim.AdamW([{"params": lora, "lr": 3e-4}, {"params": rest, "lr": 1e-3}], weight_decay=0.0, fused=True)]
    matrices = [p for name, p in trained if name.startswith("blocks.") and p.ndim == 2]
    rest = [p for name, p in trained if not (name.startswith("blocks.") and p.ndim == 2)]
    return [torch.optim.Muon(matrices, lr=0.02, weight_decay=0.0), torch.optim.AdamW(rest, lr=2e-3, weight_decay=0.0, fused=True)]


def rate(progress: float) -> float:
    """Share of the full learning rate at this point (0 to 1) of the training."""
    if progress < WARMUP:
        return max(progress / WARMUP, 0.01)
    return max(1.0 - max(progress - DECAY_FROM, 0.0) / (1 - DECAY_FROM), 0.01)
