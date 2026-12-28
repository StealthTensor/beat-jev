"""Scores a model the way post 1 scored Jev: how much winning chance does its move throw away?"""
from __future__ import annotations

import random
import statistics as stats
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from beat.encode import MOVES, as_arrays, legal_numbers
from beat.overlap import boards_along

BLUNDER, BEST, BOOTSTRAPS = 15.0, 0.5, 2000  # all three as in post 1
Model = Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]


@dataclass(frozen=True)
class Exam:
    """Positions ready for a model, with the cost of every legal move."""

    squares: Tensor
    state: Tensor
    legal: Tensor  # (positions, 4096)
    cost: Tensor  # (positions, 4096) winning chance lost


def prepare(items: list[dict], device: str) -> Exam:
    """`items` as in the test set. Moves may be written as SAN or as UCI."""
    boards = [boards_along(item["moves"])[-1] for item in items]
    squares, state = as_arrays(boards)
    legal = torch.zeros(len(items), MOVES, dtype=torch.bool)
    cost = torch.zeros(len(items), MOVES)
    for row, (board, item) in enumerate(zip(boards, items)):
        best = max(item["worth"].values())
        for number, move in legal_numbers(board).items():
            worth = item["worth"].get(move.uci(), item["worth"].get(board.san(move)))
            if worth is None:
                raise ValueError(f"no verdict for {move.uci()} in {board.fen()}")
            legal[row, number], cost[row, number] = True, best - worth
    put = lambda array: torch.from_numpy(array.copy()).long().to(device)
    return Exam(put(squares), put(state), legal.to(device), cost.to(device))


@torch.no_grad()
def losses(model: Model, exam: Exam, batch_size: int = 256) -> list[float]:
    """Winning chance lost on each position by the model's favourite legal move."""
    lost = []
    for rows in torch.arange(len(exam.squares), device=exam.squares.device).split(batch_size):
        scores, _ = model(exam.squares[rows], exam.state[rows])
        choice = scores.float().masked_fill(~exam.legal[rows], -torch.inf).argmax(1)
        lost += exam.cost[rows].gather(1, choice[:, None]).squeeze(1).tolist()
    return lost


def summary(lost: list[float]) -> dict[str, float]:
    share = lambda test: 100 * sum(map(test, lost)) / len(lost)
    return {"loss": stats.mean(lost), "blunders": share(lambda v: v >= BLUNDER), "best": share(lambda v: v < BEST)}


def interval(lost: list[float], measure: Callable[[list[float]], float] = stats.mean) -> tuple[float, float]:
    """95% range from redrawing the positions."""
    rng = random.Random(0)
    draws = sorted(measure(rng.choices(lost, k=len(lost))) for _ in range(BOOTSTRAPS))
    return draws[int(0.025 * BOOTSTRAPS)], draws[int(0.975 * BOOTSTRAPS)]
