"""Lets a finished model sit down at post 1's board."""
from __future__ import annotations

import time

import chess
import torch

from beat.choose import ranked_moves
from match.post1 import Decision


class BoardPlayer:
    """One look, one move: no search, no memory of the game, no warnings."""

    def __init__(self, model: torch.nn.Module, name: str, device: str = "cpu") -> None:
        self.name, self._model, self._device = name, model.to(device).eval(), device

    def decide(self, board: chess.Board) -> Decision:
        start = time.perf_counter()
        ranked = {board.san(move): share for move, share in ranked_moves(self._model, board, self._device).items()}
        return Decision(next(iter(ranked)), 1000 * (time.perf_counter() - start), ranked)
