"""Lets a finished model sit down at post 1's board."""
from __future__ import annotations

import time

import chess
import torch

from beat.encode import as_arrays, legal_numbers
from match.post1 import Decision


class BoardPlayer:
    """One look, one move: no search, no memory of the game, no warnings."""

    def __init__(self, model: torch.nn.Module, name: str, device: str = "cpu") -> None:
        self.name, self._model, self._device = name, model.to(device).eval(), device

    @torch.no_grad()
    def decide(self, board: chess.Board) -> Decision:
        start = time.perf_counter()
        legal = legal_numbers(board)
        inputs = [torch.from_numpy(array.copy()).long().to(self._device) for array in as_arrays([board])]
        scores = self._model(*inputs)[0][0].float()[list(legal)]
        chances = dict(zip(legal.values(), scores.softmax(0).tolist()))
        ranked = {board.san(move): chances[move] for move in sorted(chances, key=lambda move: -chances[move])}
        return Decision(next(iter(ranked)), 1000 * (time.perf_counter() - start), ranked)
