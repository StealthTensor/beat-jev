"""One look at the board, one move: no search, no memory of the game."""
from __future__ import annotations

import chess
import torch

from beat.encode import as_arrays, legal_numbers


@torch.no_grad()
def ranked_moves(model: torch.nn.Module, board: chess.Board, device: str = "cpu") -> dict[chess.Move, float]:
    """Every legal move with the share the model gives it, best first. The shares add up to 1."""
    legal = legal_numbers(board)
    if not legal:
        raise ValueError(f"no legal move in {board.fen()}")
    inputs = [torch.from_numpy(array.copy()).long().to(device) for array in as_arrays([board])]
    scores = model(*inputs)[0][0].float()[list(legal)]
    shares = dict(zip(legal.values(), scores.softmax(0).tolist()))
    return dict(sorted(shares.items(), key=lambda item: -item[1]))
