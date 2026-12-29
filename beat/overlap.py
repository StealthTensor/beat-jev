"""Keeps the test set out of the training data.

A position counts as the same if the pieces and the side to move match. Castling and en
passant are ignored on purpose, and so is a colour flip: that removes more, never less.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import chess
import numpy as np

from beat.encode import SQUARES, as_arrays

POST1 = Path(os.environ.get("JEV_VS_SLM", Path(__file__).parent.parent.parent / "jev-vs-slm"))
TEST_SET = POST1 / "results/positions.json"
_MIX = np.random.default_rng(20261228).integers(1, 2**63, SQUARES, dtype=np.uint64) | np.uint64(1)


def fingerprints(squares: np.ndarray) -> np.ndarray:
    """One 64-bit number per board. Equal boards always get equal numbers."""
    mixed = (squares.astype(np.uint64) + np.uint64(1)) * _MIX
    mixed ^= mixed >> np.uint64(29)
    return (mixed * _MIX[::-1]).sum(axis=1, dtype=np.uint64)


def boards_along(moves: list[str]) -> list[chess.Board]:
    """The position after every move of a game, the start and the end included."""
    board, seen = chess.Board(), [chess.Board()]
    for uci in moves:
        board.push(board.parse_uci(uci))
        seen.append(board.copy(stack=False))
    return seen


def test_boards(path: Path = TEST_SET) -> list[chess.Board]:
    """Every test position, and every earlier position of the games they come from."""
    if not path.exists():
        raise FileNotFoundError(f"the test set to keep out of the training data is not at {path}; "
                                "clone github.com/StealthTensor/jev-vs-slm next to this folder or set JEV_VS_SLM")
    return [board for item in json.loads(path.read_text()) for board in boards_along(item["moves"])]


def forbidden(boards: list[chess.Board]) -> np.ndarray:
    return np.unique(fingerprints(as_arrays(boards)[0]))


def allowed(squares: np.ndarray, banned: np.ndarray) -> np.ndarray:
    """True for every board that is not banned."""
    return ~np.isin(fingerprints(squares), banned)
