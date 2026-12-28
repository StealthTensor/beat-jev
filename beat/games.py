"""Sloppy games like the ones the test set came from, but with other random seeds."""
from __future__ import annotations

import random
from typing import Iterator

import chess

from beat.engine import Teacher

MAX_PLY = 70
MIN_LEGAL = 5
OPEN_GAME = (15.0, 85.0)  # the same "still undecided" rule as the test set
HOPELESS = (4.0, 96.0)
LOST_FOR = 6  # stop a game after this many hopeless turns in a row


def is_undecided(worth: dict[str, float]) -> bool:
    return OPEN_GAME[0] <= max(worth.values()) <= OPEN_GAME[1]


def play(teacher: Teacher, seed: int) -> Iterator[tuple[chess.Board, dict[str, float]]]:
    """Play one game and yield every position with all its moves judged."""
    rng = random.Random(seed)
    sloppy = rng.uniform(0.2, 0.5)  # the test set used 0.35
    board, hopeless = chess.Board(), 0
    while not board.is_game_over() and board.ply() < MAX_PLY and hopeless < LOST_FOR:
        worth = teacher.judge(board)
        if len(worth) >= MIN_LEGAL:
            yield board.copy(stack=False), worth
        best = max(worth, key=worth.get)
        hopeless = 0 if HOPELESS[0] <= worth[best] <= HOPELESS[1] else hopeless + 1
        random_move = rng.random() < sloppy or board.ply() < 2
        board.push_uci(rng.choice(sorted(worth)) if random_move else best)
