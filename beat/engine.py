"""Stockfish as a teacher: how good is every legal move? Talks to the engine directly for speed."""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import chess

STOCKFISH = Path(os.environ.get("STOCKFISH", Path.home() / ".local/share/jev-vs-slm/bin/stockfish-bin"))
MATE_SCORE = 10_000
MOST_MOVES = 220  # no chess position has more legal moves than 218


def win_percent(centipawns: float) -> float:
    """Lichess's formula: engine score -> chance of winning, 0 to 100. Same as in post 1."""
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * centipawns)) - 1)


def score_to_percent(kind: str, value: int) -> float:
    if kind == "mate":
        value = MATE_SCORE - value if value > 0 else -MATE_SCORE - value
    return win_percent(value)


class Teacher:
    def __init__(self, depth: int, hash_mb: int = 16) -> None:
        self._depth = depth
        try:
            self._engine = subprocess.Popen(
                [str(STOCKFISH)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
            )
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Stockfish is not at {STOCKFISH}; install it and set STOCKFISH to its path") from error
        self._send("uci", "setoption name Threads value 1", f"setoption name Hash value {hash_mb}",
                   f"setoption name MultiPV value {MOST_MOVES}", "isready")
        self._read_until("readyok")

    def __enter__(self) -> "Teacher":
        return self

    def __exit__(self, *_: object) -> None:
        self._send("quit")
        self._engine.wait(timeout=10)

    def _send(self, *lines: str) -> None:
        self._engine.stdin.write("\n".join(lines) + "\n")
        self._engine.stdin.flush()

    def _read_until(self, word: str) -> list[str]:
        lines = []
        for line in self._engine.stdout:
            if line.startswith(word):
                return lines
            lines.append(line)
        raise RuntimeError("Stockfish stopped unexpectedly")

    def judge(self, board: chess.Board) -> dict[str, float]:
        """Winning chance after each legal move (UCI), for the side to move."""
        self._send(f"position fen {board.fen()}", f"go depth {self._depth}")
        worth: dict[str, float] = {}
        for line in self._read_until("bestmove"):
            words = line.split()
            if "multipv" not in words or "pv" not in words:
                continue
            score = words.index("score")
            # later lines are deeper, so they replace earlier ones
            worth[words[words.index("pv") + 1]] = score_to_percent(words[score + 1], int(words[score + 2]))
        if len(worth) != board.legal_moves.count():
            raise RuntimeError(f"judged {len(worth)} of {board.legal_moves.count()} moves in {board.fen()}")
        return worth
