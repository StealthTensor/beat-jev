"""How many of the positions the model faced in its matches were already in its training data?

Usage: .venv/bin/python -m match.seen (needs the training files in data/, writes results/seen.json)
A low share means the model won by judging new positions, not by remembering them.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import numpy as np

from beat import overlap, shards
from beat.encode import as_arrays
from match.play import GAMES
from match.post1 import OPENINGS, check_moves
from scripts.make_games import DATA
from scripts.train import ROOT

OUT = ROOT / "results/seen.json"
WORKERS = 4


def faced(game: dict[str, Any]) -> list[chess.Board]:
    """Every position in which the model had to move, without the fixed opening."""
    board, boards = check_moves(tuple(OPENINGS[game["opening"]].split())), []
    for ply in game["plies"]:
        if ply["by"] == "model":
            boards.append(board.copy(stack=False))
        board.push_uci(ply["uci"])
    return boards


def found_in(file: Path, wanted: np.ndarray) -> np.ndarray:
    """Which of the wanted fingerprints does this training file hold?"""
    return np.isin(wanted, overlap.fingerprints(shards.unpack(shards.load(file).squares)))


def seen(files: list[Path], wanted: np.ndarray) -> np.ndarray:
    """Which of the wanted fingerprints does any training file hold?"""
    if not files:
        raise FileNotFoundError(f"no training files in {DATA}")
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(found_in, files, [wanted] * len(files)))
    return np.any(parts, axis=0)


def main() -> None:
    groups: dict[str, list[chess.Board]] = {}
    for path in sorted(GAMES.glob("*.json")):
        game = json.loads(path.read_text())
        groups = {**groups, game["opponent"]: [*groups.get(game["opponent"], []), *faced(game)]}
    boards = [board for group in groups.values() for board in group]
    known, start = seen(sorted(DATA.glob("*/*.npz")), overlap.fingerprints(as_arrays(boards)[0])), 0
    counts = {}
    for name, group in groups.items():
        part = known[start:start + len(group)]
        start += len(group)
        counts[name] = {"positions": len(part), "in_training_data": int(part.sum())}
        print(f"{name}: {part.sum()} of {len(part)} positions were in the training data ({100 * part.mean():.0f}%)")
    OUT.write_text(json.dumps(counts, indent=1) + "\n")


if __name__ == "__main__":
    main()
