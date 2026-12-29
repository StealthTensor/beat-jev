"""Makes the validation set the way post 1 made the test set: same rules, same depth, new games.

Usage: nice -n 19 .venv/bin/python -m scripts.make_validation --count 1000 --workers 6
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from multiprocessing import Pool

import chess

from beat import overlap
from beat.encode import as_arrays
from beat.engine import Teacher
from beat.games import MAX_PLY, MIN_LEGAL, is_undecided
from beat.validation import VALIDATION

DEPTH, QUICK_DEPTH = 9, 4  # both the same as the test set
MIN_PLY, PER_GAME, SLOPPY = 6, 4, 0.35
FIRST_SEED = 1_000_000


def one_game(seed: int) -> list[dict]:
    rng = random.Random(seed)
    board, kept = chess.Board(), []
    wanted = set(rng.sample(range(MIN_PLY, MAX_PLY), 10))
    with Teacher(DEPTH, hash_mb=32) as judge, Teacher(QUICK_DEPTH) as quick:
        while not board.is_game_over() and board.ply() < MAX_PLY and len(kept) < PER_GAME:
            if board.ply() in wanted and board.legal_moves.count() >= MIN_LEGAL:
                worth = judge.judge(board)
                if is_undecided(worth):
                    kept.append({"seed": seed, "moves": [m.uci() for m in board.move_stack], "worth": worth})
            if rng.random() < SLOPPY:
                board.push(rng.choice(list(board.legal_moves)))
            else:
                worth = quick.judge(board)
                board.push_uci(max(worth, key=worth.get))
    return kept


def without_test_positions(items: list[dict]) -> list[dict]:
    banned = overlap.forbidden(overlap.test_boards())
    boards = [overlap.boards_along(item["moves"])[-1] for item in items]
    fine = overlap.allowed(as_arrays(boards)[0], banned)
    return [item for item, ok in zip(items, fine) if ok]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    if VALIDATION.exists():
        sys.exit(f"{VALIDATION} is already there; scores on another set could not be compared, so move it away first")
    items: list[dict] = []
    with Pool(options.workers) as pool:
        for game in pool.imap_unordered(one_game, range(FIRST_SEED, FIRST_SEED + options.count)):
            items = items + game
            if len(items) >= options.count:
                break
        pool.terminate()
    kept = without_test_positions(items)[: options.count]
    VALIDATION.parent.mkdir(exist_ok=True)
    VALIDATION.write_text(json.dumps(kept))
    print(f"wrote {len(kept)} positions from {len({item['seed'] for item in kept})} games")


if __name__ == "__main__":
    main()
