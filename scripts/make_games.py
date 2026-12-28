"""Makes training positions: sloppy games with every legal move judged by Stockfish.

Usage: nice -n 19 .venv/bin/python -m scripts.make_games --workers 6 --until 05:00
Each worker writes its own files and starts with fresh seeds, so it can be stopped any time.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import shutil
import time
from pathlib import Path

from beat import overlap, shards
from beat.clock import next_time
from beat.encode import encode_board, move_number
from beat.engine import Teacher
from beat.games import play
from beat.power import plugged_in
from beat.validation import validation_boards

DATA = Path(__file__).parent.parent / "data"
DEPTH = 6
SHARD_SIZE = 10_000
MIN_FREE_GB = 7.3
FIRST_SEED = 10_000_000  # the test set used seeds below 1000, the validation set 1,000,000 and up


def labelled(board, worth: dict[str, float]) -> tuple[bytes, bytes, dict[int, float]]:
    numbered = {move_number(uci, board.turn): value for uci, value in worth.items()}
    return (*encode_board(board), {move: value for move, value in numbered.items() if move is not None})


def free_gb() -> float:
    return shutil.disk_usage(DATA).free / 1e9


def work(worker: int, stop_at: float, run: int) -> None:
    banned = overlap.forbidden(overlap.test_boards() + validation_boards())
    seed = FIRST_SEED + run * 1000 + worker * 100_000_000
    batch: list = []
    part = 0
    with Teacher(DEPTH) as teacher:
        while time.time() < stop_at and free_gb() > MIN_FREE_GB:
            if not plugged_in():
                time.sleep(20)
                continue
            batch += [labelled(board, worth) for board, worth in play(teacher, seed)]
            seed += 1
            if len(batch) >= SHARD_SIZE:
                shard = shards.build(batch)
                shard = shards.keep(shard, overlap.allowed(shards.unpack(shard.squares), banned))
                shards.save(DATA / "games" / f"{run}-{worker}-{part:04d}.npz", shard)
                print(f"{time.strftime('%T')} worker {worker}: part {part}, {len(shard)} positions", flush=True)
                batch, part = [], part + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--until", default="05:00", help="stop at this time of day")
    options = parser.parse_args()
    run = int(time.time()) % 100_000_000 // 60  # new seeds and file names every time
    stop_at = next_time(options.until)
    jobs = [mp.Process(target=work, args=(w, stop_at, run)) for w in range(options.workers)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()


if __name__ == "__main__":
    main()
