"""Turns one file of the Lichess evaluation database into training shards.

Usage: nice -n 19 .venv/bin/python -m scripts.get_lichess --file data/raw/data_0000.parquet
The files are at https://huggingface.co/datasets/Lichess/chess-position-evaluations/tree/main/data
(2.2 GB each, licence CC0). Blocks that are done are skipped, so it can be stopped and run again.

It can also start during the download, if the end of the file, which holds the list of blocks,
is fetched first: curl -L -r -10000000 -o data/raw/data_0000.tail URL
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import polars as pl  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from beat import overlap, shards  # noqa: E402
from beat.lichess import positions  # noqa: E402
from beat.partial import PartialFile  # noqa: E402
from beat.validation import validation_boards  # noqa: E402

OUT = Path(__file__).parent.parent / "data/lichess"
FULL_SIZE = {"data_0000": 2_223_684_171, "data_0001": 2_222_752_979}
COLUMNS = ["fen", "line", "depth", "knodes", "cp", "mate"]


def open_file(path: Path) -> pq.ParquetFile:
    tail = path.with_suffix(".tail")
    return pq.ParquetFile(PartialFile(path, tail, FULL_SIZE[path.stem]) if tail.exists() else path)


def end_of_block(meta: pq.RowGroupMetaData) -> int:
    columns = [meta.column(i) for i in range(meta.num_columns)]
    return max((c.dictionary_page_offset or c.data_page_offset) + c.total_compressed_size for c in columns)


def convert(job: tuple[Path, int]) -> int:
    path, block = job
    rows = pl.from_arrow(open_file(path).read_row_group(block, columns=COLUMNS))
    shard = shards.build(list(positions(rows)))
    banned = overlap.forbidden(overlap.test_boards() + validation_boards())
    shard = shards.keep(shard, overlap.allowed(shards.unpack(shard.squares), banned))
    shards.save(OUT / f"{path.stem}-{block:04d}.npz", shard)
    return len(shard)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    meta = open_file(options.file).metadata
    here = options.file.stat().st_size
    todo = [(options.file, block) for block in range(meta.num_row_groups)
            if end_of_block(meta.row_group(block)) <= here
            and not (OUT / f"{options.file.stem}-{block:04d}.npz").exists()]
    print(f"{len(todo)} of {meta.num_row_groups} blocks to do", flush=True)
    started, total = time.time(), 0
    with Pool(options.workers, maxtasksperchild=4) as pool:
        for done, count in enumerate(pool.imap_unordered(convert, todo), start=1):
            total += count
            print(f"{time.strftime('%T')} block {done}/{len(todo)}, {total} positions, "
                  f"{total / (time.time() - started):.0f} a second", flush=True)


if __name__ == "__main__":
    main()
