"""Feeds training positions to the graphics card in random order, for as long as asked."""
from __future__ import annotations

import queue
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

from beat import shards
from beat.encode import NO_EN_PASSANT

CHUNK = 400_000  # positions mixed together at a time


@dataclass(frozen=True)
class Batch:
    squares: Tensor  # (batch, 64) piece codes
    state: Tensor  # (batch, 5)
    moves: Tensor  # (batch, most moves) move numbers, 0 where there is none
    worth: Tensor  # (batch, most moves) winning chance 0-100
    real: Tensor  # (batch, most moves) True where there is a move

    def __len__(self) -> int:
        return len(self.squares)


def sizes(folder: Path) -> dict[Path, int]:
    """Positions per file. New files are noticed as they appear."""
    out = {}
    for file in sorted(folder.glob("*.npz")):
        with np.load(file) as arrays:
            out[file] = len(arrays["count"])
    return out


def sample(files: dict[Path, int], wanted: int, rng: random.Random) -> shards.Shard:
    """`wanted` random positions from a few random files."""
    order = list(files)
    rng.shuffle(order)
    chosen: list[Path] = []
    while order and sum(files[file] for file in chosen) < wanted:
        chosen.append(order.pop())
    joined = shards.join([shards.load(file) for file in chosen])
    rows = np.zeros(len(joined), bool)
    rows[np.random.default_rng(rng.getrandbits(32)).permutation(len(joined))[:wanted]] = True
    return shards.keep(joined, rows)


def load_chunk(sources: dict[Path, float], rng: random.Random) -> shards.Shard:
    """Mix the folders. With weights 1 and 5, a position in the second is seen 5 times as often."""
    found = {folder: sizes(folder) for folder in sources}
    pull = {folder: sources[folder] * sum(files.values()) for folder, files in found.items()}
    total = sum(pull.values())
    if not total:
        raise FileNotFoundError(f"no training files in {[str(folder) for folder in sources]}")
    wanted = {folder: round(CHUNK * amount / total) for folder, amount in pull.items()}
    return shards.join([sample(found[folder], count, rng) for folder, count in wanted.items() if count])


def mirror(batch: Batch, chosen: Tensor) -> Batch:
    """Swap left and right for some positions. Only true chess without castling rights."""
    chosen = chosen & (batch.state[:, :4].sum(1) == 0)
    file = batch.state[:, 4]
    flipped_file = torch.where(file == NO_EN_PASSANT, file, 7 - file)
    flipped_state = torch.cat([batch.state[:, :4], flipped_file[:, None]], 1)
    flipped_squares = batch.squares.view(-1, 8, 8).flip(2).flatten(1)
    row = chosen[:, None]
    return Batch(torch.where(row, flipped_squares, batch.squares), torch.where(row, flipped_state, batch.state),
                 torch.where(row & batch.real, batch.moves ^ 0b000111000111, batch.moves), batch.worth, batch.real)


class OnDevice:
    """A chunk of positions in graphics memory, cut into batches there."""

    def __init__(self, shard: shards.Shard, device: str) -> None:
        def put(array: np.ndarray, kind: torch.dtype) -> Tensor:
            return torch.from_numpy(array).to(device, kind)

        self.packed, self.state = put(shard.squares, torch.uint8), put(shard.state, torch.uint8)
        self.count, self.starts = put(shard.count, torch.int64), put(shard.starts, torch.int64)
        self.moves, self.worth = put(shard.moves.astype(np.int16), torch.int16), put(shard.worth, torch.uint8)
        self.device = device

    def __len__(self) -> int:
        return len(self.count)

    def take(self, rows: Tensor) -> Batch:
        packed, count = self.packed[rows], self.count[rows]
        squares = torch.stack([packed & 15, packed >> 4], 2).flatten(1).long()
        slot = torch.arange(int(count.max()), device=self.device)
        real = slot < count[:, None]
        where = (self.starts[rows, None] + slot).clamp(max=len(self.moves) - 1)
        moves = torch.where(real, self.moves[where].long(), 0)
        return Batch(squares, self.state[rows].long(), moves, self.worth[where].float() / shards.STEPS, real)


def stream(sources: dict[Path, float], batch_size: int, device: str, seed: int) -> Iterator[Batch]:
    """Endless shuffled batches. The next chunk is read from disk while this one is used."""
    rng = random.Random(seed)
    ready: queue.Queue = queue.Queue(maxsize=1)

    def read() -> None:
        while True:
            try:
                ready.put(load_chunk(sources, rng))
            except Exception as error:  # handed to the training loop, which stops with it
                ready.put(error)
                return

    threading.Thread(target=read, daemon=True).start()
    while True:
        chunk = ready.get()
        if isinstance(chunk, Exception):
            raise chunk
        if len(chunk) < batch_size:
            raise ValueError(f"only {len(chunk)} positions to train on, fewer than one batch of {batch_size}")
        data = OnDevice(chunk, device)
        for rows in torch.randperm(len(data), device=device).split(batch_size):
            if len(rows) == batch_size:
                batch = data.take(rows)
                yield mirror(batch, torch.rand(batch_size, device=device) < 0.5)
