"""Training data on disk: compact arrays, a few hundred thousand positions per file.

squares: 64 piece codes packed two to a byte   state: castling and en passant
count:   how many judged moves each position has
moves, worth: those moves and their winning chance, one position after the other
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

STEPS = 2.5  # winning chance 0-100 is stored as a whole number 0-250


@dataclass(frozen=True)
class Shard:
    squares: np.ndarray
    state: np.ndarray
    count: np.ndarray
    moves: np.ndarray
    worth: np.ndarray

    def __len__(self) -> int:
        return len(self.count)

    @property
    def starts(self) -> np.ndarray:
        """Where each position's moves begin."""
        return np.concatenate([[0], np.cumsum(self.count, dtype=np.int64)[:-1]])


def pack(squares: np.ndarray) -> np.ndarray:
    return squares[:, 0::2] | (squares[:, 1::2] << 4)


def unpack(packed: np.ndarray) -> np.ndarray:
    out = np.empty((len(packed), 64), np.uint8)
    out[:, 0::2], out[:, 1::2] = packed & 15, packed >> 4
    return out


def build(positions: list[tuple[bytes, bytes, dict[int, float]]]) -> Shard:
    """Each position is (64 piece codes, 5 state numbers, {move number: winning chance})."""
    judged = [worth for _, _, worth in positions]
    return Shard(
        squares=pack(np.frombuffer(b"".join(p[0] for p in positions), np.uint8).reshape(-1, 64)),
        state=np.frombuffer(b"".join(p[1] for p in positions), np.uint8).reshape(-1, 5),
        count=np.array([len(worth) for worth in judged], np.uint8),
        moves=np.array([move for worth in judged for move in worth], np.uint16),
        worth=np.array([round(v * STEPS) for worth in judged for v in worth.values()], np.uint8),
    )


def keep(shard: Shard, wanted: np.ndarray) -> Shard:
    """Only the positions where `wanted` is True."""
    per_move = np.repeat(wanted, shard.count)
    return Shard(shard.squares[wanted], shard.state[wanted], shard.count[wanted],
                 shard.moves[per_move], shard.worth[per_move])


def join(shards: list[Shard]) -> Shard:
    return Shard(*(np.concatenate([getattr(s, f.name) for s in shards]) for f in fields(Shard)))


def save(path: Path, shard: Shard) -> None:
    """Write the whole file or nothing, so a killed job never leaves half a shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    with draft.open("wb") as file:
        np.savez(file, **{f.name: getattr(shard, f.name) for f in fields(Shard)})
    os.replace(draft, path)


def load(path: Path) -> Shard:
    with np.load(path) as arrays:
        return Shard(**{f.name: arrays[f.name] for f in fields(Shard)})
