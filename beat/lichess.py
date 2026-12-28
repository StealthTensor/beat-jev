"""Reads Stockfish verdicts from the public Lichess evaluation database (licence: CC0).

Each position there has up to five best moves with a score, seen from White.
"""
from __future__ import annotations

from typing import Iterator

import polars as pl

from beat.encode import encode_fen, move_number
from beat.engine import score_to_percent

MY_ROOK, MY_KING = 4, 6
Judged = tuple[bytes, bytes, dict[int, float]]


def best_analysis(rows: pl.DataFrame) -> pl.DataFrame:
    """One row per position: the analysis with the most moves, then the deepest one."""
    analyses = rows.group_by(["fen", "depth", "knodes"], maintain_order=True).agg(
        pl.col("line").str.split(" ").list.first().alias("moves"), pl.col("cp"), pl.col("mate"), pl.len().alias("size")
    )
    return analyses.sort(["size", "depth"], descending=True).unique("fen", keep="first", maintain_order=True)


def fix_castling(move: int, board: bytes) -> int:
    """The database writes castling as king takes own rook. Turn that into the usual king move."""
    start, end = divmod(move, 64)
    if board[start] == MY_KING and board[end] == MY_ROOK:
        end = start // 8 * 8 + (6 if end > start else 2)
    return start * 64 + end


def judged(fen: str, moves: list[str], cps: list[int | None], mates: list[int | None]) -> Judged | None:
    white = fen.split()[1] == "w"
    board, state = encode_fen(fen)
    worth: dict[int, float] = {}
    for uci, cp, mate in zip(moves, cps, mates):
        number = move_number(uci, white) if uci else None
        if number is None or (cp is None and mate is None):
            continue
        value = mate if cp is None else cp
        percent = score_to_percent("mate" if cp is None else "cp", value if white else -value)
        worth.setdefault(fix_castling(number, board), percent)
    return (board, state, worth) if worth else None


def positions(rows: pl.DataFrame) -> Iterator[Judged]:
    """Every usable position of one block of the file. The first and last may be cut off, so they go."""
    whole = rows.filter(~pl.col("fen").is_in([rows["fen"][0], rows["fen"][-1]]))
    for fen, moves, cps, mates in best_analysis(whole).select("fen", "moves", "cp", "mate").iter_rows():
        item = judged(fen, moves, cps, mates)
        if item is not None:
            yield item
