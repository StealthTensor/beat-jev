"""Turns a position into numbers, always seen from the side to move.

If Black is to move the board is flipped and the colours are swapped, so a model only
ever learns "my pieces" and "their pieces". Two positions that differ only by that flip
become the same numbers, which the overlap check relies on.
"""
from __future__ import annotations

import chess
import numpy as np

SQUARES = 64
MOVES = SQUARES * SQUARES  # a move is its from-square times 64 plus its to-square
MINE, THEIRS = "PNBRQK", "pnbrqk"  # codes 1-6 and 7-12, empty squares are 0
NO_EN_PASSANT = 8
STATE_SIZE = 5  # my king side, my queen side, their king side, their queen side, en passant file

_WHITE_CODES = {piece: code for code, piece in enumerate(MINE + THEIRS, start=1)}
_BLACK_CODES = {piece.swapcase(): code for piece, code in _WHITE_CODES.items()}
_GAPS = {str(n): "0" * n for n in range(1, 9)}


def encode_fen(fen: str) -> tuple[bytes, bytes]:
    """Return 64 piece codes and 5 state numbers. Needs only the first four FEN fields."""
    placement, turn, castling, en_passant = fen.split()[:4]
    white = turn == "w"
    codes = _WHITE_CODES if white else _BLACK_CODES
    rows = placement.split("/")  # rank 8 first
    ordered = reversed(rows) if white else rows  # my own back rank always comes first
    board = bytes(code for row in ordered for code in _row(row, codes))
    if len(board) != SQUARES:
        raise ValueError(f"not a chess position: {fen!r}")
    rights = "KQkq" if white else "kqKQ"
    file = NO_EN_PASSANT if en_passant == "-" else ord(en_passant[0]) - ord("a")
    return board, bytes([*(int(right in castling) for right in rights), file])


def _row(row: str, codes: dict[str, int]) -> list[int]:
    out: list[int] = []
    for sign in row:
        out.extend([0] * int(sign) if sign in _GAPS else [codes[sign]])
    return out


def encode_board(board: chess.Board) -> tuple[bytes, bytes]:
    return encode_fen(board.fen(en_passant="legal"))


def move_number(uci: str, white: bool) -> int | None:
    """Number of a move, or None for promotions to anything but a queen, which we ignore."""
    if len(uci) > 4 and uci[4] != "q":
        return None
    start, end = chess.parse_square(uci[:2]), chess.parse_square(uci[2:4])
    if not white:
        start, end = chess.square_mirror(start), chess.square_mirror(end)
    return start * SQUARES + end


def legal_numbers(board: chess.Board) -> dict[int, chess.Move]:
    """Every legal move by number, without underpromotions."""
    numbered = ((move_number(move.uci(), board.turn), move) for move in board.legal_moves)
    return {number: move for number, move in numbered if number is not None}


def as_arrays(boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray]:
    encoded = [encode_board(board) for board in boards]
    squares = np.frombuffer(b"".join(b for b, _ in encoded), np.uint8).reshape(-1, SQUARES)
    state = np.frombuffer(b"".join(s for _, s in encoded), np.uint8).reshape(-1, STATE_SIZE)
    return squares, state
