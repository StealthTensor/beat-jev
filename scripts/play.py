"""Play against an exported model in the terminal, or ask it for one move. Needs no graphics card.

Usage: .venv/bin/python -m scripts.play                    you are White
       .venv/bin/python -m scripts.play --color black
       .venv/bin/python -m scripts.play --fen "FEN"        its best moves in this position
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import torch

from beat import weights
from beat.choose import ranked_moves


def picture(board: chess.Board, side: chess.Color) -> str:
    """The board as letters, capitals are White, seen from the given side."""
    rows = [f"{8 - i} {row}" for i, row in enumerate(str(board).splitlines())] + ["  a b c d e f g h"]
    if side == chess.WHITE:
        return "\n".join(rows)
    return "\n".join([*(row[:2] + row[:1:-1] for row in reversed(rows[:-1])), "  h g f e d c b a"])


def parse(board: chess.Board, text: str) -> chess.Move | None:
    """A legal move written like Nf3 or like g1f3, otherwise None."""
    for read in (board.parse_san, board.parse_uci):
        try:
            move = read(text)
        except ValueError:
            continue
        return move if move in board.legal_moves else None
    return None


def result(board: chess.Board) -> str | None:
    """How the game ended, or None while it goes on. Repetition and 50 quiet moves are a draw."""
    end = board.outcome(claim_draw=board.is_repetition(3) or board.is_fifty_moves())
    return f"{end.result()}, {end.termination.name.lower().replace('_', ' ')}" if end else None


def ask_player(board: chess.Board) -> chess.Move | None:
    """The player's move, or None to stop."""
    while True:
        try:
            text = input("Your move: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if text.lower() in ("quit", "exit"):
            return None
        move = parse(board, text)
        if move:
            return move
        print(f"{text} is not a legal move here. Write it like Nf3 or g1f3, or type quit.")


def game(model: torch.nn.Module, player: chess.Color, board: chess.Board) -> None:
    while not result(board):
        if board.turn == player:
            print(f"\n{picture(board, player)}\n")
            move = ask_player(board)
            if move is None:
                return
        else:
            move = next(iter(ranked_moves(model, board)))
            print(f"The model plays {board.san(move)}")
        board.push(move)
    print(f"\n{picture(board, player)}\n\n{result(board)}")


def read_fen(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen)
    except ValueError as error:
        sys.exit(f"not a FEN: {error}")
    if not board.is_valid():
        sys.exit(f"not a possible position: {fen}")
    if board.is_game_over():
        sys.exit(f"the game is over: {result(board)}")
    return board


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=weights.MODELS / "night1.safetensors")
    parser.add_argument("--fen", help="answer this position instead of playing a game")
    parser.add_argument("--top", type=int, default=3, help="how many moves to show with --fen")
    parser.add_argument("--color", choices=("white", "black"), default="white", help="your side")
    options = parser.parse_args()
    try:
        model = weights.read(options.model)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    if options.fen:
        board = read_fen(options.fen)
        for move, share in list(ranked_moves(model, board).items())[: options.top]:
            print(f"{board.san(move):8}{100 * share:5.1f}%")
        return
    game(model, chess.WHITE if options.color == "white" else chess.BLACK, chess.Board())


if __name__ == "__main__":
    main()
