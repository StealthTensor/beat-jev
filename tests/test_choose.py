"""Picking a move: only legal ones, best first."""
import chess
import pytest
import torch

from beat.choose import ranked_moves
from beat.encode import MOVES, move_number


class Favours(torch.nn.Module):
    """Likes some moves better than all others, whatever the position."""

    def __init__(self, *numbers: int) -> None:
        super().__init__()
        self.numbers = numbers

    def forward(self, squares, state):
        scores = torch.zeros(len(squares), MOVES)
        for place, number in enumerate(self.numbers):
            scores[:, number] = 9 - place
        return scores, torch.zeros(len(squares))


def test_the_best_legal_moves_come_first():
    model = Favours(move_number("e2e5", True), move_number("d2d4", True), move_number("g1f3", True))
    ranked = ranked_moves(model, chess.Board())
    assert [move.uci() for move in list(ranked)[:2]] == ["d2d4", "g1f3"]
    assert set(ranked) == set(chess.Board().legal_moves)
    assert sum(ranked.values()) == pytest.approx(1)


def test_black_picks_from_its_own_side():
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    assert next(iter(ranked_moves(Favours(move_number("e7e5", False)), board))).uci() == "e7e5"


def test_there_is_nothing_to_pick_once_the_game_is_over():
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    with pytest.raises(ValueError, match="no legal move"):
        ranked_moves(Favours(0), mated)
