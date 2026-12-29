"""How the sloppy games are played, with a pretend Stockfish that always gives the same verdicts."""
import chess
import pytest

from beat import games


class Verdict:
    """Says the first legal move is worth `best` and all others `rest`."""

    def __init__(self, best: float, rest: float) -> None:
        self.best, self.rest = best, rest

    def judge(self, board):
        moves = [move.uci() for move in board.legal_moves]
        return {**dict.fromkeys(moves, self.rest), moves[0]: self.best}


def test_a_game_gives_every_position_with_all_its_moves():
    seen = list(games.play(Verdict(55, 45), seed=1))
    assert 10 < len(seen) <= games.MAX_PLY
    assert seen[0][0].fen() == chess.STARTING_FEN
    assert all(len(worth) == board.legal_moves.count() >= games.MIN_LEGAL for board, worth in seen)


def test_the_same_seed_gives_the_same_game():
    first, again, other = ([b.fen() for b, _ in games.play(Verdict(55, 45), seed)] for seed in (1, 1, 2))
    assert first == again != other


def test_a_decided_game_is_soon_stopped():
    seen = list(games.play(Verdict(99, 98), seed=1))  # positions with very few legal moves are left out
    assert 1 < len(seen) <= games.LOST_FOR


@pytest.mark.parametrize("best, undecided", [(50, True), (85, True), (86, False), (14, False)])
def test_only_undecided_positions_go_into_the_validation_set(best, undecided):
    assert games.is_undecided({"e2e4": best, "a2a3": 0.0}) == undecided
