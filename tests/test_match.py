import chess
import pytest
import torch

from beat.encode import MOVES, move_number

post1 = pytest.importorskip("match.post1", reason="post 1's folder is not next door", exc_type=RuntimeError)
from match import play  # noqa: E402
from match.players import BoardPlayer  # noqa: E402


class Favours(torch.nn.Module):
    """Likes one move best, whatever the position."""

    def __init__(self, number: int) -> None:
        super().__init__()
        self.number = number

    def forward(self, squares, state):
        scores = torch.zeros(len(squares), MOVES)
        scores[:, self.number] = 5
        return scores, torch.zeros(len(squares))


def test_the_model_plays_its_favourite_legal_move_for_both_colours():
    board = chess.Board()
    assert BoardPlayer(Favours(move_number("e2e4", True)), "m").decide(board).san == "e4"
    board.push_san("e4")
    assert BoardPlayer(Favours(move_number("e7e5", False)), "m").decide(board).san == "e5"


def test_an_illegal_favourite_is_never_played():
    made = BoardPlayer(Favours(move_number("e2e5", True)), "m").decide(chess.Board())
    assert made.san in {chess.Board().san(move) for move in chess.Board().legal_moves}
    assert sum(made.probabilities.values()) == pytest.approx(1, abs=1e-3)


def test_games_are_scored_for_the_model_and_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "judged_plies", lambda record, ours: [
        {"by": "model" if ply.color == ours else "opponent", "blunder": ply.color != ours} for ply in record.plies])
    model = post1.CarefulPlayer(1)
    model.name = "m"
    first = play.saved_game(tmp_path, model, "random", "italian", False, 3)
    assert first["modelColor"] == "black"
    assert first["score"] == {"0-1": 1.0, "1-0": 0.0, "1/2-1/2": 0.5}[first["result"]]
    assert play.saved_game(tmp_path, None or model, "random", "italian", False, 99) == first  # read back, not replayed
    assert "blunders model 0.0% / opponent 100.0%" in play.summary([first])
