import json

import chess
import numpy as np
import pytest
import torch

from beat import overlap, shards
from beat.encode import MOVES, as_arrays, move_number

post1 = pytest.importorskip("match.post1", reason="post 1's folder is not next door", exc_type=RuntimeError)
from match import play, seen  # noqa: E402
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
    assert play.saved_game(tmp_path, model, "random", "italian", False, 99) == first  # read back, not replayed
    assert "blunders model 0.0% / opponent 100.0%" in play.summary([first])


def test_positions_the_model_faced_are_looked_up_in_the_training_files(tmp_path):
    board = post1.check_moves(tuple(post1.OPENINGS["italian"].split()))
    mine = next(iter(board.legal_moves)).uci()
    game = {"opening": "italian", "plies": [{"by": "model", "uci": mine}]}
    assert [b.fen() for b in seen.faced(game)] == [board.fen()]
    squares = as_arrays([board])[0]
    empty = as_arrays([chess.Board()])[0]
    for name, kept in (("a", empty), ("b", squares)):
        one = shards.build([(kept.tobytes(), bytes(5), {1: 50.0})])
        shards.save(tmp_path / f"{name}.npz", one)
    wanted = overlap.fingerprints(as_arrays([board, chess.Board("8/8/8/4k3/8/8/4K3/8 w - - 0 1")])[0])
    assert seen.seen(sorted(tmp_path.glob("*.npz")), wanted).tolist() == [True, False]


def test_a_match_needs_no_graphics_card(tmp_path, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(play, "load_finished", lambda name, device: asked.append(device) or (Favours(0), 1.0))
    monkeypatch.setattr(play, "saved_game", lambda *_: {"score": 1.0, "plies": []})
    monkeypatch.setattr("sys.argv", ["play", "m", "random", "--openings", "1"])
    play.main()
    assert asked == ["cpu"]
    assert "2 games: model +2 =0 -0" in capsys.readouterr().out


def test_looking_up_positions_without_training_files_says_so():
    with pytest.raises(FileNotFoundError, match="no training files"):
        seen.seen([], np.zeros(1, np.uint64))


def test_the_count_of_known_positions_is_kept_for_the_readme(tmp_path, monkeypatch):
    game = {"opponent": "random", "opening": "italian", "plies": []}
    board = post1.check_moves(tuple(post1.OPENINGS["italian"].split()))
    for _ in range(3):
        move = next(iter(board.legal_moves)).uci()
        game["plies"].append({"by": "model" if len(game["plies"]) != 1 else "opponent", "uci": move})
        board.push_uci(move)
    (tmp_path / "games").mkdir()
    (tmp_path / "games/one.json").write_text(json.dumps(game))
    monkeypatch.setattr(seen, "GAMES", tmp_path / "games")
    monkeypatch.setattr(seen, "OUT", tmp_path / "seen.json")
    monkeypatch.setattr(seen, "seen", lambda files, wanted: np.array([True, False]))
    seen.main()
    assert json.loads((tmp_path / "seen.json").read_text()) == {"random": {"positions": 2, "in_training_data": 1}}
