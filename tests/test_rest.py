from datetime import datetime

import chess
import pytest
import torch

from beat import engine, learning, scoring
from beat.batches import Batch
from beat.board_model import BoardModel, Shape
from beat.clock import next_time
from beat.encode import MOVES, move_number
from beat.engine import STOCKFISH, Teacher, score_to_percent
from beat.gpu import parse
from beat.power import plugged_in


def test_next_time_rolls_over_midnight():
    now = datetime(2026, 12, 28, 23, 0)
    assert next_time("05:15", now) == datetime(2026, 12, 29, 5, 15).timestamp()
    assert next_time("23:30", now) == datetime(2026, 12, 28, 23, 30).timestamp()


def test_small_graphics_users_and_myself_do_not_count():
    assert parse("10, 138\n20, 4000\n30, 2000\n", me=30) == [(20, 4000)]
    assert parse("10, [N/A]\n", me=1) == []


def test_on_battery_only_if_the_adapter_says_so(tmp_path):
    assert plugged_in(tmp_path)
    (tmp_path / "AC").mkdir()
    (tmp_path / "AC/type").write_text("Mains\n")
    (tmp_path / "AC/online").write_text("0\n")
    assert not plugged_in(tmp_path)


def test_mate_scores_become_certain_wins_and_losses():
    assert score_to_percent("mate", 3) == pytest.approx(100)
    assert score_to_percent("mate", -3) == pytest.approx(0)
    assert score_to_percent("cp", 0) == 50


@pytest.mark.skipif(not STOCKFISH.exists(), reason="Stockfish is not installed")
def test_the_teacher_judges_every_move_and_sees_a_mate():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    with Teacher(depth=4) as teacher:
        worth = teacher.judge(board)
    assert len(worth) == board.legal_moves.count()
    assert max(worth, key=worth.get) == "a1a8"


def test_a_missing_stockfish_says_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "STOCKFISH", tmp_path / "stockfish")
    with pytest.raises(FileNotFoundError, match="set STOCKFISH"):
        engine.Teacher(depth=1)


def favourite(move: int):
    def model(squares, state):
        scores = torch.zeros(len(squares), MOVES)
        scores[:, move] = 9
        scores[:, 0] = 99  # never legal here, so it must be ignored
        return scores, None
    return model


def test_a_model_is_charged_for_its_favourite_legal_move():
    board = chess.Board()
    worth = {board.san(m): 50.0 for m in board.legal_moves} | {"e4": 60.0, "f3": 40.0}
    exam = scoring.prepare([{"moves": [], "worth": worth}], "cpu")
    assert scoring.losses(favourite(move_number("e2e4", True)), exam) == [0.0]
    assert scoring.losses(favourite(move_number("f2f3", True)), exam) == [20.0]


def test_summary_uses_the_limits_of_post_1():
    assert scoring.summary([0.0, 0.4, 15.0, 30.0]) == {"loss": 11.35, "blunders": 50.0, "best": 50.0}
    low, high = scoring.interval([0.0, 10.0] * 50)
    assert low < 5.0 < high


def test_the_learning_rate_rises_holds_and_falls():
    assert learning.rate(0) == 0.01 and learning.rate(0.3) == 1.0 and learning.rate(1.0) == 0.01


@pytest.mark.parametrize("patterns", [0, 4])
def test_the_small_model_can_learn_one_position(patterns):
    torch.manual_seed(0)
    model = BoardModel(Shape(32, 2, 2, patterns))
    squares, state = torch.randint(0, 13, (4, 64)), torch.tensor([[1, 0, 1, 0, 8]] * 4)
    batch = Batch(squares, state, torch.tensor([[5, 9]] * 4), torch.tensor([[90.0, 10.0]] * 4), torch.ones(4, 2, dtype=torch.bool))
    first = learning.loss(*model(squares, state), batch).item()
    opts = learning.optimisers(model, "board")
    for _ in range(30):
        learning.loss(*model(squares, state), batch).backward()
        for opt in opts:
            opt.step()
            opt.zero_grad()
    scores, value = model(squares, state)
    assert learning.loss(scores, value, batch).item() < first / 2
    assert scores.argmax(1).tolist() == [5] * 4 and (value > 0).all()
