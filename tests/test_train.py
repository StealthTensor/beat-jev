"""The training loop and its checkpoints, with a stand-in for the graphics card work."""
import signal
from argparse import Namespace
from datetime import datetime, timedelta

import pytest
import torch

from beat.board_model import BoardModel, Shape
from scripts import train

OPTIONS = {"kind": "board", "width": 32, "layers": 1, "heads": 2, "patterns": 2}


class PretendRun:
    """Counts what the loop asks for. Every step claims to take a minute."""

    def __init__(self, minutes: float, until: str | None = None, started: float | None = None) -> None:
        self.options = Namespace(minutes=minutes, until=until, started=started, own_weight=5, batch=4, report=10)
        self.step, self.seconds, self.samples = 0, 0.0, 0
        self.saves = self.reports = 0

    def learn(self, batch):
        self.seconds += 60
        return torch.tensor(1.0)

    def report(self, loss, speed):
        self.reports += 1

    def save(self):
        self.saves += 1


@pytest.fixture(autouse=True)
def calm_laptop(monkeypatch):
    """Plenty of data, on mains power, nobody else on the graphics card."""
    monkeypatch.setattr(train, "stream", lambda *_, **__: iter([[0] * 4] * 100))
    monkeypatch.setattr(train, "others_busy", lambda: False)
    monkeypatch.setattr(train, "plugged_in", lambda: True)
    before = {name: signal.getsignal(name) for name in (signal.SIGTERM, signal.SIGINT)}
    yield
    for name, handler in before.items():
        signal.signal(name, handler)


def test_trains_for_the_minutes_asked_then_scores_and_saves():
    run = PretendRun(minutes=3)
    assert train.train(run) == 0
    assert (run.step, run.samples, run.reports, run.saves) == (3, 12, 1, 1)


def test_a_finished_run_is_left_alone():
    run = PretendRun(minutes=3)
    run.seconds = 180.0
    assert train.train(run) == 0
    assert (run.step, run.reports, run.saves) == (0, 0, 0)


def test_a_restart_after_the_deadline_does_not_train_until_the_next_day():
    now = datetime.now()
    an_hour_ago = now - timedelta(hours=1)
    run = PretendRun(minutes=1000, until=an_hour_ago.strftime("%H:%M"), started=(now - timedelta(hours=3)).timestamp())
    assert train.train(run) == 0
    assert run.step == 0


def test_steps_aside_when_somebody_else_needs_the_card(monkeypatch):
    monkeypatch.setattr(train, "others_busy", lambda: True)
    monkeypatch.setattr(train, "LOOK_EVERY", 0)
    run = PretendRun(minutes=1000)
    assert train.train(run) == train.NOT_NOW
    assert run.saves == 1


def checkpoint(folder, change=lambda weights: weights):
    model = BoardModel(Shape(32, 1, 2, 2))
    weights = {name: p.detach() + 1 for name, p in model.named_parameters()}
    (folder / "runs/small").mkdir(parents=True)
    torch.save({"options": OPTIONS, "average": change(weights), "seconds": 120.0}, folder / "runs/small/checkpoint.pt")
    return weights


def test_a_finished_model_comes_back_with_its_averaged_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    weights = checkpoint(tmp_path)
    model, minutes = train.load_finished("small", "cpu")
    assert minutes == 2 and not model.training
    assert all(torch.equal(p, weights[name]) for name, p in model.named_parameters())


def test_a_checkpoint_with_a_missing_weight_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    checkpoint(tmp_path, lambda weights: {name: w for name, w in weights.items() if name != "blocks.0.qkv.weight"})
    with pytest.raises(ValueError, match="blocks.0.qkv.weight"):
        train.load_finished("small", "cpu")
