"""The training loop and its checkpoints, with a stand-in for the graphics card work."""
import signal
from argparse import Namespace
from datetime import datetime, timedelta

import pytest
import torch

from scripts import train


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
