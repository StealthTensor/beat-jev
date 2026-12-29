"""Making training positions, with a pretend Stockfish."""
import chess
import pytest

from beat import overlap, shards
from beat.encode import as_arrays
from scripts import make_games

START, AFTER_E4 = chess.Board(), chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")


class PretendTeacher:
    def __init__(self, depth: int) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@pytest.fixture
def workshop(tmp_path, monkeypatch):
    """One worker, two positions a game, three games before time is up."""
    clock = iter([0, 1, 2, 3])
    monkeypatch.setattr(make_games, "DATA", tmp_path)
    monkeypatch.setattr(make_games, "Teacher", PretendTeacher)
    monkeypatch.setattr(make_games, "play", lambda teacher, seed: [(START, {"e2e4": 55.0}), (AFTER_E4, {"e7e5": 45.0})])
    monkeypatch.setattr(make_games, "plugged_in", lambda: True)
    monkeypatch.setattr(make_games, "free_gb", lambda: 100.0)
    monkeypatch.setattr(make_games.time, "time", lambda: next(clock))
    monkeypatch.setattr(overlap, "test_boards", lambda: [])
    monkeypatch.setattr(make_games, "validation_boards", lambda: [AFTER_E4])
    return tmp_path


def saved(folder):
    return [shards.load(file) for file in sorted(folder.glob("games/*.npz"))]


def test_positions_left_over_when_time_is_up_are_saved_too(workshop, monkeypatch):
    monkeypatch.setattr(make_games, "SHARD_SIZE", 4)
    make_games.work(0, stop_at=3, run=1)
    assert [len(shard) for shard in saved(workshop)] == [2, 1]


def test_validation_positions_are_left_out(workshop):
    make_games.work(0, stop_at=3, run=1)
    (only,) = saved(workshop)
    assert (shards.unpack(only.squares) == as_arrays([START])[0]).all() and len(only) == 3


def test_a_full_disk_is_reported(workshop, monkeypatch, capsys):
    monkeypatch.setattr(make_games, "free_gb", lambda: 1.0)
    make_games.work(0, stop_at=3, run=1)
    assert "less than" in capsys.readouterr().out and not saved(workshop)


def fail(worker, stop_at, run):
    raise SystemExit(3)


def test_a_worker_that_dies_is_not_a_success(tmp_path, monkeypatch):
    monkeypatch.setattr(make_games, "DATA", tmp_path / "data")
    monkeypatch.setattr(make_games, "work", fail)
    monkeypatch.setattr("sys.argv", ["make_games", "--workers", "1"])
    with pytest.raises(SystemExit, match="1 of 1"):
        make_games.main()
    assert (tmp_path / "data").is_dir()
