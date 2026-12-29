"""The scripts must not wreck results that are already there."""
import json

import pytest

from scripts import make_validation, pilot_table


def test_an_existing_validation_set_is_never_replaced(tmp_path, monkeypatch):
    there = tmp_path / "validation.json"
    there.write_text("[]")
    monkeypatch.setattr(make_validation, "VALIDATION", there)
    monkeypatch.setattr("sys.argv", ["make_validation"])
    with pytest.raises(SystemExit, match="already there"):
        make_validation.main()
    assert there.read_text() == "[]"


ROW = {"minutes": 5.0, "samples": 10, "per_second": 2, "peak_vram_mb": 1, "val_loss": 4.5, "val_blunders": 9.4, "val_best": 47.0}


def test_runs_from_another_computer_stay_in_the_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pilot_table, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/pilots.json").write_text(json.dumps({"theirs": [ROW]}))
    (tmp_path / "runs/mine").mkdir(parents=True)
    (tmp_path / "runs/mine/log.jsonl").write_text(json.dumps(ROW) + "\n")
    pilot_table.main()
    assert set(json.loads((tmp_path / "results/pilots.json").read_text())) == {"theirs", "mine"}
    assert "theirs" in capsys.readouterr().out
