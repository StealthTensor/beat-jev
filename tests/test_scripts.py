"""The scripts must not wreck results that are already there."""
import pytest

from scripts import make_validation


def test_an_existing_validation_set_is_never_replaced(tmp_path, monkeypatch):
    there = tmp_path / "validation.json"
    there.write_text("[]")
    monkeypatch.setattr(make_validation, "VALIDATION", there)
    monkeypatch.setattr("sys.argv", ["make_validation"])
    with pytest.raises(SystemExit, match="already there"):
        make_validation.main()
    assert there.read_text() == "[]"
