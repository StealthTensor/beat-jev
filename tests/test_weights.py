"""The one file that is meant to be shared."""
import pytest
import torch
from safetensors.torch import save_file

from beat import weights
from beat.board_model import BoardModel, Shape
from scripts import export_weights, train

SMALL = Shape(32, 1, 2, 2)


def small_model() -> BoardModel:
    torch.manual_seed(1)
    model = BoardModel(SMALL)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return model


def test_a_model_comes_back_exactly_as_it_was(tmp_path):
    model = small_model()
    weights.write(tmp_path / "new/m.safetensors", model, {"name": "m"})
    again = weights.read(tmp_path / "new/m.safetensors")
    squares, state = torch.randint(0, 13, (3, 64)), torch.tensor([[1, 0, 1, 0, 8]] * 3)
    assert again.shape == SMALL and not again.training
    assert all(torch.equal(a, b) for a, b in zip(again(squares, state), model(squares, state)))
    assert not list(tmp_path.rglob("*.tmp"))


def test_another_kind_of_file_is_refused(tmp_path):
    save_file({"x": torch.zeros(1)}, tmp_path / "other.safetensors")
    with pytest.raises(ValueError, match="not a model of this project"):
        weights.read(tmp_path / "other.safetensors")


def test_a_missing_model_says_how_to_get_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_weights"):
        weights.read(tmp_path / "m.safetensors")


def test_export_writes_the_averaged_weights_of_a_run(tmp_path, monkeypatch, capsys):
    model = small_model()
    options = {"kind": "board", "width": 32, "layers": 1, "heads": 2, "patterns": 2}
    average = {name: p.detach() for name, p in model.named_parameters()}
    (tmp_path / "runs/m").mkdir(parents=True)
    torch.save({"options": options, "average": average, "model": {}, "seconds": 90.0}, tmp_path / "runs/m/checkpoint.pt")
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["export_weights", "m", "--out", str(tmp_path / "m.safetensors")])
    export_weights.main()
    again = weights.read(tmp_path / "m.safetensors")
    assert all(torch.equal(p, average[name]) for name, p in again.named_parameters())
    assert "MB" in capsys.readouterr().out
