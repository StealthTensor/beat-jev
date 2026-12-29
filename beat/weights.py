"""A finished model in one small file: its weights, and the shape needed to build it again.

The format is safetensors, which holds only numbers and text. Opening one never runs code.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from beat.board_model import BoardModel, Shape

MODELS = Path(__file__).parent.parent / "models"  # not in git


def write(path: Path, model: BoardModel, about: dict[str, str]) -> None:
    """Write the whole file or nothing. `about` is free text for whoever opens the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    save_file(model.state_dict(), draft, metadata={**about, "shape": json.dumps(asdict(model.shape))})
    os.replace(draft, path)


def read(path: Path) -> BoardModel:
    """The model on the processor, ready to choose moves."""
    if not path.exists():
        raise FileNotFoundError(f"no model at {path}; the README says where to download it, scripts/export_weights.py makes one from your own run")
    with safe_open(path, framework="pt") as file:
        about = file.metadata() or {}
    if "shape" not in about:
        raise ValueError(f"{path} is not a model of this project")
    model = BoardModel(Shape(**json.loads(about["shape"])))
    model.load_state_dict(load_file(path))
    return model.eval()
