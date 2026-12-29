"""Writes the averaged weights of a finished run to one small file, without the training state.

Usage: .venv/bin/python -m scripts.export_weights night1
The file goes to models/night1.safetensors, which is not in git. scripts/play.py plays with it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from beat import weights
from beat.board_model import BoardModel
from scripts.train import load_finished


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="a folder in runs/")
    parser.add_argument("--out", type=Path, help="where to write it (default: models/NAME.safetensors)")
    options = parser.parse_args()
    model, minutes = load_finished(options.name, "cpu")
    if not isinstance(model, BoardModel):
        parser.error(f"{options.name} is a language model; only models trained from scratch can be exported")
    path = options.out or weights.MODELS / f"{options.name}.safetensors"
    weights.write(path, model, {"name": options.name, "trained_minutes": f"{minutes:.0f}"})
    count = sum(p.numel() for p in model.parameters())
    print(f"{path}: {count:,} weights, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
