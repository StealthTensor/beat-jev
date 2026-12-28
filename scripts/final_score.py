"""Scores a finished model on post 1's 200 test positions. Meant to be run once per candidate.

Usage: .venv/bin/python -m scripts.final_score NAME
It only reads the positions and Stockfish's verdicts. Nothing Jev answered is read here,
in training, in choosing a model or in deciding when to stop.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from beat.overlap import TEST_SET
from beat.scoring import BLUNDER, interval, losses, prepare, summary
from scripts.train import ROOT, load_finished


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    name = parser.parse_args().name
    out = ROOT / "results" / f"final-{name}.json"
    if out.exists():
        sys.exit(f"{name} already has its final score in {out}; scoring again would be picking on the test set")
    model, minutes = load_finished(name)
    items = json.loads(TEST_SET.read_text())
    with torch.autocast("cuda", torch.bfloat16):
        lost = losses(model, prepare(items, "cuda"), 50)
    blunders = interval(lost, lambda v: 100 * sum(x >= BLUNDER for x in v) / len(v))
    result = {"name": name, "positions": len(items), "trained_minutes": round(minutes, 1), "scored": time.strftime("%F %T"),
              **summary(lost), "loss_95": interval(lost), "blunders_95": blunders, "lost": lost}
    out.write_text(json.dumps(result))
    print(json.dumps({key: value for key, value in result.items() if key != "lost"}, indent=1))


if __name__ == "__main__":
    main()
