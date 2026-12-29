"""Adds the validation scores of every run on this computer to results/pilots.json and prints them all.

Usage: .venv/bin/python -m scripts.pilot_table
"""
from __future__ import annotations

import json

from scripts.train import ROOT


def main() -> None:
    table = ROOT / "results/pilots.json"
    kept = json.loads(table.read_text()) if table.exists() else {}
    here = {path.parent.name: [json.loads(line) for line in path.read_text().splitlines()] for path in sorted(ROOT.glob("runs/*/log.jsonl"))}
    logs = {**kept, **here}
    table.write_text(json.dumps(logs, indent=1))
    print(f"{'run':14}{'minutes':>8}{'positions':>12}{'a second':>10}{'VRAM MB':>9}{'lost':>7}{'blunders':>10}{'best':>7}")
    for name, lines in logs.items():
        for row in lines:
            print(f"{name:14}{row['minutes']:8}{row['samples']:12,}{row['per_second']:10}{row['peak_vram_mb']:9}"
                  f"{row['val_loss']:7}{row['val_blunders']:9}%{row['val_best']:6}%")


if __name__ == "__main__":
    main()
