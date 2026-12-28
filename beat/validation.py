"""The validation set: made exactly like the test set, from other games."""
from __future__ import annotations

import json
from pathlib import Path

import chess

from beat.overlap import boards_along

VALIDATION = Path(__file__).parent.parent / "results/validation.json"


def load_validation(path: Path = VALIDATION) -> list[dict]:
    """Items look like the test set's: {"moves": [uci, ...], "worth": {uci: winning chance}}."""
    return json.loads(path.read_text())


def validation_boards(path: Path = VALIDATION) -> list[chess.Board]:
    """Every validation position and every earlier position of those games."""
    return [board for item in load_validation(path) for board in boards_along(item["moves"])]
