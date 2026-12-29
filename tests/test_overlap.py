"""The promise of the whole project: the model never trained on a test position."""
import json

import chess
import numpy as np
import pytest

from beat import overlap, shards
from beat.encode import as_arrays
from beat.validation import VALIDATION, load_validation, validation_boards
from scripts.make_games import DATA

FILES = sorted(DATA.glob("*/*.npz"))
needs_test_set = pytest.mark.skipif(not overlap.TEST_SET.exists(), reason="post 1's test set is not here")


def test_equal_boards_match_and_others_do_not():
    boards = overlap.boards_along(["e2e4", "e7e5", "g1f3"])
    squares, _ = as_arrays(boards)
    assert len(np.unique(overlap.fingerprints(squares))) == 4
    assert not overlap.allowed(squares, overlap.forbidden(boards)).any()


def test_catches_a_colour_flipped_copy_and_other_castling_rights():
    board = chess.Board("r3k2r/pp3ppp/2n5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq - 0 1")
    no_rights = chess.Board("r3k2r/pp3ppp/2n5/3pP3/8/2N5/PPP2PPP/R3K2R w - - 0 1")
    squares, _ = as_arrays([board.mirror(), no_rights])
    assert not overlap.allowed(squares, overlap.forbidden([board])).any()


def test_says_how_to_get_a_missing_test_set(tmp_path):
    with pytest.raises(FileNotFoundError, match="JEV_VS_SLM"):
        overlap.test_boards(tmp_path / "positions.json")


@needs_test_set
def test_bans_all_200_positions_and_the_games_before_them():
    items = json.loads(overlap.TEST_SET.read_text())
    final = [overlap.boards_along(item["moves"])[-1] for item in items]
    assert len(items) == 200
    assert not overlap.allowed(as_arrays(final)[0], overlap.forbidden(overlap.test_boards())).any()
    assert len(overlap.test_boards()) == sum(len(item["moves"]) + 1 for item in items)


@needs_test_set
@pytest.mark.skipif(not VALIDATION.exists(), reason="no validation set yet")
def test_validation_positions_are_not_test_positions():
    boards = [overlap.boards_along(item["moves"])[-1] for item in load_validation()]
    assert overlap.allowed(as_arrays(boards)[0], overlap.forbidden(overlap.test_boards())).all()


@needs_test_set
@pytest.mark.skipif(not FILES, reason="no training data yet")
def test_no_training_file_holds_a_test_or_validation_position():
    """Checked twice: with the fingerprints, and square by square without them."""
    boards = overlap.test_boards() + validation_boards()
    banned, exact = overlap.forbidden(boards), shards.pack(as_arrays(boards)[0])
    first_squares, whole = exact.view("<u8")[:, 0], {row.tobytes() for row in exact}
    checked = similar = 0
    for file in FILES:
        packed = shards.load(file).squares
        assert overlap.allowed(shards.unpack(packed), banned).all(), f"{file} holds a banned position"
        close = packed[np.isin(packed.view("<u8")[:, 0], first_squares)]
        assert not any(row.tobytes() in whole for row in close), f"{file} holds a banned position"
        checked, similar = checked + len(packed), similar + len(close)
    print(f"checked {checked} positions in {len(FILES)} files, {similar} of them square by square")
