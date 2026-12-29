"""The deeper check judges moves that were saved on the night of the one test. The model is not asked again."""
import json

import pytest

from beat.overlap import TEST_SET

deep_check = pytest.importorskip("match.deep_check", reason="post 1's folder is not next door", exc_type=RuntimeError)


def test_the_saved_moves_are_the_ones_the_test_score_was_made_of():
    moves, scored = deep_check.model_moves("night1"), json.loads((deep_check.RESULTS / "final-night1.json").read_text())
    for item, san, lost in zip(json.loads(TEST_SET.read_text()), moves, scored["lost"], strict=True):
        assert max(item["worth"].values()) - item["worth"][san] == pytest.approx(lost, abs=0.01)


def test_a_player_is_summed_up_from_its_own_moves():
    worth = [{"e4": 60.0, "a4": 40.0}, {"Nf3": 50.0, "h4": 44.0}]
    assert deep_check.summed(["a4", "h4"], worth) == {"positions": 2, "lost": 13.0, "blunders": 50.0, "losses": [20.0, 6.0]}


def test_an_unfinished_player_is_refused(tmp_path):
    file = tmp_path / "x.jsonl"
    file.write_text('{"position": 0, "san": "e4"}\n')
    with pytest.raises(ValueError, match="1 of 200"):
        deep_check.read_answers(file)


def test_the_saved_result_belongs_to_the_saved_moves():
    saved = json.loads(deep_check.OUT.read_text())
    assert saved["depth"] == 16
    for player in saved["players"].values():
        assert len(player["losses"]) == player["positions"] == 200
        assert player["lost"] == pytest.approx(sum(player["losses"]) / 200, abs=0.01)
        assert player["blunders"] == 100 * sum(loss >= deep_check.BLUNDER for loss in player["losses"]) / 200
