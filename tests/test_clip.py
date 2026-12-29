"""The clip shows only numbers from saved results, and its server hands out only the clip's own files."""
import http.client
import json
import threading

import chess
import pytest

from beat.encode import as_arrays

clip_data = pytest.importorskip("match.clip_data", reason="post 1's folder is not next door", exc_type=RuntimeError)
from match import clip_server  # noqa: E402

GAME = "night1-jev-described-italian-w"
LOG = [{"time": "23:35:00", "minutes": 16.0, "samples": 200}, {"time": "04:49:19", "minutes": 330.0, "samples": 5000}]


@pytest.fixture
def server(tmp_path):
    mine, shared = tmp_path / "mine", tmp_path / "shared"
    for folder, files in ((mine, {"clip.html": "part 2"}), (shared, {"clip.html": "part 1", "js/board.js": "board"})):
        for name, text in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text)
    (tmp_path / "secret.txt").write_text("secret")
    running = clip_server.make_server(0, [mine, shared])
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield running.server_address[1]
    running.shutdown()
    running.server_close()


def ask(port, path, host=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request("GET", path, headers={"host": host or f"127.0.0.1:{port}"})
    answer = connection.getresponse()
    return answer.status, answer.read().decode()


def test_our_own_files_win_and_part_1_fills_the_gaps(server):
    assert ask(server, "/clip.html?record=1&game=x") == (200, "part 2")
    assert ask(server, "/js/board.js") == (200, "board")
    assert ask(server, "/nothing.js")[0] == 404


@pytest.mark.parametrize("path", ["/../secret.txt", "/js/../../secret.txt", "/%2e%2e/secret.txt", "//secret.txt", "/", "/js"])
def test_nothing_outside_the_two_folders_is_served(server, path):
    status, body = ask(server, path)
    assert status == 404 and "secret" not in body


def test_other_websites_cannot_use_the_server(server):
    assert ask(server, "/clip.html", host="evil.example")[0] == 403


def test_every_move_gets_its_position_its_options_and_a_winning_chance():
    game = json.loads((clip_data.GAMES / f"{GAME}.json").read_text())
    fight = clip_data.fight(game, lambda board: 0.6 if board.turn else 0.4)
    assert len(fight["openingFens"]) == len(fight["opening"]) + 1
    assert chess.Board(fight["plies"][-1]["fen"]).is_checkmate()
    assert fight["plies"][-1]["share"] == 1.0 and fight["moves"] == 10
    for ply in fight["plies"]:
        assert ply["by"] in ("mine", "jev") and ply["uci"] in {option["uci"] for option in ply["options"]}
    assert [ply["san"] for ply in fight["plies"] if ply["blunder"]] == ["Bxf2+", "Qh4+"]


def test_a_game_with_the_model_as_black_counts_from_blacks_side():
    game = json.loads((clip_data.GAMES / "night1-jev-described-italian-b.json").read_text())
    fight = clip_data.fight(game, lambda board: 0.9)  # White is winning
    assert fight["mineIsWhite"] is False
    assert fight["plies"][0]["share"] == pytest.approx(0.1) and fight["plies"][-1]["share"] == 1.0


def test_a_position_survives_the_trip_through_the_training_numbers():
    board = chess.Board("r3k2r/pp3ppp/2n5/3pP3/8/2N5/PPP2PPP/R3K2R b KQkq - 0 1")
    for given in (board, board.mirror()):  # the model sees both the same way
        assert clip_data.placement(as_arrays([given])[0][0]) == board.mirror().board_fen()


def test_the_night_starts_and_ends_when_the_log_says():
    assert clip_data.night(LOG) == {"start": "23:19", "minutes": 330, "positions": 5000}


def test_a_bar_is_never_drawn_from_an_unfinished_score():
    rows = [{"player": key, "blunders": 50.0, "complete": True} for key in clip_data.RIVALS]
    assert [bar["mistakes"] for bar in clip_data.bars(rows, {"blunders": 3.0})] == [50.0, 50.0, 50.0, 3.0]
    with pytest.raises(ValueError, match="not finished"):
        clip_data.bars([{**rows[0], "complete": False}, *rows[1:]], {"blunders": 3.0})


@pytest.mark.skipif(not clip_data.OUT.exists(), reason="run match.clip_data first")
def test_the_saved_page_data_still_matches_the_results():
    saved = json.loads(clip_data.OUT.read_text())
    assert saved["tiles"] == clip_data.tiles()
    assert saved["bars"] == clip_data.bars(*clip_data.saved_scores())
    assert saved["last"] == clip_data.last_time()
    assert saved["deepCheck"] == json.loads(clip_data.DEEP.read_text())["blunders"]
    lines = json.loads(clip_data.CROWD.read_text())
    assert set(saved["crowd"].values()) <= {line for group in lines["lines"].values() for line in group}
