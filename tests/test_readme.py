"""Every number in the README and in docs/pilot.md that a saved result can back.

Not covered, because no file in results/ holds them: the pilot's row for the "careful" script, and the 32 and 1.2 million positions in data/.
"""
import json
import re
import statistics as stats
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from beat import overlap, scoring
from beat.board_model import BoardModel, Shape
from beat.validation import load_validation

ROOT = Path(__file__).parent.parent
QUALITY = overlap.POST1 / "results/quality.json"


def words(name: str) -> str:
    """The text of a page without bold, italics and line breaks."""
    return re.sub(r"[*`]|\s+", lambda m: " " if m[0].isspace() else "", (ROOT / name).read_text())


def saved(name: str):
    return json.loads((ROOT / "results" / name).read_text())


def rounded(value: float, places: int = 0) -> str:
    """Rounds halves up, as in part 1."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP))


README, PILOT = words("README.md"), words("docs/pilot.md")
GAMES = [json.loads(file.read_text()) for file in sorted((ROOT / "results/games").glob("night1-*.json"))]


def share_of_blunders(games: list[dict], side: str) -> str:
    moves = [ply["blunder"] for game in games for ply in game["plies"] if ply["by"] == side]
    return rounded(100 * sum(moves) / len(moves), 1) + "%"


@pytest.mark.parametrize("key, label", [
    ("jev-described", "Jev, plain question"),
    ("jev-facts", "Jev, with part 1's extra line about danger"),
    ("careful", 'Script "careful": follows the extra line, no AI'),
    ("greedy", 'Script "greedy": takes the biggest piece'),
])
def test_match_table(key, label):
    games = [game for game in GAMES if game["opponent"] == key]
    won, drawn, lost = (sum(game["score"] == score for game in games) for score in (1.0, 0.5, 0.0))
    blunders = f"{share_of_blunders(games, 'model')} | {share_of_blunders(games, 'opponent')}"
    assert f"| {label} | {len(games)} | {won} | {drawn} | {lost} | {blunders} |" in README


def test_the_games_against_jev():
    games = [game for game in GAMES if game["opponent"].startswith("jev-")]
    assert len(games) == 12 and all(game["score"] == 1.0 for game in games)
    assert all(game["reason"] == "checkmate" for game in GAMES if game["score"] == 1.0)
    assert {game["jevModel"] for game in games} == {"jev-latest:free"}
    assert len({game["opening"] for game in games}) == 3
    speed = stats.median(ply["ms"] for game in games for ply in game["plies"] if ply["by"] == "model")
    assert f"about {rounded(speed)} ms per move" in README


def test_positions_already_seen_in_training():
    seen = [counts for name, counts in saved("seen.json").items() if name.startswith("jev-")]
    known, faced = (sum(counts[key] for counts in seen) for key in ("in_training_data", "positions"))
    assert faced == sum(ply["by"] == "model" for game in GAMES if game["opponent"].startswith("jev-") for ply in game["plies"])
    assert f"Of the {faced} positions it faced against Jev, {known} ({rounded(100 * known / faced)}%) were" in README
    assert f"The other {faced - known} were not" in README


def test_the_one_score_on_the_test_positions():
    final = saved("final-night1.json")
    assert final["positions"] == len(final["lost"]) == 200
    assert scoring.summary(final["lost"]) == {key: pytest.approx(final[key]) for key in ("loss", "blunders", "best")}
    low, high = (rounded(value, 1) for value in final["loss_95"])
    assert f"| night1 | 3 to 5 in 100 | {rounded(final['loss'], 1)} ({low} to {high}) |" in README
    low, high = (rounded(value, 1) for value in final["blunders_95"])
    assert f"It finds {rounded(final['blunders'], 1)}% blunders for night1 (95% interval {low}% to {high}%)" in README


def test_the_deeper_check():
    players = saved("deep-check.json")["players"]
    table = [f"| {name} | {rounded(player['blunders'], 1)}% | {rounded(player['lost'], 1)} |"
             for name, player in players.items()]
    assert "| Player | Blunders, depth 16 | Lost per move, depth 16 | |---|---:|---:| " + " ".join(table) in README


def test_the_lower_number_never_stands_alone():
    """3 in 100 is the quick judge's answer, so every page that has it must also have the deeper one."""
    assert README.count("3 to 5 in 100") >= 2
    for sentence in re.findall(r"[^.|]*\b3(?:\.0)?(?: in 100|%)[^|]*", README):
        assert "5" in sentence, sentence


@pytest.mark.skipif(not QUALITY.exists(), reason="post 1's results are not next door")
@pytest.mark.parametrize("player, label", [
    ("jev_latest_free-facts", "Jev, with the extra line"), ("jev_latest_free-described", "Jev, plain question"),
    ("careful", 'Script "careful"'), ("random", "Random moves"),
])
def test_part_1s_rows(player, label):
    (row,) = [row for row in json.loads(QUALITY.read_text()) if row["player"] == player]
    loss = f"{rounded(row['loss'], 1)} ({rounded(row['low'], 1)} to {rounded(row['high'], 1)})"
    assert f"| {label} | {rounded(row['blunders'])}% | {loss} |" in README


@pytest.mark.skipif(not QUALITY.exists(), reason="post 1's results are not next door")
def test_the_short_version_names_the_same_blunders_as_the_table():
    blunders = {row["player"]: rounded(row["blunders"]) for row in json.loads(QUALITY.read_text())}
    plain, helped = blunders["jev_latest_free-described"], blunders["jev_latest_free-facts"]
    assert f"Jev blunders on {plain} in 100, or {helped} with a script" in README


def test_the_training_night():
    last = saved("pilots.json")["night1"][-1]
    assert f"{rounded(last['samples'] / 1e6)} million positions drawn in {rounded(last['minutes'] / 60, 1)} hours" in README
    assert f"lost {rounded(last['val_loss'], 2)} points per move there, with {rounded(last['val_blunders'], 1)}% blunders" in README
    items = load_validation()
    assert f"{len(items)} validation positions from {len({item['seed'] for item in items})} other games" in README
    weights = sum(p.numel() for p in BoardModel(Shape(patterns=16)).parameters())
    assert set(re.findall(r"([\d.]+) million weights", README)) == {rounded(weights / 1e6, 1)}
    assert set(re.findall(r"([\d.]+) hours", README)) == {rounded(last["minutes"] / 60, 1)}


@pytest.mark.parametrize("run, row, label", [
    ("pilot-a", 0, "A: LFM3 1.7B + LoRA"), ("pilot-a", -1, "A: LFM3 1.7B + LoRA"),
    ("b5-static", -1, "B: fixed patterns, 6.6 million weights"),
    ("b5-patterns", -1, "B: patterns follow the position, 7.4 million weights"),
])
def test_pilot_table(run, row, label):
    log = saved("pilots.json")[run][row]
    speed = log["per_second"] if log["per_second"] < 100 else round(log["per_second"], -2)
    if run == "pilot-a":
        speed = saved("pilots.json")[run][0]["per_second"]  # its last row covers only a few seconds
    cells = [f"{log['minutes']:.0f} min", f"{log['samples']:,}", f"{speed:,}", f"{rounded(log['peak_vram_mb'] / 1000, 1)} GB",
             rounded(log["val_loss"], 1), rounded(log["val_blunders"], 1) + "%"]
    assert f"| {label} | {' | '.join(cells)} |" in PILOT


def test_random_moves_on_the_validation_positions():
    costs = [[max(item["worth"].values()) - worth for worth in item["worth"].values()] for item in load_validation()]
    lost = stats.mean(stats.mean(cost) for cost in costs)
    blunders = 100 * stats.mean(sum(value >= scoring.BLUNDER for value in cost) / len(cost) for cost in costs)
    assert f"| Random moves | | | | | {rounded(lost, 1)} | {rounded(blunders, 1)}% |" in PILOT


@pytest.mark.parametrize("page", ["README.md", "docs/pilot.md", "docs/training.md"])
def test_links_to_files_work(page):
    text = (ROOT / page).read_text()
    targets = [target.split("#")[0] for target in re.findall(r"\]\((?!http)([^)]+)\)", text)]
    assert all(((ROOT / page).parent / target).exists() for target in targets if target)
