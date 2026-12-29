"""Plays a finished model against Jev or one of post 1's scripts, every opening with both colours.

Usage: .venv/bin/python -m match.play night1 jev-described --openings 3
Opponents: jev-described, jev-facts (with post 1's extra line), careful, greedy, random.
Games are saved one by one in results/games/, so a run can be stopped and picked up again.
Exits with code 75 when Jev's daily limit is used up. Nothing in here is ever used for training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from match import post1
from match.players import BoardPlayer
from match.post1 import OPENINGS, Player
from scripts.train import ROOT, load_finished

GAMES = ROOT / "results/games"
JEV_MEMORY = ROOT / "results/jev_match.jsonl"
SCRIPTED = {"careful": post1.CarefulPlayer, "greedy": post1.GreedyPlayer, "random": post1.RandomPlayer}
JEV_STYLES = {"jev-described": "described", "jev-facts": "facts"}
TOP_MOVES, TRY_LATER = 5, 75


def make_opponent(key: str, seed: int) -> Player:
    if key in JEV_STYLES:
        return post1.JevPlayer(JEV_STYLES[key], post1.SavedAsk(JEV_MEMORY, patience_s=post1.BRIEF_S))
    return SCRIPTED[key](seed)


def judged_plies(record: post1.GameRecord, ours: str) -> list[dict[str, Any]]:
    board, plies = post1.check_moves(record.opening), []
    with post1.Referee(depth=10) as referee:
        for ply in record.plies:
            loss, made = referee.judge(board).loss(ply.decision.san), ply.decision
            plies.append({
                "by": "model" if ply.color == ours else "opponent", "san": made.san, "uci": ply.uci,
                "ms": round(made.latency_ms, 1), "loss": round(loss, 1), "blunder": loss >= post1.BLUNDER,
                "options": {san: round(p, 4) for san, p in list((made.probabilities or {}).items())[:TOP_MOVES]},
            })
            board.push_uci(ply.uci)
    return plies


def play(model: Player, opponent: Player, key: str, opening: str, model_white: bool) -> dict[str, Any]:
    white, black = (model, opponent) if model_white else (opponent, model)
    record = post1.play_game(white, black, tuple(OPENINGS[opening].split()))
    if record.result == "*":
        with post1.Referee() as referee:
            record = post1.adjudicate(record, referee.white_centipawns(post1.final_board(record)))
    return {
        "model": model.name, "opponent": key, "opening": opening, "modelColor": "white" if model_white else "black",
        "jevModel": post1.jev_client.model() if key in JEV_STYLES else None, "result": record.result,
        "reason": record.reason, "score": record.score_for(model.name), "fullMoves": post1.final_board(record).fullmove_number,
        "plies": judged_plies(record, "white" if model_white else "black"), "pgn": post1.to_pgn(record),
    }


def saved_game(folder: Path, model: Player, key: str, opening: str, model_white: bool, seed: int) -> dict[str, Any]:
    path = folder / f"{model.name}-{key}-{opening}-{'w' if model_white else 'b'}.json"
    if path.exists():
        return json.loads(path.read_text())
    game = play(model, make_opponent(key, seed), key, opening, model_white)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(game, indent=1))
    print(f"{path.stem}: {game['result']} {game['reason']}, model scored {game['score']}", flush=True)
    return game


def summary(games: list[dict[str, Any]]) -> str:
    count = lambda score: sum(game["score"] == score for game in games)  # noqa: E731

    def blunders(side: str) -> float:
        moves = [ply["blunder"] for game in games for ply in game["plies"] if ply["by"] == side]
        return 100 * sum(moves) / max(len(moves), 1)

    return (f"{len(games)} games: model +{count(1.0)} ={count(0.5)} -{count(0.0)}, "
            f"blunders model {blunders('model'):.1f}% / opponent {blunders('opponent'):.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("opponent", choices=[*JEV_STYLES, *SCRIPTED])
    parser.add_argument("--openings", type=int, default=3)
    options = parser.parse_args()
    model = BoardPlayer(load_finished(options.name, "cpu")[0], options.name)
    jobs = [(opening, white) for opening in list(OPENINGS)[: options.openings] for white in (True, False)]
    try:
        games = [saved_game(GAMES, model, options.opponent, *job, seed) for seed, job in enumerate(jobs)]
    except post1.JevLimit as limit:
        print(limit, flush=True)
        sys.exit(TRY_LATER)
    print(summary(games))


if __name__ == "__main__":
    main()
