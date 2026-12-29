"""Judges the moves of the one test score again with a deeper Stockfish search.

Usage: .venv/bin/python -m match.deep_check
The moves were saved when they were scored, so no model is asked anything here. Every position
starts with an empty Stockfish memory, so the result does not depend on the order or the workers.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chess
import chess.engine

from beat.overlap import POST1, TEST_SET
from match.post1 import BLUNDER, MATE_SCORE, STOCKFISH, check_moves, win_percent

RESULTS = Path(__file__).parent.parent / "results"
OUT = RESULTS / "deep-check.json"
DEPTH, WORKERS, POSITIONS = 16, 6, 200
PLAYERS = {"Jev, plain question": "jev_latest_free-described", "Jev, with the extra line": "jev_latest_free-facts"}


def model_moves(name: str) -> list[str]:
    return json.loads((RESULTS / f"test-moves-{name}.json").read_text())


def read_answers(file: Path) -> list[str]:
    """One move per test position, from part 1's saved answers."""
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    picks = {row["position"]: row["san"] for row in rows}
    if len(picks) != POSITIONS or len(rows) != POSITIONS:
        raise ValueError(f"{file.name} has answers for {len(picks)} of {POSITIONS} positions")
    return [picks[position] for position in range(POSITIONS)]


def judge(engine: chess.engine.SimpleEngine, board: chess.Board, moves: set[str]) -> dict[str, float]:
    """The winning chance after each of these moves, and after the best one."""
    limit, memory = chess.engine.Limit(depth=DEPTH), object()  # a new object makes Stockfish forget
    best = board.san(engine.play(board, limit, game=memory).move)
    found = {}
    for san in sorted({best, *moves}):
        score = engine.analyse(board, limit, root_moves=[board.parse_san(san)], game=object())["score"]
        found[san] = round(win_percent(score.relative.score(mate_score=MATE_SCORE)), 2)
    return found


def judge_share(jobs: list[tuple[list[str], set[str]]]) -> list[dict[str, float]]:
    with chess.engine.SimpleEngine.popen_uci(str(STOCKFISH)) as engine:
        engine.configure({"Threads": 1, "Hash": 64})
        return [judge(engine, check_moves(moves), picks) for moves, picks in jobs]


def summed(moves: list[str], worth: list[dict[str, float]]) -> dict[str, Any]:
    losses = [round(max(chances.values()) - chances[san], 2) for san, chances in zip(moves, worth, strict=True)]
    return {"positions": len(losses), "lost": round(sum(losses) / len(losses), 2),
            "blunders": 100 * sum(loss >= BLUNDER for loss in losses) / len(losses), "losses": losses}


def main() -> None:
    games = [item["moves"] for item in json.loads(TEST_SET.read_text())]
    picks = {"night1": model_moves("night1"),
             **{name: read_answers(POST1 / "results/answers" / f"{key}.jsonl") for name, key in PLAYERS.items()}}
    jobs = [(moves, {player[index] for player in picks.values()}) for index, moves in enumerate(games)]
    with ThreadPoolExecutor(WORKERS) as pool:
        shares = list(pool.map(judge_share, [jobs[worker::WORKERS] for worker in range(WORKERS)]))
    worth = [shares[index % WORKERS][index // WORKERS] for index in range(len(jobs))]
    players = {name: summed(moves, worth) for name, moves in picks.items()}
    OUT.write_text(json.dumps({"judge": "Stockfish 19", "depth": DEPTH, "players": players}) + "\n")
    for name, player in players.items():
        print(f"{name}: {player['blunders']:.1f}% blunders, {player['lost']:.2f} lost per move")


if __name__ == "__main__":
    main()
