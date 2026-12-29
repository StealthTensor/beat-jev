"""Collects everything the part 2 clip shows, so no number or quote on screen is typed by hand.

Usage: .venv/bin/python -m match.clip_data night1-jev-described-italian-w
Writes clip/data.json from the saved games, scores, training log and training files.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator

import chess
import numpy as np
import torch

from beat import shards
from beat.encode import MINE, SQUARES, THEIRS
from beat.engine import win_percent
from match.deep_check import OUT as DEEP_CHECK
from match.play import GAMES
from match.post1 import OPENINGS, POST1, Referee, check_moves
from scripts.train import ROOT, build

CLIP = ROOT / "clip"
OUT, CROWD = CLIP / "data.json", CLIP / "crowd.json"
RUN = ROOT / "runs/night1"
GROUPS = {"jev-described": "Jev", "jev-facts": "Jev, warned"}
RIVALS = {"qwen-described": "Qwen3.5 4B", "jev_latest_free-described": "Jev", "jev_latest_free-facts": "Jev, warned about danger"}
MINE_NAME = "My model"
WALL = 98  # boards around the one in the middle, 11 by 9 in all
THEIR_QUEEN = 1 + (MINE + THEIRS).index("q")
FAR, BAD = 3, 30.0  # squares an arrow must span, winning chance the first guess must throw away
LOOK_THROUGH = 5000

WhiteShare = Callable[[chess.Board], float]


def fight(game: dict[str, Any], white_share: WhiteShare) -> dict[str, Any]:
    """The game as the page plays it: every position, the options, and my model's winning chance."""
    opening = OPENINGS[game["opening"]].split()
    board, is_white, plies = check_moves(opening), game["modelColor"] == "white", []
    for ply in game["plies"]:
        options = [{"san": san, "uci": board.parse_san(san).uci(), "p": p} for san, p in ply["options"].items()]
        taken = board.piece_type_at(chess.parse_square(ply["uci"][2:4]))
        board.push_uci(ply["uci"])
        share = {"1-0": 1.0, "0-1": 0.0}.get(board.result()) if board.is_checkmate() else white_share(board)
        plies.append({
            "by": "mine" if ply["by"] == "model" else "jev", "san": ply["san"], "uci": ply["uci"], "fen": board.fen(),
            "blunder": ply["blunder"], "loss": ply["loss"], "taken": chess.piece_name(taken) if taken else None,
            "options": options, "share": round(share if is_white else 1 - share, 3),
        })
    return {
        "mineIsWhite": is_white, "reason": game["reason"], "result": game["result"], "moves": game["fullMoves"], "opening": opening,
        "openingFens": [check_moves(opening[:count]).fen() for count in range(len(opening) + 1)], "plies": plies,
    }


def tiles() -> list[dict[str, Any]]:
    """The games against Jev, one square each."""
    found = []
    for key, name in GROUPS.items():
        for path in sorted(GAMES.glob(f"night1-{key}-*.json")):
            game = json.loads(path.read_text())
            found.append({"id": path.stem, "row": name, "mineIsWhite": game["modelColor"] == "white", "score": game["score"]})
    return found


def last_time() -> dict[str, int]:
    """How Jev did against the four chatbots in part 1."""
    games = [json.loads(path.read_text()) for path in sorted((POST1 / "results/games").glob("*.json"))]
    plain = [game["jevScore"] for game in games if game["style"] == "described"]
    return {"games": len(plain), "lost": plain.count(0.0)}


def saved_scores() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return json.loads((POST1 / "results/quality.json").read_text()), json.loads((ROOT / "results/final-night1.json").read_text())


def bars(rows: list[dict[str, Any]], mine: dict[str, Any]) -> list[dict[str, Any]]:
    found = {row["player"]: row for row in rows}
    unfinished = [key for key in RIVALS if not found[key]["complete"]]
    if unfinished:
        raise ValueError(f"not finished: {unfinished}")
    rivals = [{"name": name, "mistakes": found[key]["blunders"]} for key, name in RIVALS.items()]
    return [*rivals, {"name": MINE_NAME, "mistakes": mine["blunders"]}]


def night(log: list[dict[str, Any]]) -> dict[str, Any]:
    """When the training started, how long it took and how many positions went past."""
    first, last = log[0], log[-1]
    start = datetime.strptime(first["time"], "%H:%M:%S") - timedelta(minutes=first["minutes"], seconds=-30)  # to the nearest minute
    return {"start": start.strftime("%H:%M"), "minutes": round(last["minutes"]), "positions": last["samples"]}


def placement(codes: np.ndarray) -> str:
    """64 training numbers back to a board, as the model saw it: its own pieces are White."""
    board = chess.Board(None)
    for square, code in enumerate(codes.tolist()):
        if code:
            board.set_piece_at(square, chess.Piece.from_symbol((MINE + THEIRS)[code - 1]))
    return board.board_fen()


def move_name(number: int) -> str:
    start, end = divmod(int(number), SQUARES)
    return chess.square_name(start) + chess.square_name(end)


def judged(shard: shards.Shard, row: int) -> tuple[np.ndarray, np.ndarray]:
    part = slice(shard.starts[row], shard.starts[row] + shard.count[row])
    return shard.moves[part].astype(np.int64), shard.worth[part] / shards.STEPS


def untrained() -> torch.nn.Module:
    """The model as it was before its first training step: same seed, same starting weights."""
    options = torch.load(RUN / "checkpoint.pt", map_location="cpu", weights_only=True)["options"]
    torch.manual_seed(0)
    return build(argparse.Namespace(**options)).eval()


def examples(shard: shards.Shard, model: torch.nn.Module, batch: int = 250) -> Iterator[tuple[int, int, int, float]]:
    """For each position: its row, the untrained model's pick, Stockfish's pick, and what the first one loses."""
    squares = torch.from_numpy(shards.unpack(shard.squares[:LOOK_THROUGH])).long()
    state = torch.from_numpy(shard.state[:LOOK_THROUGH].copy()).long()
    for first in range(0, len(squares), batch):
        with torch.no_grad():
            scores = model(squares[first:first + batch], state[first:first + batch])[0].numpy()
        for row, liked in enumerate(scores, start=first):
            moves, worth = judged(shard, row)
            guess, best = liked[moves].argmax(), worth.argmax()
            yield row, int(moves[guess]), int(moves[best]), float(worth[best] - worth[guess])


def lesson(shard: shards.Shard, model: torch.nn.Module) -> dict[str, Any]:
    """The first training position where one piece could take a queen and the untrained model moved it elsewhere."""
    codes = shards.unpack(shard.squares[:LOOK_THROUGH])
    for row, guess, best, loss in examples(shard, model):
        ends = [(number // SQUARES, number % SQUARES) for number in (guess, best)]
        is_clear = ends[0][0] == ends[1][0] and all(chess.square_distance(*pair) >= FAR for pair in ends)
        if is_clear and codes[row][ends[1][1]] == THEIR_QUEEN and loss >= BAD:
            return {"fen": placement(codes[row]), "guess": move_name(guess), "best": move_name(best), "loss": round(loss, 1)}
    raise LookupError("no clear example in the first training file")


def wall(files: list[Path], count: int, seed: int = 1) -> list[dict[str, str]]:
    """Random training positions with Stockfish's pick, the same number from each file."""
    rng, boards = np.random.default_rng(seed), []
    for index, file in enumerate(files):
        shard = shards.load(file)
        wanted = count // len(files) + (index < count % len(files))
        for row in rng.choice(len(shard), wanted, replace=False):
            moves, worth = judged(shard, row)
            boards.append({"fen": placement(shards.unpack(shard.squares[row:row + 1])[0]), "best": move_name(moves[worth.argmax()])})
    return [boards[index] for index in rng.permutation(len(boards))]


def crowd() -> dict[str, str]:
    """The heckles, exactly as Qwen wrote them."""
    saved = json.loads(CROWD.read_text())
    return {moment: saved["lines"][moment][seed] for moment, seed in saved["shown"].items()}


def deep_blunders() -> float:
    return json.loads(DEEP_CHECK.read_text())["players"]["night1"]["blunders"]


def collect(game_id: str) -> dict[str, Any]:
    own, lichess = (sorted((ROOT / "data" / folder).glob("*.npz")) for folder in ("games", "lichess"))
    with Referee(depth=10) as referee:
        shown = fight(json.loads((GAMES / f"{game_id}.json").read_text()),
                      lambda board: win_percent(referee.white_centipawns(board)) / 100)
    return {
        "id": game_id, "fight": shown, "tiles": tiles(), "last": last_time(), "bars": bars(*saved_scores()),
        "deepCheck": deep_blunders(), "crowd": crowd(),
        "night": night([json.loads(line) for line in (RUN / "log.jsonl").read_text().splitlines()]),
        "lesson": lesson(shards.load(own[0]), untrained()), "wall": wall([own[1], *lichess[:3]], WALL),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("game")
    data = collect(parser.parse_args().game)
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"{OUT}: {len(data['fight']['plies'])} moves, {len(data['tiles'])} games, {len(data['wall'])} boards on the wall")


if __name__ == "__main__":
    main()
