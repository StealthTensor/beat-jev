"""Post 1's match rules, judge and Jev player, used as they are from the folder next door."""
from __future__ import annotations

import importlib.util
import sys

from beat.overlap import POST1

if not (POST1 / "arena").is_dir():
    raise RuntimeError(f"post 1's code is not in {POST1}; clone github.com/StealthTensor/jev-vs-slm there or set JEV_VS_SLM")
sys.path.append(str(POST1))

from arena import jev_client  # noqa: E402
from arena.jev_cache import BRIEF_S, SavedAsk  # noqa: E402
from arena.jev_client import JevLimit  # noqa: E402
from arena.match import GameRecord, adjudicate, final_board, play_game, to_pgn  # noqa: E402
from arena.players import CarefulPlayer, Decision, GreedyPlayer, JevPlayer, Player, RandomPlayer  # noqa: E402
from arena.position import check_moves  # noqa: E402
from arena.referee import BLUNDER, MATE_SCORE, STOCKFISH, Referee, win_percent  # noqa: E402

# its module is called "scripts" too, so it is loaded by path
_spec = importlib.util.spec_from_file_location("post1_tournament", POST1 / "scripts/tournament.py")
_tournament = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tournament)
OPENINGS: dict[str, str] = _tournament.OPENINGS
