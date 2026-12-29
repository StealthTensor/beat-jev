# beat-jev

Can a model trained on one laptop pick better chess moves than Jev? Pilot for post 3.

Two candidates, same data, same loss, same validation set:

| | what it is | how it answers |
|---|---|---|
| A `language` | LFM3 1.7B with LoRA, reads the board as text | a score for every move at once |
| B `board` | a small transformer trained from scratch on the 64 squares | a score for every move at once |

Neither gets warnings about hanging pieces, and neither searches ahead: one look, one move.

## Rules

1. Only Stockfish labels. Jev's answers are never used for training, for choosing a model or
   for deciding when to stop. `tests/test_rules.py` checks that no code opens them.
2. No test position, and no earlier position of the same games, is in the training or
   validation data, colour-flipped copies included. `tests/test_overlap.py` checks every file.
3. Choices are made on the validation set. The 200 test positions are scored once per
   candidate, by `scripts/final_score.py`, which refuses to run twice.

## Pilot, 28 December 2026

Scores on the 999 validation positions: average winning chance thrown away, and share of
blunders (15 points or more). One RTX 4050 laptop card, same loss and the same two sources for both. The mix differed: A
drew 25% from our own sloppy games, B about 5%.

| | training | positions seen | a second | peak memory | lost | blunders |
|---|---|---|---|---|---|---|
| random moves | | | | | 22.7 | 53.4% |
| "careful" script from post 1 | | | | | 9.4 | 20.1% |
| A: LFM3 1.7B + LoRA | 5 min | 2,048 | 7 | 4.4 GB | 17.8 | 41.2% |
| A: LFM3 1.7B + LoRA | 15 min | 6,096 | 7 | 4.4 GB | 17.0 | 40.8% |
| B: from scratch, 6.6M, fixed geometry | 5 min | 907,776 | 3,100 | 2.9 GB | 4.5 | 9.4% |
| B: from scratch, geometry follows the position | 5 min | 624,128 | 2,500 | 3.2 GB | 4.3 | 8.3% |

B won and trains overnight. The two versions of B are too close to call on validation alone;
the second learned more from fewer positions. Per position seen, the language model learns
far faster; it is the speed that decides. The validation set is slightly easier than the test
set: random moves lose 22.7 here and 24.1 there.

LFM3's weights (3.5 GB) were deleted after the pilot to save space. To train A again:
`curl -L -o data/lfm3/model.safetensors https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/model.safetensors`

## Overnight run, 29 December 2026

`night1`: 7.4 million weights, 5.5 hours on the laptop card, 57 million positions drawn from the training files.

| | positions | lost (95% range) | blunders (95% range) |
|---|---|---|---|
| validation | 999 | 1.89 | 2.5% |
| **post 1's test set, scored once** | 200 | **2.3** (1.6 to 3.1) | **3%** (1% to 5.5%) |

Post 1's own scoring code gives the same numbers for the same moves. A move takes about 5 ms on the
graphics card and 16 ms on the processor (medians, one position at a time).

The test set was judged by a quick Stockfish search (depth 9). Judged again at depth 16, the same moves
hold 5.0% blunders and lose 2.6, so "3 to 5 in 100" is the fair way to say it. Post 1's players also look
about two points worse under the deeper judge, and the order stays the same.

Before scoring, the overlap test was run again on every training file, those labelled overnight included.

What this does not show: the model only plays chess, and it was trained on Stockfish's verdicts and
judged by Stockfish. Part of its training data is made the same way as the test set.

## Data

- **Lichess evaluations** (CC0): real positions, up to five best moves each, judged by Stockfish.
- **Own sloppy games**: like the test set, 20-50% random moves, every legal move judged at depth 6.
- **Validation**: 999 positions from 363 new games, made exactly like the test set (depth 9).

## Matches

`match/` plays a finished model against Jev and post 1's scripts, with post 1's rules and openings. It
needs [jev-vs-slm](https://github.com/StealthTensor/jev-vs-slm) next door. Nothing in it is used for
training, and `tests/test_rules.py` checks that the training code never imports it.

`night1`, 29 December 2026:

| Opponent | Games | Won | Drawn | Lost | `night1` blunders | Opponent's blunders |
|---|---:|---:|---:|---:|---:|---:|
| Jev (`jev-latest:free`), plain question | 6 | 6 | 0 | 0 | 0.0% | 12.5% |
| Jev (`jev-latest:free`), with post 1's extra line | 6 | 6 | 0 | 0 | 0.8% | 3.4% |
| Script "careful" (follows the extra line, no AI) | 16 | 15 | 1 | 0 | 1.1% | 7.0% |
| Script "greedy" (biggest capture) | 8 | 8 | 0 | 0 | 0.0% | 7.5% |

Every win is a checkmate. The Jev games use three openings, each with both colours. `night1` never gets the
extra line and doesn't look ahead. Blunders here are judged at depth 10, on the moves of these games, so they
are not comparable with the 200 test positions.

Is it only remembering? `match/seen.py` looks up every position the model faced: 43 of the 188 against Jev
(23%) were in the training data. The other 145 were new to it. 12 games are enough to show who is stronger
here, not by how much.

## Run

```bash
.venv/bin/python -m scripts.make_validation --count 1000   # already in results/
.venv/bin/python -m scripts.make_games --workers 6 --until 05:00
.venv/bin/python -m scripts.get_lichess --file data/raw/data_0000.parquet
scripts/overnight.sh NAME --minutes 300 --until 05:15      # resumes, waits for power and the graphics card
.venv/bin/python -m scripts.final_score NAME               # once
.venv/bin/python -m match.play NAME careful                 # or greedy, random, jev-described, jev-facts
.venv/bin/python -m match.seen                              # match positions it had trained on
OMP_NUM_THREADS=1 .venv/bin/python -m pytest
```

Progress is in `runs/NAME/log.jsonl`. Stop a run with `kill $(cat runs/NAME/pid)`; the same
command continues it.

## Sources

[Lichess evaluations](https://database.lichess.org/#evals) ·
[LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) (LFM Open License v1.0) ·
[Amortized planning with large-scale transformers](https://arxiv.org/abs/2402.04494) ·
[Pawn](https://huggingface.co/d3xvn/pawn), whose recipe candidate B borrows from
