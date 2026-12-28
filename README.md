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

## Data

- **Lichess evaluations** (CC0): real positions, up to five best moves each, judged by Stockfish.
- **Own sloppy games**: like the test set, 20-50% random moves, every legal move judged at depth 6.
- **Validation**: 999 positions from 363 new games, made exactly like the test set (depth 9).

## Run

```bash
.venv/bin/python -m scripts.make_validation --count 1000   # already in results/
.venv/bin/python -m scripts.make_games --workers 6 --until 05:00
.venv/bin/python -m scripts.get_lichess --file data/raw/data_0000.parquet
scripts/overnight.sh NAME --minutes 300 --until 05:15      # resumes, waits for power and the graphics card
.venv/bin/python -m scripts.final_score NAME               # once
OMP_NUM_THREADS=1 .venv/bin/python -m pytest
```

Progress is in `runs/NAME/log.jsonl`. Stop a run with `kill $(cat runs/NAME/pid)`; the same
command continues it.

## Sources

[Lichess evaluations](https://database.lichess.org/#evals) ·
[LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) (LFM Open License v1.0) ·
[Amortized planning with large-scale transformers](https://arxiv.org/abs/2402.04494) ·
[Pawn](https://huggingface.co/d3xvn/pawn), whose recipe candidate B borrows from
