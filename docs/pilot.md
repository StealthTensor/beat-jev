# The pilot: which kind of model?

Before the long night, two kinds of model got a short try on 28 December 2026. Same data sources, same loss, same validation positions, same laptop card (RTX 4050, 6 GB).

- **A, a language model:** LFM3 1.7B, one of the small chatbots from part 1. It reads the board as text, and small added weights (LoRA) are trained ([`beat/language_model.py`](../beat/language_model.py)).
- **B, a board model:** a small transformer trained from scratch on the 64 squares ([`beat/board_model.py`](../beat/board_model.py)). It was tried in two versions: with attention patterns that are always the same, and with patterns that change with the position.

Both give every move a score at once. Neither gets warnings about hanging pieces, and neither looks ahead.

"Lost" is the average winning chance thrown away per move, from 0 to 100. A blunder throws away 15 points or more. Scores are on the 999 validation positions.

| | Training | Positions seen | A second | Peak memory | Lost | Blunders |
|---|---|---:|---:|---:|---:|---:|
| Random moves | | | | | 22.7 | 53.4% |
| "Careful" script from part 1 | | | | | 9.4 | 20.1% |
| A: LFM3 1.7B + LoRA | 5 min | 2,048 | 7 | 4.4 GB | 17.8 | 41.2% |
| A: LFM3 1.7B + LoRA | 15 min | 6,096 | 7 | 4.4 GB | 17.0 | 40.8% |
| B: fixed patterns, 6.6 million weights | 5 min | 907,776 | 3,100 | 2.9 GB | 4.5 | 9.4% |
| B: patterns follow the position, 7.4 million weights | 5 min | 624,128 | 2,400 | 3.2 GB | 4.3 | 8.3% |

**B was chosen, with patterns that follow the position.** For each position it has seen, the language model learns far faster. But the small model sees hundreds of times more positions in the same time, and that decides it.

What to keep in mind:

- The two versions of B are too close to call on these numbers. The second got there with fewer positions.
- The mix of data was not the same: A drew 25% of its positions from the project's own sloppy games, B about 5%.
- A had only 15 minutes. This doesn't show what a language model could reach with days of training.
- The validation positions are slightly easier than the test positions: random moves lose 22.7 here and 24.1 there.

The scores over time, of the pilots and of the long run, are in [`results/pilots.json`](../results/pilots.json).

## Train A again

LFM3's weights (3.5 GB, LFM Open License v1.0) are not part of this project:

```bash
uv sync --extra cuda --extra pilot
.venv/bin/python -c "from huggingface_hub import snapshot_download as get; get('LiquidAI/LFM3-1.7B', local_dir='data/lfm3')"
.venv/bin/python -m scripts.train language --name pilot-a --minutes 15 --batch 16 --report 5
```

The mix of data is set differently now than it was for the pilot (`--own-weight`), so the scores will not be exactly the same.
