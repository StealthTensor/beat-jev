# beat-jev

**I trained a small chess model from zero, overnight, on my laptop. Then it played Jev 12 times and won all 12 games.**

[![tests](https://github.com/StealthTensor/beat-jev/actions/workflows/tests.yml/badge.svg)](https://github.com/StealthTensor/beat-jev/actions/workflows/tests.yml)

<p align="center"><img src="docs/img/demo.gif" alt="My model plays White against Jev, takes its queen on move 6 and checkmates it on move 10" width="420"></p>
<p align="center"><sub>One of the 12 games. The bars are my model's scores for its best moves, the win chance is Stockfish's.<br>The heckler is Qwen, a small chatbot that lost to Jev in part 1. The words are its own.</sub></p>

Jev is a hosted AI by TypeSafe AI. It doesn't write, it only picks from a list. [Part 1](https://github.com/StealthTensor/jev-vs-slm) tested how well it picks chess moves. This is part 2: can a model trained on one laptop pick better ones? You can [play against it yourself](#run-it).

## The short version

- **At chess, yes.** The model, called `night1`, won 12 of 12 games against Jev, all by checkmate.
- **It makes far fewer big mistakes.** On the 200 positions from part 1 it blunders on 3 to 5 in 100 moves. Jev blunders on 53 in 100, or 23 with a script that warns it about danger. `night1` gets no warnings.
- **Chess is all it can do.** It has 7.4 million weights and learned for 5.5 hours from Stockfish, a very strong chess program. Jev can choose between options on all kinds of topics. For one narrow task with good examples, a small model of your own can be the better choice.

## Results

### Matches

| Opponent | Games | Won | Drawn | Lost | `night1` blunders | Opponent's blunders |
|---|---:|---:|---:|---:|---:|---:|
| **Jev**, plain question | 6 | 6 | 0 | 0 | 0.0% | 12.5% |
| **Jev**, with part 1's extra line about danger | 6 | 6 | 0 | 0 | 0.8% | 3.4% |
| *Script "careful": follows the extra line, no AI* | 16 | 15 | 1 | 0 | 1.1% | 7.0% |
| *Script "greedy": takes the biggest piece* | 8 | 8 | 0 | 0 | 0.0% | 7.5% |

Played on 29 December 2026 with part 1's rules and openings. The games against Jev (`jev-latest:free`) use three openings, each with both colours. Every win is a checkmate. In the games against Jev, `night1` took about 11 ms per move on the laptop's processor.

Blunders here are counted on the moves of these games, by Stockfish at depth 10. They can't be compared with the table below.

### 200 positions, one move each

Stockfish says how much winning chance each move throws away compared with the best one, from 0 to 100. A **blunder** throws away 15 points or more. The ranges are 95% intervals. All rows except the first are from part 1.

| Player | Blunders | Winning chance lost per move |
|---|---:|---:|
| **`night1`** | **3 to 5 in 100** | 2.3 (1.6 to 3.1) |
| Jev, with the extra line | 23% | 9.0 (7.4 to 10.5) |
| Jev, plain question | 53% | 23.1 (20.1 to 26.1) |
| *Script "careful"* | 22% | 10.1 (8.6 to 11.6) |
| *Random moves* | 59% | 24.1 (22.3 to 25.9) |

**Why 3 to 5?** The table uses part 1's quick judge, Stockfish at depth 9. It finds 3.0% blunders for `night1` (95% interval 1.0% to 5.5%). The slower judge, depth 16, is stricter with the same moves:

| Player | Blunders, depth 16 | Lost per move, depth 16 |
|---|---:|---:|
| **`night1`** | 4.5% | 2.5 |
| Jev, plain question | 53.5% | 23.7 |
| Jev, with the extra line | 24.0% | 9.9 |

An earlier run of the slower judge found 10 blunders for `night1` instead of 9, because Stockfish's answer depends a little on what it looked at before. The saved run ([`results/deep-check.json`](results/deep-check.json)) clears its memory before every question, so it can be repeated.

The model was scored on these positions once, after training. The script that does it refuses to run twice for the same model.

## How it works

```mermaid
flowchart LR
  subgraph night [One night of training]
    L["Lichess: 32 million positions<br>judged by Stockfish"] --> T[Training]
    G["Own sloppy games: 1.2 million<br>positions judged by Stockfish"] --> T
  end
  T --> M["night1<br>7.4 million weights"]
  P[Position] --> M
  M -- "a score for every move" --> B["The best legal move<br>is played"]
```

- **One look, one move.** The model gets the 64 squares and gives every move a score. The legal move with the best score is played. It doesn't try out moves ahead and doesn't remember the game. A pawn that gets to the other side always becomes a queen.
- **It always sees the board from its own side.** With Black to move, the board is turned and the colours are swapped, so there is only one kind of position to learn.
- **It is a small transformer** with 8 layers. Which squares look at which depends on the position, for example along an open diagonal. That idea is from [Chessformer](https://arxiv.org/abs/2605.19091) ([`beat/board_model.py`](beat/board_model.py)).

## How it was trained

- **The lesson:** for every position, raise the scores of the good moves, in proportion to how good Stockfish says they are ([`beat/learning.py`](beat/learning.py)). It also learns to guess the chance of winning.
- **The examples:** real positions from Lichess, with up to five judged moves each, and positions from sloppy games made for this project, with every legal move judged. The sloppy ones are shown about five times as often as their number alone would give.
- **The night:** 57 million positions drawn in 5.5 hours, on an RTX 4050 laptop card with 6 GB.
- **The checks on the way:** 999 validation positions from 363 other games, made like the test set. At the end it lost 1.89 points per move there, with 2.5% blunders by the quick judge.

<p align="center"><img src="docs/img/learning.png" alt="Line chart: blunders per 100 moves fall from 7.0 after 16 minutes to 2.5 at the end of the night, with bumps on the way" width="640"></p>
<p align="center"><sub>Every check of that night, from <a href="results/pilots.json"><code>results/pilots.json</code></a>. Random moves blunder on 53 in 100 of these positions.</sub></p>

A short pilot chose this design over a fine-tuned language model, LFM3 1.7B: [`docs/pilot.md`](docs/pilot.md).

Three rules, checked by tests:

1. **Only Stockfish teaches.** Jev's answers are never used to train, to choose a model or to decide when to stop ([`tests/test_rules.py`](tests/test_rules.py)).
2. **No test position is in the training data,** nor any earlier position of the same games, nor a copy with the colours swapped. The same goes for the validation positions ([`tests/test_overlap.py`](tests/test_overlap.py)).
3. **Choices are made on the validation positions,** never on the test positions.

## What this does not show

- **By how much it is stronger.** 12 games are enough to show who is stronger here, not by how much.
- **Anything besides chess.** This says nothing about Jev on other tasks.
- **An independent judge.** Stockfish taught the model and Stockfish judges it. The games it won by checkmate don't depend on that.
- **A fresh kind of test.** Part of the training data is made the same way as the test set, from sloppy games. Other positions could go worse.
- **That every position was new to it.** Of the 188 positions it faced against Jev, 43 (23%) were in its training data. The other 145 were not.
- **A chess rating.** It has only played the opponents above.

## Run it

You need Linux, [uv](https://docs.astral.sh/uv/) and about 1.2 GB of disk, nearly all of it for PyTorch. Playing works without a graphics card.

```bash
git clone https://github.com/StealthTensor/beat-jev && cd beat-jev
uv sync --extra cpu                        # or --extra cuda, to train on an Nvidia card
.venv/bin/python -m pytest                 # tests that need the training data, Stockfish or part 1 skip themselves
```

Download the trained model (30 MB) and play:

```bash
curl -L --create-dirs -o models/night1.safetensors https://github.com/StealthTensor/beat-jev/releases/download/v1.0/night1.safetensors
.venv/bin/python -m scripts.play                        # play against it in the terminal
.venv/bin/python -m scripts.play --color black
.venv/bin/python -m scripts.play --fen "r1bk2nr/pppp1Qpp/8/8/2B1P2N/3p4/PP1P1KPP/RNB4R w - - 1 10"
```

The last one asks for its three best moves in one position, here just before the end of the game above:

```
Qf8#     96.0%
Qxg7      1.3%
Nf5       0.7%
```

To train your own model in one night, follow [`docs/training.md`](docs/training.md).

## What is where

| Folder | |
|---|---|
| [`beat/`](beat) | The model, the training data and the scoring |
| [`scripts/`](scripts) | Making the data, training, exporting and playing in the terminal |
| [`match/`](match) | The games against Jev and the scripts. Needs [part 1](https://github.com/StealthTensor/jev-vs-slm) in the folder next to this one. |
| [`results/`](results) | The validation positions, the scores and every game. It holds answers from Jev: don't train models on them, [TypeSafe's terms](https://typesafe.ai/legal/mca) forbid it. |
| [`docs/`](docs) | The pilot, and how to train it yourself |
| [`tests/`](tests) | Also check the numbers in this file against `results/` |

In the code, part 1 is called "post 1".

## Data, licences and credits

- **Training data:** [Lichess evaluations](https://database.lichess.org/#evals) (CC0). The verdicts, there and in the project's own games, are by [Stockfish](https://stockfishchess.org).
- **Design:** the attention patterns follow [Chessformer](https://arxiv.org/abs/2605.19091). The rest of the model and the training settings follow [Pawn](https://huggingface.co/d3xvn/pawn) by Deven Joshi (MIT, notice in [`licenses/`](licenses)), a chess model of under a million weights that is worth a look. Learning from Stockfish's scores without any search goes back to [Amortized Planning with Large-Scale Transformers](https://arxiv.org/abs/2402.04494).
- **Tools:** chess rules by [python-chess](https://github.com/niklasf/python-chess), training with [PyTorch](https://pytorch.org).
- **Pilot:** [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) by Liquid AI (LFM Open License v1.0).

Jev is by TypeSafe AI. This project is not connected to TypeSafe AI or to any of the others.

The code and the model file are under the [GPL, version 3 or later](LICENSE), like python-chess.
