# Train it yourself

You need Linux, an Nvidia card with about 4 GB of free memory, about 20 GB of free disk and one night. All commands are run in this folder.

## 1. Set up

```bash
git clone https://github.com/StealthTensor/jev-vs-slm ../jev-vs-slm   # part 1: the test positions, which must stay out of the training data
uv sync --extra cuda
```

[Stockfish](https://stockfishchess.org/download/) does the teaching. This project used version 19. Tell it where yours is: `export STOCKFISH=/path/to/stockfish`.

## 2. Get the training data

Two of the 20 files of the [Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations), 2.2 GB each, become 32 million positions:

```bash
mkdir -p data/raw
for n in 0000 0001; do
  curl -L -o data/raw/data_$n.parquet https://huggingface.co/datasets/Lichess/chess-position-evaluations/resolve/main/data/data_$n.parquet
  nice .venv/bin/python -m scripts.get_lichess --file data/raw/data_$n.parquet
done
```

Then let Stockfish play and judge sloppy games, for as long as you like. One night, mostly with two workers, gave 1.2 million positions:

```bash
nice .venv/bin/python -m scripts.make_games --workers 2 --until 05:00
```

It stops when less than 7.3 GB of disk is left. Both scripts leave out every test position, every validation position, and every earlier position of the games they come from, also when the colours are swapped. Check the finished files with `.venv/bin/python -m pytest tests/test_overlap.py` (about 6 minutes).

`results/validation.json` is already there. It was made by `scripts/make_validation.py`, which won't replace it.

## 3. Train

These are the settings of `night1`:

```bash
scripts/overnight.sh night1 --minutes 330 --until 05:15 --batch 512 --patterns 16
```

It waits while the laptop is on battery or something else needs the graphics card, and picks up where it stopped. Progress is in `runs/night1/log.jsonl`, with a validation score every 10 minutes. Stop it with `kill $(cat runs/night1/pid)`; the same command continues it. A second training will not give exactly the same model.

## 4. Use it

```bash
.venv/bin/python -m scripts.export_weights night1     # models/night1.safetensors, 30 MB
.venv/bin/python -m scripts.play                      # play against it
```

## 5. Score it, once

```bash
.venv/bin/python -m scripts.final_score NAME          # the 200 test positions; refuses to run twice
.venv/bin/python -m match.play NAME careful           # or greedy, random, jev-described, jev-facts
.venv/bin/python -m match.seen                        # which match positions were in the training data
```

Make all choices on the validation positions. A test set that is used to choose is no longer a test. `match.play` runs on the processor; the two Jev opponents use Jev's free service, or your own key ([settings](https://github.com/StealthTensor/jev-vs-slm#run-it)).
