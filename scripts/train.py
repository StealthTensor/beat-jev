"""Trains one candidate for a fixed number of minutes. Can be killed and started again.

Usage: .venv/bin/python -m scripts.train board --name NAME --minutes 300 --until 05:15
The learning rate follows the training time used so far, not a step count, so a slower
computer still ends with a finished model. Exit code 75 means "not now": another job needs
the graphics card or the laptop is on battery. Progress is saved and the same command
continues later; scripts/overnight.sh does that by itself.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

from beat import learning
from beat.batches import stream
from beat.board_model import BoardModel, Shape
from beat.clock import next_time
from beat.gpu import others_busy
from beat.power import plugged_in
from beat.scoring import losses, prepare, summary
from beat.validation import load_validation

ROOT = Path(__file__).parent.parent
SAVE_EVERY, LOOK_EVERY = 300, 20  # seconds
SMOOTHING = 0.999  # we score a running average of the weights, which plays steadier
NOT_NOW = 75


def build(options: argparse.Namespace) -> torch.nn.Module:
    if options.kind == "board":
        return BoardModel(Shape(options.width, options.layers, options.heads, options.patterns))
    from beat.language_model import LanguageModel
    return LanguageModel(ROOT / options.weights)


def trained_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach() for name, p in model.named_parameters() if p.requires_grad}


def fill(model: torch.nn.Module, weights: dict[str, torch.Tensor]) -> None:
    """Load every trained weight. Only weights that never train may be missing from `weights`."""
    wrong = trained_weights(model).keys() ^ weights.keys()
    if wrong:
        raise ValueError(f"the saved weights do not fit this model: {', '.join(sorted(wrong)[:5])}")
    model.load_state_dict(weights, strict=False)


def load_finished(name: str, device: str = "cuda") -> tuple[torch.nn.Module, float]:
    """The averaged model of a run, ready to choose moves, and how many minutes it trained."""
    saved = torch.load(ROOT / "runs" / name / "checkpoint.pt", map_location="cpu", weights_only=True)
    model = build(argparse.Namespace(**saved["options"]))
    fill(model, saved["average"])
    return model.to(device).eval(), saved["seconds"] / 60


class Run:
    def __init__(self, options: argparse.Namespace) -> None:
        torch.manual_seed(0)
        torch.set_float32_matmul_precision("high")
        self.options, self.folder = options, ROOT / "runs" / options.name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model = build(options).cuda()
        self.average = {name: p.clone() for name, p in trained_weights(self.model).items()}
        self.optimisers = learning.optimisers(self.model, options.kind)
        self.base_rates = [[group["lr"] for group in opt.param_groups] for opt in self.optimisers]
        self.step, self.seconds, self.samples = 0, 0.0, 0
        self.exam = prepare(load_validation(), "cuda")
        self._resume()
        self.fast = torch.compile(self.model) if options.kind == "board" else self.model

    def _resume(self) -> None:
        path = self.folder / "checkpoint.pt"
        if not path.exists():
            return
        saved = torch.load(path, map_location="cuda", weights_only=True)
        fill(self.model, saved["model"])
        self.average = saved["average"]
        for opt, state in zip(self.optimisers, saved["optimisers"]):
            opt.load_state_dict(state)
        self.step, self.seconds, self.samples = saved["step"], saved["seconds"], saved["samples"]
        print(f"continuing at step {self.step}, {self.seconds / 60:.0f} minutes in", flush=True)

    def save(self) -> None:
        draft = self.folder / "checkpoint.tmp"
        torch.save({"model": trained_weights(self.model), "average": self.average, "step": self.step,
                    "optimisers": [opt.state_dict() for opt in self.optimisers], "seconds": self.seconds,
                    "samples": self.samples, "options": vars(self.options)}, draft)
        os.replace(draft, self.folder / "checkpoint.pt")

    def validate(self) -> dict[str, float]:
        """Score the averaged weights on the validation set, never on the test set."""
        now = {name: p.clone() for name, p in trained_weights(self.model).items()}
        self.model.load_state_dict(self.average, strict=False)
        with torch.autocast("cuda", torch.bfloat16):
            result = summary(losses(self.model, self.exam, 250 if self.options.kind == "board" else 50))
        self.model.load_state_dict(now, strict=False)
        return result

    def learn(self, batch) -> torch.Tensor:
        share = learning.rate(self.seconds / (self.options.minutes * 60))
        for opt, rates in zip(self.optimisers, self.base_rates):
            for group, full in zip(opt.param_groups, rates):
                group["lr"] = full * share
        with torch.autocast("cuda", torch.bfloat16):
            scores, value = self.fast(batch.squares, batch.state)
        loss = learning.loss(scores, value, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        for opt in self.optimisers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        smoothing = min(SMOOTHING, (1 + self.step) / (10 + self.step))
        torch._foreach_lerp_(list(self.average.values()), list(trained_weights(self.model).values()), 1 - smoothing)
        return loss.detach()

    def report(self, loss: float, speed: float) -> None:
        line = {"time": time.strftime("%T"), "step": self.step, "minutes": round(self.seconds / 60, 1),
                "samples": self.samples, "per_second": round(speed), "train_loss": round(loss, 4),
                "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20,
                **{f"val_{name}": round(value, 2) for name, value in self.validate().items()}}
        with (self.folder / "log.jsonl").open("a") as log:
            log.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)


def deadline(options: argparse.Namespace) -> float:
    """When to stop whatever happens. Counted from the start of the job, so a restart keeps the same day."""
    if not options.until:
        return float("inf")
    return next_time(options.until, datetime.fromtimestamp(options.started or time.time()))


def train(run: Run) -> int:
    options = run.options
    stop_at = deadline(options)
    if run.seconds >= options.minutes * 60 or time.time() >= stop_at:
        print("this run has had its time, nothing left to do", flush=True)
        return 0
    stopping = []
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: stopping.append(True))
    sources = {ROOT / "data/lichess": 1.0, ROOT / "data/games": options.own_weight}
    clock = looked = saved = reported = time.monotonic()
    recent, samples_before = [], run.samples
    code = 0
    for batch in stream(sources, options.batch, "cuda", seed=run.step + 1):
        recent.append(run.learn(batch))
        run.step, run.samples = run.step + 1, run.samples + len(batch)
        if run.step % 10 == 0:
            recent[-1].item()  # wait for the card, so the clock is honest
        now = time.monotonic()
        run.seconds, clock = run.seconds + now - clock, now
        finished = run.seconds >= options.minutes * 60 or time.time() >= stop_at
        side_work = now - reported > options.report * 60 or finished
        if side_work:
            speed = (run.samples - samples_before) / (now - reported)
            run.report(torch.stack(recent).mean().item(), speed)
            recent, samples_before, reported = [], run.samples, time.monotonic()
        if now - looked > LOOK_EVERY:
            looked = now
            if others_busy() or not plugged_in():
                code = NOT_NOW
        if now - saved > SAVE_EVERY or finished or stopping or code:
            run.save()
            saved, side_work = now, True
        if finished or stopping or code:
            break
        clock = time.monotonic() if side_work else clock  # scoring and saving are not training
    print("finished" if not (stopping or code) else "stopped early, progress saved", flush=True)
    return 143 if stopping else code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("board", "language"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--until", help="stop at this time of day, whatever happens")
    parser.add_argument("--started", type=float, help="when the job first started, as a timestamp; overnight.sh fills this in")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--patterns", type=int, default=0, help="attention maps that change with the position")
    parser.add_argument("--own-weight", type=float, default=5, help="how much more often to show a position from our own sloppy games")
    parser.add_argument("--report", type=float, default=10, help="minutes between validation scores")
    parser.add_argument("--weights", default="data/lfm3")
    sys.exit(train(Run(parser.parse_args())))


if __name__ == "__main__":
    main()
