"""Returns once the laptop is plugged in and nobody else has used the graphics card for a while.

Usage: .venv/bin/python -m scripts.wait_for_gpu
"""
from __future__ import annotations

import time

from beat.gpu import others_busy
from beat.power import plugged_in

CALM_CHECKS, PAUSE = 3, 5


def main() -> None:
    calm, said = 0, ""
    while calm < CALM_CHECKS:
        reason = "on battery" if not plugged_in() else "graphics card in use" if others_busy() else ""
        calm = 0 if reason else calm + 1
        if reason and reason != said:
            print(f"{time.strftime('%T')} waiting: {reason}", flush=True)
        said = reason
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
