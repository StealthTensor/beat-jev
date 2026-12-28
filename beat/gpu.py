"""Is somebody else using the graphics card?"""
from __future__ import annotations

import os
import subprocess

SMALL_MB = 500  # an Android emulator or a desktop uses a little and does not mind sharing


def parse(listing: str, me: int) -> list[tuple[int, int]]:
    """Other processes as (process id, megabytes), without the small ones."""
    rows = [line.split(",") for line in listing.splitlines() if line.strip()]
    apps = [(int(pid), int(used)) for pid, used in rows if used.strip().isdigit()]
    return [(pid, used) for pid, used in apps if pid != me and used > SMALL_MB]


def others_busy() -> bool:
    listing = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30, check=True,
    ).stdout
    return bool(parse(listing, os.getpid()))
