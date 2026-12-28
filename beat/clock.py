"""Time-of-day helpers for jobs that must be finished by a certain hour."""
from __future__ import annotations

from datetime import datetime, timedelta


def next_time(clock: str, now: datetime | None = None) -> float:
    """The next moment the wall clock shows HH:MM, as a timestamp."""
    now = now or datetime.now()
    hour, minute = map(int, clock.split(":"))
    then = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return (then if then > now else then + timedelta(days=1)).timestamp()
