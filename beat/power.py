"""Heavy work only runs while the laptop is plugged in."""
from __future__ import annotations

from pathlib import Path

SUPPLIES = Path("/sys/class/power_supply")


def plugged_in(supplies: Path = SUPPLIES) -> bool:
    """False only if there is a mains adapter and it is unplugged."""
    adapters = [p.parent for p in supplies.glob("*/type") if p.read_text().strip() == "Mains"]
    return not adapters or any((a / "online").read_text().strip() == "1" for a in adapters)
