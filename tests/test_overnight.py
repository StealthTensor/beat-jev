"""The overnight script, run for real with a stand-in for Python that only writes down how it was called."""
import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts/overnight.sh"
PRETEND_PYTHON = """#!/usr/bin/env bash
echo "$@" >> calls
[ "$2" = scripts.train ] || exit 0
sleep 1.1
[ "$(grep -c scripts.train calls)" -ge 2 ] || exit 75
"""


def test_a_paused_run_is_continued_with_the_same_start_time(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts")
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(PRETEND_PYTHON)
    python.chmod(0o755)
    done = subprocess.run([tmp_path / "scripts/overnight.sh", "m", "--minutes", "5"], capture_output=True, text=True, timeout=30)
    calls = [line for line in (tmp_path / "calls").read_text().splitlines() if "scripts.train" in line]
    assert done.returncode == 0 and "paused" in done.stdout
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "board --name m --started " in calls[0] and calls[0].endswith("--minutes 5")
