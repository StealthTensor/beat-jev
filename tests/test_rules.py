"""Jev's terms forbid training on its answers, so nothing that trains, scores or chooses a model may even open them."""
from pathlib import Path

ROOT = Path(__file__).parent.parent
# where Jev's answers are, here and in post 1's folder, and what it takes to ask for more
FORBIDDEN = ("jev_match", "jev_answers", "results/answers", "results/games", "results/lessons", "quality.json", "standings.json",
             "jev_client", "jev_cache", "JEV_API", "keys.env", "from match", "import match", "match/")


def training_code() -> dict[str, str]:
    """Every file in beat/ and scripts/, folders inside them included."""
    files = [file for folder in ("beat", "scripts") for file in (ROOT / folder).rglob("*") if file.is_file() and file.suffix != ".pyc"]
    assert files
    return {file.relative_to(ROOT).as_posix(): file.read_text() for file in files}


def test_no_code_touches_jevs_answers_or_keys():
    found = {(name, word) for name, text in training_code().items() for word in FORBIDDEN if word in text}
    assert not found


def test_only_the_final_score_and_the_overlap_check_open_the_test_set():
    users = {name for name, text in training_code().items() if "TEST_SET" in text or "positions.json" in text}
    assert users == {"beat/overlap.py", "scripts/final_score.py"}


def test_only_the_overlap_check_looks_into_post_1s_folder():
    assert {name for name, text in training_code().items() if "POST1" in text or "JEV_VS_SLM" in text} == {"beat/overlap.py"}
