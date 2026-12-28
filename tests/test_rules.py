"""Jev's terms forbid training on its answers, so nothing here may even open them."""
from pathlib import Path

ROOT = Path(__file__).parent.parent
FORBIDDEN = ("results/answers", "jev_client", "jev_cache", "JEV_API", "keys.env")


def test_no_code_touches_jevs_answers_or_keys():
    files = [*ROOT.glob("beat/*.py"), *ROOT.glob("scripts/*")]
    assert files
    for file in files:
        if file.is_file():
            text = file.read_text()
            assert not [word for word in FORBIDDEN if word in text], file


def test_only_the_final_score_and_the_overlap_check_open_the_test_set():
    users = {f.name for f in [*ROOT.glob("beat/*.py"), *ROOT.glob("scripts/*.py")] if "TEST_SET" in f.read_text()}
    assert users == {"overlap.py", "final_score.py"}


def test_training_code_never_imports_the_match_against_jev():
    for file in [*ROOT.glob("beat/*.py"), *ROOT.glob("scripts/*.py")]:
        text = file.read_text()
        assert "from match" not in text and "import match" not in text and "jev_match" not in text, file
