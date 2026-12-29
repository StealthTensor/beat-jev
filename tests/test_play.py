"""Playing in the terminal, with a model that just plays its first legal move."""
import chess
import pytest
import torch

from beat import weights
from beat.board_model import BoardModel, Shape
from beat.choose import ranked_moves
from scripts import play


@pytest.fixture
def model_file(tmp_path):
    torch.manual_seed(1)
    weights.write(tmp_path / "m.safetensors", BoardModel(Shape(32, 1, 2, 2)), {})
    return tmp_path / "m.safetensors"


@pytest.fixture
def run(model_file, monkeypatch, capsys):
    """Run the script with these arguments, typing these answers, and return what it printed."""
    def start(*words, typed=()):
        answers = iter(typed)

        def answer(_):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError from None
        monkeypatch.setattr("builtins.input", answer)
        monkeypatch.setattr("sys.argv", ["play", "--model", str(model_file), *words])
        play.main()
        return capsys.readouterr().out
    return start


def test_answers_one_position_with_its_best_moves(run, model_file):
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    lines = run("--fen", fen, "--top", "2").splitlines()
    board = chess.Board(fen)
    best = board.san(next(iter(ranked_moves(weights.read(model_file), board))))
    assert len(lines) == 2 and lines[0].split()[0] == best and lines[0].endswith("%")


@pytest.mark.parametrize("fen, why", [
    ("not a position", "not a FEN"),
    ("8/8/8/8/8/8/8/8 w - - 0 1", "not a possible position"),
    ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", "checkmate"),
])
def test_positions_without_an_answer_are_explained(run, fen, why):
    with pytest.raises(SystemExit, match=why):
        run("--fen", fen)


def test_a_game_goes_on_after_a_typing_mistake_and_ends_with_quit(run):
    out = run(typed=["e5", "e4", "quit"])
    assert "e5 is not a legal move" in out
    assert out.count("The model plays") == 1


def test_the_model_opens_when_you_are_black(run):
    out = run("--color", "black")  # the input ends at once, as with Ctrl-D
    assert out.index("The model plays") < out.index("1 R N B K Q B N R")


def test_a_game_ends_with_its_result(monkeypatch, capsys):
    monkeypatch.setattr(play, "ranked_moves", lambda model, board: {chess.Move.from_uci("d8h4"): 1.0})
    monkeypatch.setattr("builtins.input", lambda _: "g4")
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2")
    play.game(None, chess.WHITE, board)
    assert "0-1, checkmate" in capsys.readouterr().out


def test_moves_can_be_typed_both_ways():
    board = chess.Board()
    assert play.parse(board, "Nf3") == play.parse(board, "g1f3") == chess.Move.from_uci("g1f3")
    assert play.parse(board, "g1f4") is None and play.parse(board, "") is None
