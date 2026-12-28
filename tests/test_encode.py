import chess
import pytest

from beat.encode import encode_board, encode_fen, legal_numbers, move_number


def test_a_colour_flipped_position_looks_the_same():
    board = chess.Board("r3k2r/pp3ppp/2n5/3pP3/8/2N5/PPP2PPP/R3K2R w Kq d6 0 1")
    assert encode_board(board) == encode_board(board.mirror())


def test_my_back_rank_comes_first():
    squares, state = encode_board(chess.Board())
    assert list(squares[:8]) == [4, 2, 3, 5, 6, 3, 2, 4]
    assert list(squares[-8:]) == [10, 8, 9, 11, 12, 9, 8, 10]
    assert list(state) == [1, 1, 1, 1, 8]


def test_rights_are_mine_then_theirs():
    assert list(encode_fen("4k2r/8/8/8/8/8/8/4K3 b k -")[1]) == [1, 0, 0, 0, 8]
    assert list(encode_fen("4k2r/8/8/8/8/8/8/4K3 w k -")[1]) == [0, 0, 1, 0, 8]


def test_moves_flip_with_the_board():
    assert move_number("e2e4", white=True) == move_number("e7e5", white=False) == 12 * 64 + 28


def test_only_queen_promotions_count():
    board = chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    assert move_number("a7a8n", True) is None
    assert {m.uci() for m in legal_numbers(board).values() if m.promotion} == {"a7a8q"}


def test_every_legal_move_has_its_own_number():
    board = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    assert len(legal_numbers(board)) == board.legal_moves.count() == 48


def test_rejects_a_broken_position():
    with pytest.raises(ValueError):
        encode_fen("8/8/8 w - -")
