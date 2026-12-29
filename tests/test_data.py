import random

import chess
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest
import torch

from beat import batches, shards
from beat.batches import Batch, OnDevice, load_chunk, mirror, stream
from beat.encode import encode_board, legal_numbers, move_number
from beat.lichess import best_analysis, fix_castling, judged, positions
from scripts import get_lichess


def small_shard() -> shards.Shard:
    first, second = chess.Board(), chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    return shards.build([(*encode_board(first), {796: 55.2, 1: 10.0}), (*encode_board(second), {5: 100.0})])


def test_a_shard_survives_saving(tmp_path):
    shard = small_shard()
    shards.save(tmp_path / "x.npz", shard)
    again = shards.load(tmp_path / "x.npz")
    assert list(again.count) == [2, 1] and list(again.starts) == [0, 2]
    assert shards.unpack(again.squares)[0].tobytes() == encode_board(chess.Board())[0]
    assert not list(tmp_path.glob("*.tmp"))


def test_keep_drops_the_moves_too():
    kept = shards.keep(small_shard(), np.array([False, True]))
    assert len(kept) == 1 and list(kept.moves) == [5] and list(kept.worth) == [250]


def test_batches_line_up_moves_and_worth():
    batch = OnDevice(shards.join([small_shard()]), "cpu").take(torch.tensor([1, 0]))
    assert batch.real.tolist() == [[True, False], [True, True]]
    assert batch.moves.tolist() == [[5, 0], [796, 1]]
    assert batch.worth[1].tolist() == pytest.approx([55.2, 10.0], abs=0.2)
    assert bytes(batch.squares[1].tolist()) == encode_board(chess.Board())[0]


def test_mirrored_positions_keep_their_legal_moves():
    board = chess.Board("4k3/2p5/8/3pP3/8/5N2/PP6/4K3 w - d6 0 1")
    flipped = board.transform(chess.flip_horizontal)
    squares, state = (torch.tensor([list(x)]) for x in encode_board(board))
    moves = torch.tensor([sorted(legal_numbers(board))])
    full = torch.ones_like(moves, dtype=torch.bool)
    out = mirror(Batch(squares, state, moves, moves.float(), full), torch.tensor([True]))
    assert bytes(out.squares[0].tolist()) == encode_board(flipped)[0]
    assert sorted(out.moves[0].tolist()) == sorted(legal_numbers(flipped))
    assert out.state[0, 4] == 4


def test_positions_with_castling_rights_are_never_mirrored():
    squares, state = (torch.tensor([list(x)]) for x in encode_board(chess.Board()))
    batch = Batch(squares, state, torch.tensor([[796]]), torch.tensor([[50.0]]), torch.tensor([[True]]))
    assert mirror(batch, torch.tensor([True])).moves.tolist() == [[796]]


def test_missing_data_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunk({tmp_path: 1.0}, random.Random(0))


ROWS = pl.DataFrame(
    [("a w - -", "e2e4 e7e5", 20, 5, 1, None), ("p b - -", "e7e5 e2e4", 40, 9, 70, None),
     ("p b - -", "e7e5 e2e4", 30, 7, 60, None), ("p b - -", "c7c5 g1f3", 30, 7, 90, None), ("z w - -", "e2e4", 9, 1, 0, None)],
    schema=["fen", "line", "depth", "knodes", "cp", "mate"], orient="row")


def test_prefers_the_analysis_with_more_moves():
    row = best_analysis(ROWS).filter(pl.col("fen") == "p b - -").to_dicts()[0]
    assert row["moves"] == ["e7e5", "c7c5"] and row["cp"] == [60, 90]


def test_lichess_scores_are_turned_to_the_side_to_move():
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"
    _, _, worth = judged(fen, ["e7e5", "g7g5", "a7a6"], [30, 200, None], [None, None, 3])
    assert worth[move_number("e7e5", False)] == pytest.approx(47.2, abs=0.1)
    assert worth[move_number("g7g5", False)] < 35 and worth[move_number("a7a6", False)] < 0.01


def test_castling_is_written_the_usual_way():
    board = chess.Board("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    squares = encode_board(board)[0]
    assert fix_castling(move_number("e1h1", True), squares) == move_number("e1g1", True)
    assert fix_castling(move_number("e1a1", True), squares) == move_number("e1c1", True)
    assert fix_castling(move_number("h1g1", True), squares) == move_number("h1g1", True)


def test_cut_off_positions_at_block_edges_are_dropped():
    rows = ROWS.with_columns(pl.col("fen").replace({"p b - -": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"}))
    assert len(list(positions(rows))) == 1


def test_a_heavier_folder_is_seen_more_often(tmp_path):
    board = encode_board(chess.Board())
    for name, move, count in (("plain", 1, 300), ("own", 2, 100)):
        shards.save(tmp_path / name / "a.npz", shards.build([(*board, {move: 50.0})] * count))
    chunk = load_chunk({tmp_path / "plain": 1.0, tmp_path / "own": 3.0}, random.Random(0))
    assert (chunk.moves == 1).sum() == 300 and (chunk.moves == 2).sum() == 100  # both used up, asked for equal parts


def test_too_few_positions_for_one_batch_is_an_error_not_an_endless_wait(tmp_path):
    shards.save(tmp_path / "a.npz", small_shard())
    with pytest.raises(ValueError, match="2 positions"):
        next(stream({tmp_path: 1.0}, batch_size=3, device="cpu", seed=0))


def test_batches_keep_coming_after_the_first_chunk(tmp_path):
    shards.save(tmp_path / "a.npz", small_shard())
    source = stream({tmp_path: 1.0}, batch_size=2, device="cpu", seed=0)
    assert [len(next(source)) for _ in range(3)] == [2, 2, 2]


def test_a_folder_too_small_to_get_a_share_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(batches, "CHUNK", 2)
    for name in ("big", "tiny"):
        shards.save(tmp_path / name / "a.npz", small_shard())
    assert len(load_chunk({tmp_path / "big": 1.0, tmp_path / "tiny": 0.001}, random.Random(0))) == 2


def test_a_whole_download_needs_no_separate_tail(tmp_path):
    ROWS.write_parquet(tmp_path / "data_0009.parquet")
    file = get_lichess.open_file(tmp_path / "data_0009.parquet")
    assert file.metadata.num_rows == len(ROWS)
    assert get_lichess.end_of_block(file.metadata.row_group(0)) <= (tmp_path / "data_0009.parquet").stat().st_size


def test_the_finished_part_of_a_download_can_be_read(tmp_path, monkeypatch):
    whole, size = tmp_path / "whole.parquet", 20_000
    rng = random.Random(0)
    pl.DataFrame({"fen": [rng.randbytes(16).hex() for _ in range(3 * size)]}).write_parquet(whole, row_group_size=size)
    data, blocks = whole.read_bytes(), pq.ParquetFile(whole).metadata
    (tmp_path / "part.parquet").write_bytes(data[: get_lichess.end_of_block(blocks.row_group(1))])
    (tmp_path / "part.tail").write_bytes(data[-100_000:])
    monkeypatch.setattr(get_lichess, "FULL_SIZE", {"part": len(data)})
    file = get_lichess.open_file(tmp_path / "part.parquet")
    assert file.read_row_group(1).equals(pq.ParquetFile(whole).read_row_group(1))
    with pytest.raises(EOFError):
        file.read_row_group(2)


def test_a_lichess_block_becomes_a_shard_without_banned_positions(tmp_path, monkeypatch):
    start, after_e4 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"
    fens = ["cut off", start, after_e4, "cut off too"]
    rows = pl.DataFrame({"fen": fens, "line": ["e2e4", "e2e4 e7e5", "e7e5", "e2e4"], "depth": 20, "knodes": 5, "cp": 30, "mate": None},
                        schema=ROWS.schema)
    rows.write_parquet(tmp_path / "block.parquet")
    monkeypatch.setattr(get_lichess, "OUT", tmp_path / "out")
    monkeypatch.setattr(get_lichess.overlap, "test_boards", lambda: [chess.Board(after_e4 + " 0 1")])
    monkeypatch.setattr(get_lichess, "validation_boards", lambda: [])
    assert get_lichess.convert((tmp_path / "block.parquet", 0)) == 1
    shard = shards.load(tmp_path / "out/block-0000.npz")
    assert list(shard.moves) == [move_number("e2e4", True)]
    assert shards.unpack(shard.squares)[0].tobytes() == encode_board(chess.Board())[0]
