"""Candidate B: a small transformer that looks at the 64 squares and scores every move at once.

The layers and the move head follow Pawn by Deven Joshi (https://huggingface.co/d3xvn/pawn, MIT licence).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SQUARES, PIECES, FILES = 64, 13, 9


@dataclass(frozen=True)
class Shape:
    width: int = 256
    layers: int = 8
    heads: int = 8
    patterns: int = 0  # 0: fixed attention geometry; more: geometry that changes with the position


class Patterns(nn.Module):
    """Lets the position decide which squares look at which, for example along an open diagonal.

    A short summary of the board mixes a few learned 64 x 64 maps. The idea is the
    "geometric attention bias" of Chessformer (arXiv 2605.19091).
    """

    def __init__(self, shape: Shape, squeezed: int = 4) -> None:
        super().__init__()
        self.heads = shape.heads
        self.squeeze = nn.Linear(shape.width, squeezed, bias=False)
        self.mix = nn.Linear(squeezed * SQUARES, shape.heads * shape.patterns)
        self.maps = nn.Parameter(torch.randn(shape.patterns, SQUARES, SQUARES) * 0.1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, x: Tensor) -> Tensor:
        mix = self.mix(F.silu(self.squeeze(x)).flatten(1)).unflatten(1, (self.heads, -1))
        return (mix @ self.maps.flatten(1).to(mix.dtype)).unflatten(2, (SQUARES, SQUARES))


class MoveHead(nn.Module):
    """Scores all 64 x 64 from-to pairs, plus the side to move's winning chance.

    Runs in full precision: move scores get large and half precision would round them.
    """

    def __init__(self, width: int, inner: int = 128) -> None:
        super().__init__()
        self.start, self.end = nn.Linear(width, inner), nn.Linear(width, inner)
        self.scale = inner**-0.5
        self.value = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, 1))

    def forward(self, squares: Tensor) -> tuple[Tensor, Tensor]:
        with torch.autocast(squares.device.type, enabled=False):
            squares = squares.float()
            scores = self.start(squares) @ self.end(squares).transpose(1, 2) * self.scale
            return scores.flatten(1), self.value(squares.mean(1)).squeeze(1)


class Block(nn.Module):
    def __init__(self, shape: Shape) -> None:
        super().__init__()
        width, self.heads = shape.width, shape.heads
        hidden = int(width * 8 / 3) // 32 * 32
        self.norm1, self.norm2 = nn.RMSNorm(width), nn.RMSNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(width // self.heads), nn.RMSNorm(width // self.heads)
        # how much each head cares about each pair of squares, whatever stands on them
        self.geometry = nn.Parameter(torch.zeros(1, self.heads, SQUARES, SQUARES))
        self.patterns = Patterns(shape) if shape.patterns else None
        self.up, self.down = nn.Linear(width, 2 * hidden, bias=False), nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, squares, width = x.shape
        looked = self.norm1(x)
        q, k, v = self.qkv(looked).view(batch, squares, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        geometry = self.geometry.to(v.dtype)
        if self.patterns is not None:
            geometry = geometry + self.patterns(looked).to(v.dtype)
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=geometry)
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, squares, width))
        gate, value = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class BoardModel(nn.Module):
    def __init__(self, shape: Shape = Shape()) -> None:
        super().__init__()
        self.shape = shape
        self.piece = nn.Embedding(PIECES, shape.width)
        self.square = nn.Parameter(torch.randn(SQUARES, shape.width) * 0.02)
        self.castling = nn.Parameter(torch.zeros(4, shape.width))
        self.en_passant = nn.Embedding(FILES, shape.width)
        self.blocks = nn.ModuleList(Block(shape) for _ in range(shape.layers))
        self.norm = nn.RMSNorm(shape.width)
        self.head = MoveHead(shape.width)
        for block in self.blocks:  # every block starts out doing nothing, which trains more calmly
            nn.init.zeros_(block.out.weight)
            nn.init.zeros_(block.down.weight)

    def forward(self, squares: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        extra = state[:, :4].to(self.castling.dtype) @ self.castling + self.en_passant(state[:, 4])
        x = self.piece(squares) + self.square + extra[:, None]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))
