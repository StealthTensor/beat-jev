"""Candidate A: a small language model that reads the board as text and learns to score moves.

The board is written twice. A language model reads left to right, so only on the second
pass does it know the whole position while it looks at each square. LoRA adds small
trainable matrices; the original weights stay as they are.
"""
from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from beat.board_model import MoveHead

PIECE_WORDS = (" .", " P", " N", " B", " R", " Q", " K", " p", " n", " b", " r", " q", " k")
FILE_WORDS = (" a", " b", " c", " d", " e", " f", " g", " h", " none")
INTRO = "Chess. My pieces are capitals, my side comes first. Board:"
RIGHTS = "\nCastling, mine then theirs:"
EN_PASSANT = "\nEn passant file:"
AGAIN = "\nBoard again:"
LORA_LAYERS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]


class LanguageModel(nn.Module):
    def __init__(self, folder: Path, rank: int = 16, checkpointing: bool = True) -> None:
        super().__init__()
        words = AutoTokenizer.from_pretrained(folder)
        body = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, attn_implementation="sdpa").model
        if checkpointing:  # less memory, more computing
            body.activation_checkpointing_enable({"use_reentrant": False})
            body.enable_input_require_grads()
        self.body = get_peft_model(body, LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=LORA_LAYERS))
        self.body.train()  # models load in evaluation mode, where the memory saving is switched off
        self.head = MoveHead(body.config.hidden_size)
        self.norm = nn.RMSNorm(body.config.hidden_size)

        def tokens(text: str) -> list[int]:
            return words.encode(text, add_special_tokens=False)

        def single(options: tuple[str, ...]) -> Tensor:
            numbers = [tokens(word) for word in options]
            if any(len(number) != 1 for number in numbers):
                raise ValueError(f"not single tokens: {options}")
            return torch.tensor(numbers).squeeze(1)

        self.register_buffer("pieces", single(PIECE_WORDS), persistent=False)
        self.register_buffer("files", single(FILE_WORDS), persistent=False)
        self.register_buffer("yes_no", single((" no", " yes")), persistent=False)
        start = [words.bos_token_id] if words.bos_token_id is not None else []
        for name, text in (("intro", INTRO), ("rights", RIGHTS), ("passant", EN_PASSANT), ("again", AGAIN)):
            self.register_buffer(name, torch.tensor((start if name == "intro" else []) + tokens(text)), persistent=False)

    def write(self, squares: Tensor, state: Tensor) -> Tensor:
        """The prompt as token numbers, built directly on the graphics card."""
        repeat = lambda text: text.expand(len(squares), -1)
        board = self.pieces[squares]
        return torch.cat([repeat(self.intro), board, repeat(self.rights), self.yes_no[state[:, :4]],
                          repeat(self.passant), self.files[state[:, 4:]], repeat(self.again), board], 1)

    def forward(self, squares: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        read = self.body(input_ids=self.write(squares, state), use_cache=False).last_hidden_state
        return self.head(self.norm(read[:, -64:].float()))
