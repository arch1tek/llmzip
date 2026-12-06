"""Deterministic next-token predictor used by both the encoder and the decoder.

Encoder and decoder must see bit-identical logits, otherwise decoding goes off
the rails. We guarantee that (on one machine) by running the exact same code
path on both sides: CPU, float32, a fixed thread count, and one token per
forward step with a KV cache. The encoder never takes a "faster" batched path.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import numpy as np

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"
DEFAULT_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
THREADS = 4  # fixed so float reductions happen in the same order every run


class LM:
    def __init__(self, name: str = DEFAULT_MODEL, revision: str = DEFAULT_REVISION):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        torch.set_num_threads(THREADS)
        torch.use_deterministic_algorithms(True)
        self.torch = torch
        self.name, self.revision = name, revision
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=torch.float32
        ).eval()
        self.vocab = self.model.config.vocab_size
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else 0
        # 4-byte fingerprint stored in every file: decoding with another model fails loudly.
        self.fingerprint = hashlib.sha256(f"{name}@{revision}".encode()).digest()[:4]

    # --- tokenizer -------------------------------------------------------
    def encode_text(self, text: str) -> list[int] | None:
        """Token ids for text, or None if the tokenizer can't round-trip it exactly."""
        ids = self.tok(text, add_special_tokens=False).input_ids
        return ids if self.decode_ids(ids) == text else None

    def decode_ids(self, ids: list[int]) -> str:
        return self.tok.decode(ids, clean_up_tokenization_spaces=False)

    # --- prediction ------------------------------------------------------
    def stepper(self) -> "Stepper":
        return Stepper(self)


class Stepper:
    """Feeds one token at a time; each call returns logits for the next token."""

    def __init__(self, lm: LM):
        self.lm = lm
        self.cache = None

    def feed(self, token: int) -> np.ndarray:
        torch = self.lm.torch
        with torch.inference_mode():
            out = self.lm.model(
                input_ids=torch.tensor([[token]]),
                cache=self.cache,
                use_cache=True,
            )
        self.cache = out.cache
        return out.logits[0, -1].numpy().astype(np.float64)


@lru_cache(maxsize=2)
def get_lm(name: str = DEFAULT_MODEL, revision: str = DEFAULT_REVISION) -> LM:
    return LM(name, revision)
