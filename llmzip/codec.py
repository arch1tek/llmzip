"""llmzip: lossless text compression driven by a small language model.

    data = compress(text)          # -> bytes
    text = decompress(data)        # -> str, identical to the input

Modes
-----
  raw   zstd on the UTF-8 bytes. Used as a fallback whenever the model can't
        help (tokenizer can't round-trip the text, or the model output is
        bigger, e.g. random data). No model needed to decode.
  rank  for each token, store the rank of the real token in the model's sorted
        predictions, then zstd the rank stream.
  rankac  same ranks, but coded with an adaptive arithmetic coder that learns
        how often each rank shows up.
  prob  (default) arithmetic-code each token with the model's full probability
        distribution: a token the model was 99% sure of costs ~0.01 bits.

File layout
-----------
  b"LZM" version(1)  mode(1)
  mode raw : zstd frame
  otherwise: fingerprint(4)  varint(block)  varint(n_tokens)  payload
Text longer than `block` tokens is split into blocks that each restart from
BOS, so the model's context never exceeds `block`.
"""
from __future__ import annotations

import io

import constriction
import numpy as np
import zstandard

from .model import get_lm

MAGIC = b"LZM"
VERSION = 1
MODES = {"raw": 0, "rank": 1, "rankac": 2, "prob": 3}
MODE_NAMES = {v: k for k, v in MODES.items()}
DEFAULT_BLOCK = 1024
ZSTD_LEVEL = 19

# Adaptive rank model: symbols 0..ESC-1 are ranks, ESC means "rank >= ESC,
# followed by the exact rank as two uniform bytes".
ESC = 255
ADAPT_INC = 32.0

Categorical = constriction.stream.model.Categorical
_UNIFORM_BYTE = Categorical(np.ones(256), perfect=False)


# --- small helpers ------------------------------------------------------
def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _read_varint(buf: io.BytesIO) -> int:
    shift = n = 0
    while True:
        b = buf.read(1)
        if not b:
            raise ValueError("truncated varint")
        n |= (b[0] & 0x7F) << shift
        shift += 7
        if not b[0] & 0x80:
            return n


def _softmax(logits: np.ndarray) -> np.ndarray:
    p = np.exp(logits - logits.max())
    return p / p.sum()


def _rank_of(logits: np.ndarray, tok: int) -> int:
    """Position of tok when sorted by logit descending, ties -> lower id first."""
    v = logits[tok]
    return int(np.count_nonzero(logits > v) + np.count_nonzero(logits[:tok] == v))


def _token_at_rank(logits: np.ndarray, rank: int) -> int:
    return int(np.argsort(-logits, kind="stable")[rank])


def _words_to_bytes(words: np.ndarray) -> bytes:
    return words.astype("<u4").tobytes()


def _bytes_to_words(b: bytes) -> np.ndarray:
    if len(b) % 4:
        raise ValueError("corrupt payload length")
    return np.frombuffer(b, dtype="<u4").astype(np.uint32)


class _AdaptiveRanks:
    """Frequency-count model over rank symbols, updated identically on both sides."""

    def __init__(self):
        self.counts = np.ones(ESC + 1)

    def model(self):
        return Categorical(self.counts, perfect=False)

    def update(self, sym: int):
        self.counts[sym] += ADAPT_INC


def _blocks(n: int, block: int):
    for start in range(0, n, block):
        yield start, min(start + block, n)


# --- core per-mode coders ----------------------------------------------
def _encode_tokens(lm, ids: list[int], mode: str, block: int) -> bytes:
    enc = constriction.stream.queue.RangeEncoder() if mode in ("prob", "rankac") else None
    adapt = _AdaptiveRanks() if mode == "rankac" else None
    ranks = bytearray()
    for start, end in _blocks(len(ids), block):
        st = lm.stepper()
        logits = st.feed(lm.bos)
        for i in range(start, end):
            t = ids[i]
            if mode == "prob":
                enc.encode(np.array([t], dtype=np.int32), Categorical(_softmax(logits), perfect=False))
            else:
                r = _rank_of(logits, t)
                if mode == "rank":
                    ranks += _varint(r)
                else:
                    sym = min(r, ESC)
                    enc.encode(np.array([sym], dtype=np.int32), adapt.model())
                    adapt.update(sym)
                    if sym == ESC:
                        enc.encode(np.array([r >> 8, r & 0xFF], dtype=np.int32), _UNIFORM_BYTE)
            if i + 1 < end:
                logits = st.feed(t)
    if mode == "rank":
        return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(bytes(ranks))
    return _words_to_bytes(enc.get_compressed())


def _decode_tokens(lm, payload: bytes, mode: str, n: int, block: int) -> list[int]:
    if mode == "rank":
        rbuf = io.BytesIO(zstandard.ZstdDecompressor().decompress(payload))
    else:
        dec = constriction.stream.queue.RangeDecoder(_bytes_to_words(payload))
        adapt = _AdaptiveRanks() if mode == "rankac" else None
    ids: list[int] = []
    for start, end in _blocks(n, block):
        st = lm.stepper()
        logits = st.feed(lm.bos)
        for i in range(start, end):
            if mode == "prob":
                t = int(dec.decode(Categorical(_softmax(logits), perfect=False), 1)[0])
            else:
                if mode == "rank":
                    r = _read_varint(rbuf)
                else:
                    sym = int(dec.decode(adapt.model(), 1)[0])
                    adapt.update(sym)
                    if sym == ESC:
                        hi, lo = dec.decode(_UNIFORM_BYTE, 2)
                        r = (int(hi) << 8) | int(lo)
                    else:
                        r = sym
                if r >= lm.vocab:
                    raise ValueError("corrupt data: rank out of range")
                t = _token_at_rank(logits, r)
            ids.append(t)
            if i + 1 < end:
                logits = st.feed(t)
    return ids


# --- public API ---------------------------------------------------------
def _raw(text: str) -> bytes:
    body = zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(text.encode("utf-8"))
    return MAGIC + bytes([VERSION, MODES["raw"]]) + body


def compress(text: str, mode: str = "prob", block: int = DEFAULT_BLOCK, fallback: bool = True) -> bytes:
    """Compress text losslessly. Returns bytes that decompress() turns back into text.

    With fallback=True (default) the result is never bigger than plain zstd:
    if the model-based output loses, the zstd version is stored instead.
    """
    if not isinstance(text, str):
        raise TypeError("compress() takes str; decode your bytes as UTF-8 first")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    if block < 1:
        raise ValueError("block must be >= 1")
    raw = _raw(text)
    if mode == "raw" or not text:
        return raw
    lm = get_lm()
    ids = lm.encode_text(text)
    if ids is None:  # tokenizer can't reproduce this text exactly
        return raw
    if lm.vocab > 1 << 16 and mode == "rankac":  # escape codes ranks in 16 bits
        raise ValueError("vocabulary too large for rankac mode")
    payload = _encode_tokens(lm, ids, mode, block)
    out = (
        MAGIC + bytes([VERSION, MODES[mode]]) + lm.fingerprint
        + _varint(block) + _varint(len(ids)) + payload
    )
    return raw if fallback and len(raw) <= len(out) else out


def decompress(data: bytes) -> str:
    """Inverse of compress()."""
    data = bytes(data)
    if data[:3] != MAGIC or len(data) < 5:
        raise ValueError("not an llmzip stream")
    if data[3] != VERSION:
        raise ValueError(f"unsupported llmzip version {data[3]}")
    mode = MODE_NAMES.get(data[4])
    if mode is None:
        raise ValueError(f"unknown mode {data[4]}")
    if mode == "raw":
        return zstandard.ZstdDecompressor().decompress(data[5:]).decode("utf-8")
    lm = get_lm()
    if data[5:9] != lm.fingerprint:
        raise ValueError("this file was made with a different model; can't decode")
    buf = io.BytesIO(data[9:])
    block = _read_varint(buf)
    n = _read_varint(buf)
    ids = _decode_tokens(lm, buf.read(), mode, n, block)
    return lm.decode_ids(ids)


def mode_of(data: bytes) -> str:
    """Which mode a compressed stream used (useful to see if fallback kicked in)."""
    return MODE_NAMES.get(data[4], "?") if data[:3] == MAGIC else "?"
