import random

import pytest

from llmzip import compress, decompress, mode_of
from llmzip.codec import MAGIC

MODEL_MODES = ["rank", "rankac", "prob"]

TEXTS = {
    "english": "The quick brown fox jumps over the lazy dog, then naps in the sun.",
    "unicode": "Grüße 🎉 naïve café — 日本語のテキスト ✓  nbsp",
    "whitespace": "  leading\tand\r\ntrailing  \n\n\n   ",
    "single_char": "a",
    "newline_only": "\n",
    "code": "def f(x):\n    return {k: v**2 for k, v in x.items() if v}\n",
    "gibberish": "zxq vlorp kweeb fnarg qqqjx plimbo wurt xyzzy grelb snorf " * 2,
}


@pytest.mark.parametrize("mode", MODEL_MODES)
@pytest.mark.parametrize("name", list(TEXTS))
def test_roundtrip(name, mode):
    text = TEXTS[name]
    data = compress(text, mode=mode, fallback=False)
    assert decompress(data) == text


@pytest.mark.parametrize("mode", MODEL_MODES)
def test_multiple_blocks(mode):
    text = "Line one of a longer note.\nLine two continues the thought, more or less.\n" * 3
    data = compress(text, mode=mode, block=8, fallback=False)  # forces many blocks
    assert decompress(data) == text


def test_empty():
    for mode in MODEL_MODES + ["raw"]:
        assert decompress(compress("", mode=mode)) == ""


def test_deterministic():
    text = TEXTS["english"]
    assert compress(text, fallback=False) == compress(text, fallback=False)


def test_model_beats_zstd_on_prose():
    text = TEXTS["english"] * 1
    assert len(compress(text, mode="prob", fallback=False)) < len(compress(text, mode="raw"))


def test_fallback_on_random_text():
    rnd = random.Random(0)
    text = "".join(chr(rnd.randrange(0x21, 0x7F)) for _ in range(120))
    data = compress(text)  # fallback on by default
    assert decompress(data) == text
    assert len(data) <= len(compress(text, mode="raw"))


def test_rejects_garbage():
    with pytest.raises(ValueError):
        decompress(b"not an llmzip file")


def test_rejects_wrong_model():
    data = bytearray(compress(TEXTS["english"], fallback=False))
    assert mode_of(bytes(data)) == "prob"
    data[5] ^= 0xFF  # corrupt the model fingerprint
    with pytest.raises(ValueError, match="different model"):
        decompress(bytes(data))


def test_header():
    data = compress(TEXTS["english"], fallback=False)
    assert data[:3] == MAGIC


def test_type_check():
    with pytest.raises(TypeError):
        compress(b"bytes are not text")
