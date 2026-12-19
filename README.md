# llmzip

Lossless text compression with a small pretrained language model
([SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), CPU only).

The model reads the text one token at a time and predicts the next one. We
store only how surprised it was, and the decoder runs the same model to
rebuild every token exactly.

This is an independent implementation of LLM-based compression; see
[LLMZip](https://arxiv.org/abs/2306.04050) (Valmeekam et al., 2023) and
[Language Modeling Is Compression](https://arxiv.org/abs/2309.10668)
(Delétang et al., DeepMind, 2023), and
[Shannon (1951)](https://doi.org/10.1002/j.1538-7305.1951.tb01366.x) for the
original idea.

```python
from llmzip import compress, decompress

data = compress("hey are we still on for dinner tomorrow?")   # -> bytes
text = decompress(data)                                         # -> the exact original str
```

```bash
llmzip compress notes.txt --verify       # writes notes.txt.lzm
llmzip decompress notes.txt.lzm -o -     # prints the original text
llmzip bench samples/*.txt               # compare with gzip / xz / zstd
```

## Results

On the files in `samples/`, which were written for this project so the model
can't have memorized them. Sizes in bytes, including llmzip's 11 to 12 byte header.
Every llmzip row was decompressed and checked to match the original exactly.

| file | original | gzip -9 | xz -9e | zstd -19 | rank | rankac | **prob** |
|---|---:|---:|---:|---:|---:|---:|---:|
| article.txt | 1698 | 920 | 1040 | 911 | 295 | 265 | **209** |
| chat.txt | 162 | 140 | 204 | 124 | 70 | 56 | **44** |
| code.py.txt | 867 | 400 | 472 | 411 | 128 | 97 | **69** |
| mixed.txt (German, Japanese, emoji) | 284 | 269 | 312 | 259 | 128 | 113 | **85** |
| story.txt | 1754 | 928 | 1040 | 918 | 339 | 313 | **253** |
| technical.txt | 1605 | 850 | 964 | 844 | 314 | 297 | **241** |
| **bits per character** | 8.08 | 4.45 | 5.11 | 4.40 | 1.62 | 1.45 | **1.14** |

`prob` mode is about 3.8× smaller than zstd on these files. Short files flatter
llmzip a little because gzip, xz and zstd carry bigger headers, but the gap
holds on the 1.7 KB files too.

## Modes

| mode | what is stored |
|---|---|
| `prob` (default) | Each token is arithmetic-coded with the model's full probability distribution. A token the model was 99% sure of costs about 0.01 bits. |
| `rankac` | The rank of each real token in the model's sorted predictions, coded with an adaptive arithmetic coder that learns how often each rank appears. Ranks of 255 and above are escaped and stored in 16 bits. |
| `rank` | The same ranks as variable-length integers, then zstd. |
| `raw` | zstd on the UTF-8 bytes; no model needed. |

By default `compress()` also builds the `raw` version and keeps whichever is
smaller. Text the model can't predict (random strings, base64) therefore never
gets bigger than plain zstd. Pass `fallback=False` to force the model.

## How it stays lossless

* **Same computation on both sides.** Encoder and decoder run one token per
  forward step with a KV cache, on CPU in float32 with a fixed thread count of 4
  and deterministic algorithms. The encoder never takes a faster batched path,
  because a different summation order would change the probabilities.
* **Exact tokenization.** The tokenizer is byte-level BPE. The decoder rebuilds
  token ids directly and never re-tokenizes. If a text doesn't round-trip
  through the tokenizer, `compress()` stores it as `raw`.
* **Model fingerprint.** Each file records a 4-byte hash of the model name and
  pinned revision, so decoding with a different model fails with an error
  instead of producing garbage.
* **Blocks.** Text longer than `block` tokens (default 1024) is split into
  blocks that each start again from the beginning-of-sequence token.

### File layout

```
"LZM"  version:u8  mode:u8
  raw:      zstd frame
  others:   fingerprint[4]  varint(block)  varint(n_tokens)  payload
```

## Limitations

* **Speed.** About 35–40 tokens per second on 4 CPU cores, for both compression
  and decompression. That's roughly 150 bytes of English per second.
* **Portability.** Files decode on the same machine and software stack that made
  them. Different CPUs or PyTorch builds can compute slightly different
  floating-point results, and in `prob` mode even a tiny difference breaks
  decoding. The rank modes are more tolerant but not immune.
* **Model download.** The first run downloads about 270 MB of weights, which is
  far bigger than any file you'd compress. It pays off only when the model is
  shared across many messages.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'
pytest -q            # 32 round-trip and edge-case tests, about 1 minute
```
