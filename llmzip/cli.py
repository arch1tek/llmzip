"""Command line: llmzip compress|decompress|bench."""
from __future__ import annotations

import argparse
import gzip
import lzma
import sys
import time
from pathlib import Path

import zstandard

from .codec import DEFAULT_BLOCK, MODES, compress, decompress, mode_of


def _cmd_compress(a):
    text = Path(a.input).read_bytes().decode("utf-8")
    t = time.time()
    data = compress(text, mode=a.mode, block=a.block, fallback=not a.no_fallback)
    out = Path(a.output or a.input + ".lzm")
    out.write_bytes(data)
    if a.verify and decompress(data) != text:
        sys.exit("verification FAILED: decompressed text differs")
    n = len(text.encode())
    print(f"{a.input}: {n} -> {len(data)} bytes ({len(data)/max(n,1):.1%}, "
          f"{8*len(data)/max(len(text),1):.2f} bits/char) mode={mode_of(data)} "
          f"in {time.time()-t:.1f}s -> {out}")


def _cmd_decompress(a):
    text = decompress(Path(a.input).read_bytes())
    if a.output == "-":
        sys.stdout.write(text)
        return
    out = Path(a.output or (a.input[:-4] if a.input.endswith(".lzm") else a.input + ".txt"))
    out.write_bytes(text.encode("utf-8"))
    print(f"{a.input} -> {out} ({len(text.encode())} bytes)")


def _cmd_bench(a):
    cols = ["gzip", "xz", "zstd"] + [m for m in ("rank", "rankac", "prob")]
    print(f"{'file':<16}{'bytes':>7}" + "".join(f"{c:>9}" for c in cols) + "   ok   time")
    totals = {c: 0 for c in cols}
    total_raw = total_chars = 0
    for f in a.files:
        b = Path(f).read_bytes()
        text = b.decode("utf-8")
        sizes = {
            "gzip": len(gzip.compress(b, 9)),
            "xz": len(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)),
            "zstd": len(zstandard.ZstdCompressor(level=19).compress(b)),
        }
        ok, t = True, time.time()
        for m in ("rank", "rankac", "prob"):
            data = compress(text, mode=m, block=a.block, fallback=False)
            ok &= decompress(data) == text
            sizes[m] = len(data)
        for c in cols:
            totals[c] += sizes[c]
        total_raw += len(b)
        total_chars += len(text)
        print(f"{Path(f).name:<16}{len(b):>7}" + "".join(f"{sizes[c]:>9}" for c in cols)
              + f"   {'yes' if ok else 'NO!'}  {time.time()-t:5.1f}s")
    print(f"{'TOTAL':<16}{total_raw:>7}" + "".join(f"{totals[c]:>9}" for c in cols))
    print(f"{'bits/char':<16}{8.0*total_raw/total_chars:>7.2f}"
          + "".join(f"{8*totals[c]/total_chars:>9.2f}" for c in cols))


def main(argv=None):
    p = argparse.ArgumentParser(prog="llmzip", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compress", help="compress a UTF-8 text file")
    c.add_argument("input")
    c.add_argument("-o", "--output")
    c.add_argument("-m", "--mode", choices=list(MODES), default="prob")
    c.add_argument("--block", type=int, default=DEFAULT_BLOCK, help="tokens of context per block")
    c.add_argument("--no-fallback", action="store_true", help="never fall back to plain zstd")
    c.add_argument("--verify", action="store_true", help="decompress afterwards and compare")
    c.set_defaults(fn=_cmd_compress)
    d = sub.add_parser("decompress", help="restore the original text")
    d.add_argument("input")
    d.add_argument("-o", "--output", help="output path, or - for stdout")
    d.set_defaults(fn=_cmd_decompress)
    b = sub.add_parser("bench", help="compare against gzip/xz/zstd, with round-trip check")
    b.add_argument("files", nargs="+")
    b.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    b.set_defaults(fn=_cmd_bench)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
