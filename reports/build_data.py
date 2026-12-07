"""Collect the real numbers behind reports/how-llmzip-works.html.

Per-token costs come from one batched forward pass per 1024-token block (same
blocking and BOS restart as llmzip). Batched logits differ from llmzip's
one-token-at-a-time path by ~1e-5, which is irrelevant for sizes but is why
llmzip itself never batches.

    HF_HOME=$PWD/.venv/hf-cache .venv/bin/python reports/build_data.py
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import zstandard

from llmzip.codec import DEFAULT_BLOCK
from llmzip.model import get_lm

ROOT = Path(__file__).resolve().parent.parent
NOVEL = ROOT / "tmp" / "novella53.txt"
GIBBERISH = ROOT / "tmp" / "gibberish.txt"
lm = get_lm()


def token_costs(text, block=DEFAULT_BLOCK, top=3):
    """For every token: (text, bits, prob, rank, top-k guesses)."""
    ids = lm.encode_text(text)
    rows = []
    for s in range(0, len(ids), block):
        chunk = [lm.bos] + ids[s:s + block]
        with torch.inference_mode():
            logits = lm.model(input_ids=torch.tensor([chunk])).logits[0, :-1].double()
        logp = torch.log_softmax(logits, -1)
        for j, t in enumerate(chunk[1:]):
            lp = logp[j]
            p = math.exp(lp[t].item())
            rank = int((lp > lp[t]).sum())
            tv, ti = lp.topk(top)
            rows.append({
                "t": lm.tok.decode([t]),
                "bits": -lp[t].item() / math.log(2),
                "p": p,
                "rank": rank,
                "top": [[lm.tok.decode([int(i)]), math.exp(v.item())] for v, i in zip(tv, ti)],
                "blockStart": j == 0,
            })
    return ids, rows


def window(rows, text_rows_start, n):
    return [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
             if k != "top"} | {"top": [[a, round(b, 4)] for a, b in r["top"]]}
            for r in rows[text_rows_start:text_rows_start + n]]


def find_token_index(rows, needle, start=0):
    acc, offsets = "", []
    for r in rows:
        offsets.append(len(acc))
        acc += r["t"]
    pos = acc.index(needle, sum(len(r["t"]) for r in rows[:start]))
    return next(i for i, o in enumerate(offsets) if o >= pos)


def lz77(data: bytes, min_len=4, max_dist=1 << 20):
    """Toy greedy LZ77 parse (the core idea of gzip/zstd), for illustration."""
    out, i, last = [], 0, {}
    while i < len(data):
        best_len = best_dist = 0
        key = data[i:i + min_len]
        for j in reversed(last.get(key, [])[-64:]):
            if i - j > max_dist:
                break
            L = 0
            while i + L < len(data) and data[j + L] == data[i + L] and L < 255:
                L += 1
            if L > best_len:
                best_len, best_dist = L, i - j
        for k in range(i, i + max(best_len, 1)):
            last.setdefault(data[k:k + min_len], []).append(k)
        if best_len >= min_len:
            out.append(("copy", best_len, best_dist))
            i += best_len
        else:
            out.append(("lit", 1, 0))
            i += 1
    return out


def histogram(rows):
    edges = [0, 0.1, 0.5, 1, 2, 4, 8, 16, 1e9]
    labels = ["<0.1", "0.1–0.5", "0.5–1", "1–2", "2–4", "4–8", "8–16", "16+"]
    bits = np.array([r["bits"] for r in rows])
    return [{"label": l, "share": float(((bits >= a) & (bits < b)).mean())}
            for l, a, b in zip(labels, edges, edges[1:])]


def summary(name, text, rows):
    b = text.encode()
    bits = sum(r["bits"] for r in rows)
    parse = lz77(b)
    copied = sum(n for kind, n, _ in parse if kind == "copy")
    return {
        "name": name, "bytes": len(b), "chars": len(text), "tokens": len(rows),
        "zstd": len(zstandard.ZstdCompressor(level=19).compress(b)),
        "llmzipEstBytes": round(bits / 8),
        "bitsPerToken": bits / len(rows),
        "charsPerToken": len(text) / len(rows),
        "rank0": float(np.mean([r["rank"] == 0 for r in rows])),
        "lzCopiedShare": copied / len(b),
        "hist": histogram(rows),
    }


def step_probs(ids, k, block=DEFAULT_BLOCK):
    """Full next-token distribution llmzip uses for token k (same block context)."""
    s = k // block * block
    chunk = [lm.bos] + ids[s:k]
    with torch.inference_mode():
        logits = lm.model(input_ids=torch.tensor([chunk])).logits[0, -1].double()
    return torch.softmax(logits, -1).numpy()


def slices(p, keep, min_p=2e-4):
    """The [0,1) number line in token-id order, as constriction lays it out.

    Tokens with p >= min_p (and the ids in `keep`) are listed individually;
    runs of smaller tokens between them are merged into one grey 'gap'.
    """
    starts = np.concatenate([[0.0], np.cumsum(p)[:-1]])
    big = sorted(set(np.flatnonzero(p >= min_p).tolist()) | set(keep))
    segs, prev = [], 0
    for i in big:
        if i > prev:
            segs.append({"gap": i - prev, "s": float(starts[prev]), "p": float(starts[i] - starts[prev])})
        segs.append({"id": i, "t": lm.tok.decode([i]), "s": float(starts[i]), "p": float(p[i])})
        prev = i + 1
    if prev < len(p):
        segs.append({"gap": len(p) - prev, "s": float(starts[prev]), "p": float(1 - starts[prev])})
    return segs


def find_tie(ids, lo, hi):
    """Highest-probability pair of distinct tokens with exactly equal probability."""
    best = None
    for k in range(lo, hi):
        p = step_probs(ids, k)
        order = np.argsort(-p, kind="stable")[:3000]
        v = p[order]
        for j in np.flatnonzero(v[:-1] == v[1:]):
            if best is None or v[j] > best[0]:
                best = (float(v[j]), k, int(order[j]), int(order[j + 1]), p)
    return best


def main():
    novel = NOVEL.read_text()
    gib = GIBBERISH.read_text()
    nids, nrows = token_costs(novel)
    _, grows = token_costs(gib[:20000])  # 20 KB of gibberish is plenty for the stats

    # Passage 1: an ordinary sentence for the token strip + interval demo.
    i_plain = find_token_index(nrows, "The shop smelled of oil")
    # Passage 2: the price card, which repeats ~33 KB after its first appearance.
    first = find_token_index(nrows, " Whatever is fair")
    second = find_token_index(nrows, " Whatever is fair", first + 30)

    # zstd's view of passage 2: toy LZ77 over the whole novel, sliced to the passage.
    b = novel.encode()
    p2 = "Whatever is fair. If you cannot pay, then whatever you can. If you cannot pay anything, then come back when you can, and tell us how it is going."
    p2_at = novel.index(p2, novel.index("She asked how much she owed"))
    pos, segs = 0, []
    for kind, n, dist in lz77(b):
        if pos + n > len(novel[:p2_at].encode()) and pos < len(novel[:p2_at + len(p2)].encode()):
            segs.append({"kind": kind, "text": b[pos:pos + n].decode(errors="replace"), "dist": dist})
        pos += n

    data = {
        "novel": summary("53 KB novel", novel, nrows),
        "gibberish": summary("gibberish (first 20 KB)", gib[:20000], grows),
        "measured": {"novelBytes": 53487, "zstd": 18619, "xz": 18388, "gzip": 19715, "llmzip": 6841,
                     "gibBytes": 100000, "gibZstd": 48023, "gibXz": 47452, "gibLlmzip": 49698},
        "plain": window(nrows, i_plain, 60),
        "repeatFirst": window(nrows, first, 35),  # " Whatever" ... " going."
        "repeatSecond": window(nrows, second, 35),
        "repeatSecondBlockStart": second // DEFAULT_BLOCK * DEFAULT_BLOCK,
        "repeatFirstIdx": first, "repeatSecondIdx": second,
        "lzSegments": segs,
        "gibStrip": window(grows, 0, 50),
    }

    # "How the bits point to one token": real number lines for three steps of passage 1.
    data["lines"] = []
    for k in (i_plain + 1, i_plain + 2, i_plain + 3):  # " shop", " sm", "elled"
        p = step_probs(nids, k)
        data["lines"].append({"context": lm.decode_ids(nids[i_plain:k]), "target": nids[k],
                              "segs": slices(p, [nids[k]])})
    # A real exact tie from the same passage.
    pt, k, a, b2, p = find_tie(nids, i_plain, i_plain + 60)
    data["tie"] = {"context": lm.decode_ids(nids[max(i_plain, k - 12):k]), "p": pt, "rank": int((p > pt).sum()),
                   "a": {"id": a, "t": lm.tok.decode([a]), "s": float(p[:a].sum())},
                   "b": {"id": b2, "t": lm.tok.decode([b2]), "s": float(p[:b2].sum())},
                   "actual": lm.tok.decode([nids[k]])}
    # A .js file (not .json) so the report works when opened straight from disk.
    out = ROOT / "reports" / "data.js"
    out.write_text("window.DATA = " + json.dumps(data, ensure_ascii=False) + ";\n")
    print(f"wrote {out}")
    for k in ("novel", "gibberish"):
        s = data[k]
        print(k, {x: s[x] for x in s if x != "hist"})


if __name__ == "__main__":
    main()
