"""Summarises a replay CSV (written by bench/replay.py): hit rates, latency percentiles, tokens and
GPU-seconds generated vs avoided, and the intent-mismatch false-hit rate. Also plots the rolling hit rate.
Usage: python bench/replay_summary.py results.csv   (prints the summary, writes results.csv.summary.json)"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HITS = ("HIT-EXACT", "HIT-SEMANTIC", "HIT-VERIFIED")


def read_rows(csv_path) -> list[dict]:
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def kind(r: dict) -> str:
    # An empty x_cache means the request went straight to the model (direct mode).
    return r["x_cache"] or "DIRECT"


def summarize(csv_path) -> dict:
    all_rows = read_rows(csv_path)
    # A failed request has no usable latency or answer, so it is counted apart.
    rows = [r for r in all_rows if r["status"] == "200"]
    counts = Counter(kind(r) for r in rows)
    hits = sum(counts[h] for h in HITS)

    latency = {}
    for k in counts:
        values = [float(r["latency_ms"]) for r in rows if kind(r) == k]
        # Rounded: percentile arithmetic leaves float noise like 3849.9999999999995.
        latency[k] = {"p50": round(float(np.percentile(values, 50)), 1), "p95": round(float(np.percentile(values, 95)), 1)}

    # Rows that ran the model: misses, bypasses, and everything in direct mode.
    generated = [r for r in rows if kind(r) not in HITS]
    hit_rows = [r for r in rows if kind(r) in HITS]

    # Earlier MISS rows by text, to look up what a hit's matched prompt originally cost.
    # setdefault keeps the first one if the same text was missed twice.
    miss_ms = {}
    for r in rows:
        if kind(r) == "MISS":
            miss_ms.setdefault(r["text"], float(r["latency_ms"]))
    avoided_ms = 0.0
    skipped = 0
    for r in hit_rows:
        if r["matched_prompt"] in miss_ms:
            avoided_ms += miss_ms[r["matched_prompt"]]
        else:
            skipped += 1

    mismatch = {}
    for k in HITS:
        known = [r for r in hit_rows if kind(r) == k and r["matched_intent"]]
        if known:
            mismatch[k] = sum(r["matched_intent"] != r["intent"] for r in known) / len(known)
    known = [r for r in hit_rows if r["matched_intent"]]
    mismatch["overall"] = sum(r["matched_intent"] != r["intent"] for r in known) / len(known) if known else 0.0

    return {
        "errors": len(all_rows) - len(rows),
        "counts": dict(counts),
        # BYPASS is left out of the hit rate, as in /stats.
        "hit_rate": hits / (hits + counts["MISS"]) if hits + counts["MISS"] else 0.0,
        "bypass_rate": counts["BYPASS"] / len(rows) if rows else 0.0,
        "bypass_reasons": dict(Counter(r["bypass_reason"] for r in rows if kind(r) == "BYPASS")),
        "latency_ms": latency,
        "tokens_generated": sum(int(r["completion_tokens"] or 0) for r in generated),
        "tokens_avoided": sum(int(r["completion_tokens"] or 0) for r in hit_rows),
        "gpu_seconds_generated": sum(float(r["latency_ms"]) for r in generated) / 1000,
        "gpu_seconds_avoided": avoided_ms / 1000,
        "gpu_hits_skipped": skipped,
        "intent_mismatch_rate": mismatch,
        # Cut off at max_tokens; the gateway never stores these.
        "truncated": sum(r["finish_reason"] == "length" for r in rows),
    }


def plot_rolling(csv_paths, labels, out_png, window=200) -> None:
    import matplotlib

    matplotlib.use("Agg")  # no window; just write the file
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    for path, label in zip(csv_paths, labels):
        # BYPASS rows are dropped, so the window only holds requests that could have hit.
        rows = [r for r in read_rows(path) if r["status"] == "200" and r["x_cache"] != "BYPASS"]
        is_hit = np.array([r["x_cache"] in HITS for r in rows], dtype=float)
        if len(is_hit) == 0:
            continue
        w = min(window, len(is_hit))
        rolling = np.convolve(is_hit, np.ones(w) / w, mode="valid")  # mean of each full window
        plt.plot(np.arange(w, len(is_hit) + 1), rolling, label=label)
    plt.xlabel("request number (bypassed requests not counted)")
    plt.ylabel(f"hit rate, last {window} requests")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close()


def main() -> None:
    csv_path = sys.argv[1]
    result = summarize(csv_path)
    print(json.dumps(result, indent=2))
    Path(csv_path + ".summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
