"""Hand check of cache hits: samples hits from a replay CSV into a file you label by hand
(wrong_for_user = 1 if the cached answer would be wrong for this user's question, else 0),
then scores the labels as a false-hit rate.
Usage:
  python bench/hand_check.py sample run.csv hand_check_sample.csv [--n 200] [--seed 42]
  python bench/hand_check.py score hand_check_sample.csv"""

import argparse
import csv
import json
import random
from pathlib import Path

HITS = ("HIT-EXACT", "HIT-SEMANTIC", "HIT-VERIFIED")
COLUMNS = ["i", "x_cache", "text", "matched_prompt", "intent", "matched_intent", "similarity", "verifier",
           "wrong_for_user"]


def make_sample(csv_path, out_path, n=200, seed=42) -> None:
    # Labels are hand work: refuse to write over a file that may already hold them.
    if Path(out_path).exists():
        raise FileExistsError(f"{out_path} already exists; not overwriting")
    with open(csv_path, newline="") as f:
        hits = [r for r in csv.DictReader(f) if r["x_cache"] in HITS]
    if len(hits) > n:
        hits = random.Random(seed).sample(hits, n)
        hits.sort(key=lambda r: int(r["i"]))  # back in stream order, easier to read
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")  # drop the other replay columns
        writer.writeheader()
        for r in hits:
            writer.writerow({**r, "wrong_for_user": ""})


def score(path) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    unlabelled = sum(r["wrong_for_user"] not in ("0", "1") for r in rows)
    if unlabelled:
        return {"rows": len(rows), "unlabelled": unlabelled}
    rates = {}
    for k in HITS:
        group = [r for r in rows if r["x_cache"] == k]
        if group:
            rates[k] = sum(r["wrong_for_user"] == "1" for r in group) / len(group)
    rates["overall"] = sum(r["wrong_for_user"] == "1" for r in rows) / len(rows) if rows else 0.0
    return {"rows": len(rows), "hand_false_hit_rate": rates}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sample", "score"])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "sample":
        make_sample(args.paths[0], args.paths[1], args.n, args.seed)
        print(f"wrote {args.paths[1]}")
    else:
        print(json.dumps(score(args.paths[0]), indent=2))


if __name__ == "__main__":
    main()
