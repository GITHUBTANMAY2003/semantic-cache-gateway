"""Replays a stream of customer-support questions against an OpenAI-compatible server, one at a time,
and records per-request results to a CSV (see bench/replay_summary.py for the analysis).
--mode direct talks to the model server; --mode gateway talks to the cache gateway and also reads its
debug headers (the gateway must run with DEBUG_HEADERS=true).
Usage: python bench/replay.py --base-url http://localhost:8000/v1 --model qwen2.5:1.5b --mode gateway --out out.csv"""

import argparse
import csv
import json
import time
from urllib.parse import unquote

import httpx

# The same system prompt for every request, so all requests share one context key
# and the gateway may match any question against any earlier one.
SYSTEM_PROMPT = "You are a helpful customer support assistant for an online store. Answer briefly and clearly."

COLUMNS = ["i", "text", "intent", "status", "x_cache", "bypass_reason", "similarity", "verifier",
           "matched_prompt", "matched_intent", "latency_ms", "completion_tokens", "finish_reason"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=["direct", "gateway"], required=True)
    parser.add_argument("--stream", default="bench/datasets/stream.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--admin-token", default="")
    args = parser.parse_args()

    with open(args.stream) as f:
        stream = [json.loads(line) for line in f]
    if args.limit:
        stream = stream[: args.limit]
    # The intent of each text, to label what a hit matched. Earlier rows win if a text repeats.
    intent_of = {}
    for item in stream:
        intent_of.setdefault(item["text"], item["intent"])

    root_url = args.base_url.removesuffix("/").removesuffix("/v1")
    client = httpx.Client(timeout=300)

    if args.mode == "gateway" and args.admin_token:
        # Cold start: every run begins with an empty cache.
        r = client.delete(f"{root_url}/admin/cache", headers={"Authorization": f"Bearer {args.admin_token}"})
        print("cache clear:", r.status_code, r.text)

    hits = 0
    total_ms = 0.0
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        # One request at a time, in stream order: concurrent requests would share the GPU
        # and blur each request's latency and GPU-seconds.
        for i, item in enumerate(stream):
            body = {
                "model": args.model,
                "temperature": 0,
                "max_tokens": args.max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["text"]},
                ],
            }
            row = {c: "" for c in COLUMNS}
            row.update(i=i, text=item["text"], intent=item["intent"])
            start = time.perf_counter()
            try:
                r = client.post(f"{args.base_url}/chat/completions", json=body)
                row["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
                row["status"] = r.status_code
                if r.status_code == 200:
                    data = r.json()
                    row["completion_tokens"] = data.get("usage", {}).get("completion_tokens", 0)
                    row["finish_reason"] = data["choices"][0].get("finish_reason", "")
                if args.mode == "gateway":
                    h = r.headers
                    row["x_cache"] = h.get("x-cache", "")
                    row["bypass_reason"] = h.get("x-cache-bypass-reason", "")
                    row["similarity"] = h.get("x-cache-similarity", "")
                    row["verifier"] = h.get("x-cache-verifier", "")
                    row["matched_prompt"] = unquote(h.get("x-cache-matched-prompt", ""))
                    row["matched_intent"] = intent_of.get(row["matched_prompt"], "")
            except Exception as e:
                # Record the failure and carry on with the next request.
                row["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
                row["status"] = f"error: {type(e).__name__}"
            writer.writerow(row)
            f.flush()

            total_ms += row["latency_ms"]
            hits += row["x_cache"].startswith("HIT")
            if (i + 1) % 50 == 0:
                print(f"{i + 1} requests, {hits} hits, average latency {total_ms / (i + 1):.0f} ms", flush=True)

    if args.mode == "gateway":
        stats = client.get(f"{root_url}/stats").json()
        with open(args.out + ".stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        print("gateway /stats:", stats)


if __name__ == "__main__":
    main()
