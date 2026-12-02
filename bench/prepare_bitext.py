"""Builds the replay traffic: samples Bitext customer-support questions, fills their {{...}}
placeholders with random realistic values, and writes them in random order to a JSONL file.
Usage: python bench/prepare_bitext.py --n 2500 --seed 42
Each output line is {"text", "intent", "category"}; the line order is the order replay.py sends them."""

import argparse
import collections
import json
import random
import re
from pathlib import Path

DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
PLACEHOLDER = re.compile(r"\{\{([^}]*)\}\}")

FIRST_NAMES = ["Anna", "Rahul", "Maria", "John", "Priya", "David", "Sara", "Omar", "Lucy", "Chen"]
CITIES = ["Berlin", "Austin", "Mumbai", "Toronto", "Lyon", "Osaka", "Denver", "Leeds"]
COUNTRIES = ["Germany", "Canada", "India", "France", "Japan", "Brazil", "Spain", "Australia"]
ACCOUNT_TYPES = ["premium", "basic", "business", "student"]
CURRENCIES = ["$", "€", "£"]
MONTHS = ["January", "March", "May", "July", "September", "November"]


def make_value(name: str, rng: random.Random) -> str:
    """One random value for a placeholder called `name`, chosen by keyword."""
    key = name.lower()
    # Filled identifiers (order numbers, ...) should trigger the gateway's identifier skip rule,
    # which is exactly what we want to measure.
    if "order" in key or "invoice" in key or "tracking" in key:
        return rng.choice([str(rng.randint(10000, 99999)), f"ORD-{rng.randint(10000, 99999)}"])
    if "account type" in key or "account category" in key:
        return rng.choice(ACCOUNT_TYPES)
    if "account" in key:
        return str(rng.randint(10000000, 99999999))
    if "name" in key:
        return rng.choice(FIRST_NAMES)
    if "email" in key:
        return f"{rng.choice(FIRST_NAMES).lower()}@example.com"
    if "phone" in key:
        return f"555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
    if "date" in key:
        return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}, 2025"
    if "currency" in key:
        return rng.choice(CURRENCIES)
    if "amount" in key:
        return "$" + str(rng.randint(5, 500))
    if "city" in key:
        return rng.choice(CITIES)
    if "country" in key:
        return rng.choice(COUNTRIES)
    return "item"  # generic word for an unknown placeholder


def fill_placeholders(text: str, rng: random.Random) -> str:
    return PLACEHOLDER.sub(lambda m: make_value(m.group(1), rng), text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="bench/datasets/stream.jsonl")
    args = parser.parse_args()

    from datasets import load_dataset  # imported here so the tests don't need it

    rows = load_dataset(DATASET, split="train")

    counts = collections.Counter()
    for instruction in rows["instruction"]:
        counts.update(m.group(0) for m in PLACEHOLDER.finditer(instruction))
    print("Placeholders in the whole dataset:")
    for placeholder, count in counts.most_common():
        print(f"  {count:6d}  {placeholder}")

    rng = random.Random(args.seed)
    # sample() returns the rows in random order: this order is the traffic order.
    chosen = rng.sample(range(len(rows)), args.n)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    intents = set()
    with_placeholder = 0
    with out.open("w") as f:
        for i in chosen:
            row = rows[i]
            if PLACEHOLDER.search(row["instruction"]):
                with_placeholder += 1
            text = fill_placeholders(row["instruction"], rng)
            intents.add(row["intent"])
            f.write(json.dumps({"text": text, "intent": row["intent"], "category": row["category"]}) + "\n")

    print(f"rows written: {args.n} to {out}")
    print(f"distinct intents: {len(intents)}")
    print(f"rows with at least one placeholder: {with_placeholder}")


if __name__ == "__main__":
    main()
