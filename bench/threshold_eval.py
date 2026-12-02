"""Threshold study: on labelled question pairs, how often would each cache rule serve a wrong
answer (false-hit rate), and how many true duplicates would it catch (recall)? The answers
let us choose tau_low and p_verify from data instead of guessing.

Three rules are compared: plain cosine (hit if sim >= tau); the gateway's verified rule
(hit if sim >= tau_high, or tau <= sim < tau_high and the verifier says >= p); and "always verify"
(hit if sim >= tau and the verifier says >= p, with no tau_high shortcut).

Data: a random sample of QQP (Quora Question Pairs) plus our own customer-support hard negatives.
The verifier model was trained on Quora duplicate questions, so its QQP results may be optimistic;
that is why the hard negatives are reported separately. QQP labels are also noisy, so a sample of
QQP "false hits" is written to qqp_false_hit_audit.csv for a person to re-label; once labelled,
the sweep also reports a corrected false-hit rate.

Run from the repo root: python bench/threshold_eval.py --qqp-n 5000 --seed 42"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# Run as a script, Python only puts bench/ on the path; add the repo root so `gateway` imports.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from gateway.config import Settings  # noqa: E402

HARD_NEGATIVES = REPO_ROOT / "bench" / "datasets" / "hard_negatives.csv"
RESULTS = REPO_ROOT / "bench" / "results"
SCORES = RESULTS / "threshold_scores.csv"
QQP_INDICES = RESULTS / "threshold_qqp_indices.txt"
SWEEP = RESULTS / "threshold_sweep.csv"
AUDIT = RESULTS / "qqp_false_hit_audit.csv"
AUDIT_N = 100
MIN_AUDITED = 20  # fewer audited rows inside a setting's false hits: too few to estimate a share

TAU_HIGH = 0.98
COSINE_TAUS = [round(0.70 + i / 100, 2) for i in range(30)]  # 0.70 ... 0.99
VERIFIED_TAUS = COSINE_TAUS[:-2]  # 0.70 ... 0.97: the grey zone must end below tau_high
ALWAYS_TAUS = COSINE_TAUS  # 0.70 ... 0.99: no tau_high, so tau can go all the way up
PS = (0.5, 0.7, 0.8, 0.9)
MAX_FALSE_HITS = 0.01  # the target: at most 1 wrong answer per 100 served
SUBSETS = ("combined", "qqp", "hard_neg")
SCORE_COLUMNS = ["source", "category", "a", "b", "label", "sim", "verifier"]


def _summarize(hit: np.ndarray, labels) -> dict:
    """Precision, recall and false-hit rate from a boolean array of predicted hits."""
    labels = np.asarray(labels)
    tp = int(np.sum(hit & (labels == 1)))
    fp = int(np.sum(hit & (labels == 0)))
    fn = int(np.sum(~hit & (labels == 1)))
    hits = tp + fp
    return {
        # No hits served: nothing was wrong, and nothing was caught.
        "precision": tp / hits if hits else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "false_hit_rate": fp / hits if hits else 0.0,
        "hits": hits,
        "false_hits": fp,
    }


def metrics(sims, labels, tau: float) -> dict:
    """Cosine rule: a pair is a hit if its similarity is at least tau."""
    return _summarize(np.asarray(sims) >= tau, labels)


def verified_hits(sims, verifier, tau: float, p: float, tau_high: float = TAU_HIGH) -> np.ndarray:
    """The gateway's rule: a hit above tau_high, or in the grey zone [tau, tau_high) if the verifier says >= p."""
    sims = np.asarray(sims)
    verifier = np.asarray(verifier)
    grey = (sims >= tau) & (sims < tau_high)
    return (sims >= tau_high) | (grey & (verifier >= p))


def always_hits(sims, verifier, tau: float, p: float) -> np.ndarray:
    """Always verify: a hit only if sim >= tau and the verifier says >= p, even above tau_high."""
    return (np.asarray(sims) >= tau) & (np.asarray(verifier) >= p)


def verified_metrics(sims, verifier, labels, tau: float, p: float, tau_high: float = TAU_HIGH) -> dict:
    return _summarize(verified_hits(sims, verifier, tau, p, tau_high), labels)


def always_metrics(sims, verifier, labels, tau: float, p: float) -> dict:
    return _summarize(always_hits(sims, verifier, tau, p), labels)


def corrected_false_hit_rate(qqp_false_hits: int, share: float, other_false_hits: int, hits: int) -> float:
    """False-hit rate with QQP false hits scaled by the share the audit found really different.
    other_false_hits are the hard negatives' (0 for the qqp subset), whose labels we trust."""
    return (qqp_false_hits * share + other_false_hits) / hits if hits else 0.0


def load_pairs(qqp_n: int, seed: int) -> list[dict]:
    """A seeded random sample of QQP validation pairs, then every hard-negative row."""
    from datasets import load_dataset  # slow import, only needed when computing scores

    qqp = load_dataset("nyu-mll/glue", "qqp", split="validation")
    indices = np.random.default_rng(seed).choice(len(qqp), size=qqp_n, replace=False)
    QQP_INDICES.write_text("\n".join(str(i) for i in indices) + "\n")  # so the sample can be rebuilt
    rows = [
        {"source": "qqp", "category": "", "a": r["question1"], "b": r["question2"], "label": r["label"]}
        for r in qqp.select(indices)
    ]
    with open(HARD_NEGATIVES, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"source": "hard_neg", "category": r["category"], "a": r["a"], "b": r["b"], "label": int(r["label"])})
    return rows


def compute_scores(rows: list[dict]) -> None:
    """Add sim and verifier to every row, with the same models and calls the gateway uses."""
    from gateway.embedder import Embedder  # torch: only imported when scores are computed
    from gateway.verifier import Verifier

    settings = Settings(_env_file=None)
    embedder = Embedder(settings.embed_model)
    verifier = Verifier(settings.verifier_model)
    start = time.perf_counter()
    for i, row in enumerate(rows, 1):
        # Unit vectors, so the dot product is the cosine similarity.
        row["sim"] = float(embedder.embed(row["a"]) @ embedder.embed(row["b"]))
        row["verifier"] = verifier.score(row["a"], row["b"])
        if i % 500 == 0:
            print(f"  scored {i}/{len(rows)} pairs ({time.perf_counter() - start:.0f} s)")
    print(f"Scored {len(rows)} pairs in {time.perf_counter() - start:.1f} s")


def load_scores() -> list[dict]:
    with open(SCORES, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["label"] = int(row["label"])
        row["sim"] = float(row["sim"])
        row["verifier"] = float(row["verifier"])
    return rows


def save_scores(rows: list[dict]) -> None:
    with open(SCORES, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def sweep(rows: list[dict]) -> list[dict]:
    """Every rule setting on every subset, one result row each."""
    results = []
    for subset in SUBSETS:
        chosen = [r for r in rows if subset == "combined" or r["source"] == subset]
        sims = [r["sim"] for r in chosen]
        verifier = [r["verifier"] for r in chosen]
        labels = [r["label"] for r in chosen]
        for tau in COSINE_TAUS:
            results.append({"subset": subset, "rule": "cosine", "tau": tau, "p": None, **metrics(sims, labels, tau)})
        for tau in VERIFIED_TAUS:
            for p in PS:
                m = verified_metrics(sims, verifier, labels, tau, p)
                results.append({"subset": subset, "rule": "verified", "tau": tau, "p": p, **m})
        for tau in ALWAYS_TAUS:
            for p in PS:
                m = always_metrics(sims, verifier, labels, tau, p)
                results.append({"subset": subset, "rule": "always", "tau": tau, "p": p, **m})
    # Hard negatives only: the share of the traps (label-0 pairs) each setting falls for.
    traps = sum(1 for r in rows if r["source"] == "hard_neg" and r["label"] == 0)
    for r in results:
        r["fooled"] = r["false_hits"] / traps if r["subset"] == "hard_neg" else None
        r["corrected_false_hit_rate"] = None
        r["audited_n"] = None
    return results


def hit_mask(rule: str, sims, verifier, tau: float, p: float) -> np.ndarray:
    return verified_hits(sims, verifier, tau, p) if rule == "verified" else always_hits(sims, verifier, tau, p)


def write_audit(rows: list[dict]) -> None:
    """A random sample of QQP label-0 pairs that the loosest verified or always setting would serve.
    Every stricter verified/always setting's QQP false hits are a subset of these candidates."""
    if AUDIT.exists():
        print(f"\n{AUDIT.relative_to(REPO_ROOT)} already exists; not overwritten (it may hold your labels).")
        return
    ids = [i for i, r in enumerate(rows) if r["source"] == "qqp" and r["label"] == 0]
    sims = np.array([rows[i]["sim"] for i in ids])
    verifier = np.array([rows[i]["verifier"] for i in ids])
    loosest = hit_mask("verified", sims, verifier, 0.70, 0.5) | hit_mask("always", sims, verifier, 0.70, 0.5)
    candidates = [i for i, hit in zip(ids, loosest) if hit]
    sample = sorted(np.random.default_rng(42).choice(candidates, size=min(AUDIT_N, len(candidates)), replace=False))
    with open(AUDIT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row_id", "a", "b", "sim", "verifier", "really_different"])
        writer.writeheader()
        for i in sample:
            r = rows[i]
            writer.writerow({"row_id": int(i), "a": r["a"], "b": r["b"], "sim": r["sim"], "verifier": r["verifier"], "really_different": ""})
    print(f"\nWrote {AUDIT.relative_to(REPO_ROOT)}: {len(sample)} of {len(candidates)} candidate QQP false hits, ready to label.")


def load_audit(rows: list[dict]) -> list[dict] | None:
    """The labelled audit rows, or None (with a message) if the file is missing, unlabelled or stale."""
    if not AUDIT.exists():
        return None
    with open(AUDIT, newline="") as f:
        audit = list(csv.DictReader(f))
    for a in audit:
        r = rows[int(a["row_id"])]
        # The scores were recomputed after the audit was written: row ids no longer point at the same pairs.
        if (r["a"], r["b"]) != (a["a"], a["b"]):
            print(f"Audit row_id {a['row_id']} no longer matches {SCORES.name}; skipping the correction.")
            return None
    if any(a["really_different"].strip() not in ("0", "1") for a in audit):
        print("Audit file is not fully labelled (really_different must be 0 or 1); skipping the correction.")
        return None
    errors = sum(1 for a in audit if a["really_different"].strip() == "0")
    print(f"Audit: {errors} of {len(audit)} audited QQP false hits were QQP label errors (really the same question).")
    return audit


def apply_audit(results: list[dict], rows: list[dict], audit: list[dict]) -> None:
    """Fill corrected_false_hit_rate and audited_n for verified and always settings on qqp and combined."""
    sims = np.array([rows[int(a["row_id"])]["sim"] for a in audit])
    verifier = np.array([rows[int(a["row_id"])]["verifier"] for a in audit])
    really_different = np.array([a["really_different"].strip() == "1" for a in audit])
    for r in results:
        if r["subset"] == "hard_neg" or r["rule"] == "cosine":
            continue
        inside = hit_mask(r["rule"], sims, verifier, r["tau"], r["p"])
        r["audited_n"] = int(inside.sum())
        if r["audited_n"] < MIN_AUDITED:
            continue
        share = really_different[inside].mean()
        qqp_false_hits = find(results, "qqp", r["rule"], r["tau"], r["p"])["false_hits"]
        hard_neg_false_hits = find(results, "hard_neg", r["rule"], r["tau"], r["p"])["false_hits"] if r["subset"] == "combined" else 0
        r["corrected_false_hit_rate"] = corrected_false_hit_rate(qqp_false_hits, share, hard_neg_false_hits, r["hits"])


def save_sweep(results: list[dict]) -> None:
    columns = ["subset", "rule", "tau", "p", "precision", "recall", "false_hit_rate", "hits", "false_hits",
               "fooled", "corrected_false_hit_rate", "audited_n"]
    with open(SWEEP, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in results:
            writer.writerow({k: "" if v is None else v for k, v in r.items()})


def find(results: list[dict], subset: str, rule: str, tau: float, p: float | None = None) -> dict:
    return next(r for r in results if r["subset"] == subset and r["rule"] == rule and r["tau"] == tau and r["p"] == p)


def describe(r: dict) -> str:
    setting = f"tau {r['tau']:.2f}" + (f", p {r['p']}" if r["p"] is not None else "")
    return (
        f"{r['rule']:8} {setting:16} precision {r['precision']:.4f}  recall {r['recall']:.4f}  "
        f"false hits {r['false_hit_rate']:.2%}  ({r['hits']} hits)"
        + (f"  fooled {r['fooled']:.2%} ({r['false_hits']} traps)" if r["fooled"] is not None else "")
        + (f"  corrected false hits {r['corrected_false_hit_rate']:.2%} (audited {r['audited_n']})"
           if r["corrected_false_hit_rate"] is not None else "")
    )


def print_summary(results: list[dict]) -> None:
    def show(title, rule, tau, p=None):
        print(f"\n{title}")
        for subset in SUBSETS:
            print(f"  {subset + ':':9} {describe(find(results, subset, rule, tau, p))}")

    show("Pure cosine at 0.98 (the founder's number):", "cosine", TAU_HIGH)
    show("Previous defaults (verified, tau_low 0.85, p_verify 0.8):", "verified", 0.85, 0.8)
    defaults = Settings(_env_file=None)
    show(f"Current defaults (verified, tau_low {defaults.tau_low}, p_verify {defaults.p_verify}):", "verified", defaults.tau_low, defaults.p_verify)

    for rule in ("cosine", "verified", "always"):
        # Settings that serve nothing have a 0% false-hit rate but are useless, so they are left out.
        combined = [r for r in results if r["subset"] == "combined" and r["rule"] == rule and r["hits"]]
        # Lowest raw false-hit rate; among ties, the highest recall.
        best = min(combined, key=lambda r: (r["false_hit_rate"], -r["recall"]))
        show(f"Lowest combined false-hit rate for {rule} (ties: highest recall):", rule, best["tau"], best["p"])


def plot(rows: list[dict], results: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")  # write files only; no window
    import matplotlib.pyplot as plt

    # 1. How much the similarities of same and different questions overlap.
    same = [r["sim"] for r in rows if r["label"] == 1]
    different = [r["sim"] for r in rows if r["label"] == 0]
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(min(same + different), 1.0, 60)
    ax.hist(different, bins=bins, alpha=0.6, density=True, label=f"different questions (label 0, n={len(different)})")
    ax.hist(same, bins=bins, alpha=0.6, density=True, label=f"same question (label 1, n={len(same)})")
    defaults = Settings(_env_file=None)
    ax.axvline(defaults.tau_low, color="black", linestyle=":", label=f"{defaults.tau_low} (tau_low)")
    ax.axvline(defaults.tau_high, color="black", linestyle="--", label=f"{defaults.tau_high} (tau_high)")
    ax.set_title("Same vs different questions: similarity overlap")
    ax.set_xlabel("cosine similarity (bge-small-en-v1.5)")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "threshold_hist.png", dpi=150)
    plt.close(fig)

    combined = [r for r in results if r["subset"] == "combined"]
    cosine = [r for r in combined if r["rule"] == "cosine"]

    # 2. False-hit rate as tau moves, for each rule.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([r["tau"] for r in cosine], [r["false_hit_rate"] for r in cosine], marker=".", label="cosine only")
    for p in PS:
        verified = [r for r in combined if r["rule"] == "verified" and r["p"] == p]
        ax.plot([r["tau"] for r in verified], [r["false_hit_rate"] for r in verified], marker=".", label=f"verified, p = {p}")
    for p in (0.8, 0.9):  # only two always lines, so the plot stays readable
        always = [r for r in combined if r["rule"] == "always" and r["p"] == p]
        ax.plot([r["tau"] for r in always], [r["false_hit_rate"] for r in always], linestyle="--", marker=".", label=f"always verify, p = {p}")
    ax.axhline(MAX_FALSE_HITS, color="red", linestyle="--", label="1% target")
    ax.set_title("False-hit rate vs threshold (combined)")
    ax.set_xlabel("tau (cosine threshold; for verified: start of the grey zone; for always: minimum sim)")
    ax.set_ylabel("false-hit rate (wrong answers / answers served)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "threshold_false_hits.png", dpi=150)
    plt.close(fig)

    # 3. Precision vs recall: what each rule gives up to stay precise.
    verified = [r for r in combined if r["rule"] == "verified" and r["p"] == 0.8]
    always = [r for r in combined if r["rule"] == "always" and r["p"] == 0.8]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([r["recall"] for r in cosine], [r["precision"] for r in cosine], marker=".", label="cosine only (tau 0.70-0.99)")
    ax.plot([r["recall"] for r in verified], [r["precision"] for r in verified], marker=".", label="verified, p = 0.8 (tau 0.70-0.97)")
    ax.plot([r["recall"] for r in always], [r["precision"] for r in always], linestyle="--", marker=".", label="always verify, p = 0.8 (tau 0.70-0.99)")
    ax.axhline(1 - MAX_FALSE_HITS, color="red", linestyle="--", label="99% precision (1% false hits)")
    ax.set_title("Precision vs recall (combined)")
    ax.set_xlabel("recall (true duplicates caught)")
    ax.set_ylabel("precision (answers served that were right)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "threshold_pr.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--qqp-n", type=int, default=5000, help="QQP validation pairs to sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recompute", action="store_true", help="score the pairs again even if the scores file exists")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if SCORES.exists() and not args.recompute:
        # Scoring takes minutes; the sweep and plots take a second.
        print(f"Loading scores from {SCORES.relative_to(REPO_ROOT)} (use --recompute to score again)")
        rows = load_scores()
    else:
        rows = load_pairs(args.qqp_n, args.seed)
        print(f"Scoring {len(rows)} pairs ({args.qqp_n} QQP + {len(rows) - args.qqp_n} hard negatives)...")
        compute_scores(rows)
        save_scores(rows)

    results = sweep(rows)
    write_audit(rows)
    audit = load_audit(rows)
    if audit is not None:
        apply_audit(results, rows, audit)
    save_sweep(results)
    print_summary(results)
    plot(rows, results)
    print(f"\nWrote {SWEEP.relative_to(REPO_ROOT)} and 3 plots in {RESULTS.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
