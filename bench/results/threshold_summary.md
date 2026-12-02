# Threshold study: tau_low and p_verify

Produced by `python bench/threshold_eval.py --qqp-n 5000 --seed 42`. Every number below comes from
`threshold_sweep.csv` or the script's printed output.

## 1. Question

What does a pure 0.98 cosine threshold buy, and what should `tau_low` and `p_verify` be?

## 2. Data

- **QQP:** 5,000 pairs sampled from the QQP validation split (seed 42). The sampled indices are in
  `threshold_qqp_indices.txt`.
- **Hard negatives:** 145 hand-reviewed customer-support pairs in `bench/datasets/hard_negatives.csv`.
  115 are different questions and 30 are paraphrases. Categories: word_swap 20, action_swap 21,
  negation 17, numbers_dates 18, direction_role 20, scope 19, paraphrase 30.
- **Models:** `BAAI/bge-small-en-v1.5` for similarity and `cross-encoder/quora-distilroberta-base`
  as the verifier, the same ones the gateway uses.

## 3. Definitions

- **Hit:** the cache would serve the stored answer for the pair.
- **False-hit rate:** wrong answers / answers served, i.e. label-0 hits / all hits.
- **Recall:** label-1 pairs served / all label-1 pairs.
- **Fooled** (hard negatives only): hard negatives served / 115.
- **Verified rule**, as the gateway applies it:
  - sim ≥ tau_high (0.98) → hit, without asking the verifier.
  - tau_low ≤ sim < tau_high → hit if verifier ≥ p_verify.
  - sim < tau_low → miss.

## 4. QQP label noise and the hand audit

Many QQP pairs labelled "different" are really the same question. That puts a floor under the raw
false-hit rate, whatever the thresholds.

**The audit sample:**
- The candidates are QQP label-0 pairs served by the loosest setting considered: verified or always
  verify at tau 0.70, p 0.5. There were 171. Every stricter verified setting's QQP false hits are a
  subset of these.
- 100 were sampled at random (seed 42) into `qqp_false_hit_audit.csv`.
- I labelled each one with the rule "would one cached answer be correct for both? if unsure, count
  it as a real error".
- **61 of the 100 were QQP label errors.**

**How the corrected rate is computed:** for each setting,

- *share* = audited rows inside that setting's QQP false hits that are really different / audited
  rows inside them.
- *corrected combined rate* = (QQP false hits × share + hard-negative false hits) / hits.
- *corrected qqp rate* is the same without the hard negatives.
- It is only reported when at least 20 audited rows fall inside the setting (`audited_n`).

## 5. Results

| setting | combined raw | combined corrected | qqp corrected | recall (combined) | hits (combined) | fooled |
|---|---|---|---|---|---|---|
| cosine 0.98 | 7.97% | — | — | 0.1204 | 251 | 3.48% (4) |
| verified 0.85 / 0.8 (old defaults) | 9.31% | 3.21% | 2.06% | 0.6853 | 1450 | 14.78% (17) |
| verified 0.85 / 0.9 | 7.84% | 2.20% | 1.17% | 0.6436 | 1340 | 12.17% (14) |
| **verified 0.87 / 0.9 (chosen)** | 7.55% | **1.70%** | 0.72% | 0.5873 | 1219 | 10.43% (12) |
| verified 0.80 / 0.9 | 7.57% | 2.49% | 1.60% | 0.7384 | 1533 | 12.17% (14) |
| verified 0.70 / 0.9 | 7.57% | 2.63% | 1.78% | 0.7764 | 1612 | 12.17% (14) |

- Cosine has no corrected rate: the audit only covers verified and always-verify settings.
- `audited_n` for the verified rows, top to bottom: 68, 53, 46, 59, 61.

**What pure 0.98 buys:** its raw false-hit rate (7.97%) is close to the verified settings'
(7.55%–9.31%), but its recall is only 0.1204.

## 6. Decision

- **Rule:** take the verified setting with the highest recall whose corrected combined false-hit
  rate is at most 2% (and `audited_n` ≥ 20).
- **Chosen:** `tau_low = 0.87` and `p_verify = 0.9`. `tau_high` stays 0.98 and the verifier stays on.
- **Why p 0.9:** at every tau in the sweep, p 0.9 has the lowest combined false-hit rate of
  p 0.5/0.7/0.8/0.9, both raw and corrected.
- **Why not a lower tau:** a lower tau sends more pairs to the verifier and adds false hits.
  At p 0.9, tau 0.85 / 0.80 / 0.70 reach 2.20% / 2.49% / 2.63% corrected, all above the 2% rule.

## 7. "Always verify" (verifier also above 0.98)

At 0.85 / 0.8, always verify:
- blocked 1 extra hard negative (fooled 17 → 16);
- lost 8 true duplicates (hits 1450 → 1438, recall 0.6853 → 0.6811).

It was not adopted.

## 8. Limitations

- **Small audit:** the corrected rates come from 40–70 audited rows, so each is uncertain by
  roughly ±1 percentage point.
- **Artificial mix:** the hard-negative share of the combined rate depends on mixing 145
  adversarial pairs with 5,000 QQP pairs, not on real traffic.
- **Verifier trained on Quora:** it was trained on Quora duplicates, so QQP results may be
  optimistic.
- **Direction/role and scope blind spot:** the verifier misses these changes. The chosen
  setting still serves 12 of the 115 hard negatives, 11 of them direction_role or scope.
  Three examples:
  - "How do I send money to a friend?" / "How do I receive money from a friend?" (direction_role)
  - "How do I give someone access to my account?" / "How do I request access to someone else's
    account?" (direction_role)
  - "How do I stop one recurring payment?" / "How do I stop all recurring payments?" (scope)
- **Above-0.98 traps:** four direction_role pairs score above 0.98, so they are served without
  the verifier, for example "convert dollars to euros" / "convert euros to dollars".
- **Not the real domain:** QQP is general questions. The real check is the Bitext replay in Task 11.

## 9. Plots

![Similarity histogram](threshold_hist.png)

How far same-question (label 1) and different-question (label 0) similarities overlap between
tau_low and tau_high.

![False-hit rate vs tau](threshold_false_hits.png)

Raw false-hit rate as tau moves. Cosine falls steeply, while the verified and always-verify lines
stay nearly flat, with p 0.9 lowest. These are raw rates, before the QQP label correction.

![Precision vs recall](threshold_pr.png)

Verified and always verify keep roughly constant precision as recall grows; cosine trades
precision for recall.
