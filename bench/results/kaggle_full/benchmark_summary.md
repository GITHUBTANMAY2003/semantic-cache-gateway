# Kaggle benchmark summary (Task 11)

Raw files: `results/` (replay CSVs, `.summary.json`, `.stats.json`, `full_comparison.md`, `hand_check_sample.csv`, `full_rolling.png`) and `logs/`.

## 1. Setup

- Kaggle, Tesla T4. vLLM 0.34.0 serving `Qwen/Qwen2.5-1.5B-Instruct` (`--dtype half`, prefix caching off so the three runs are comparable).
- Gateway with the `BAAI/bge-small-en-v1.5` embedder and the cross-encoder verifier on CPU. `CACHE_BACKEND=memory`: Redis Stack wasn't installable on Kaggle's Ubuntu 24.04; Redis was validated locally with the same contract tests.
- Workload: 2,500 Bitext customer-support questions (seed 42, 27 intents, placeholders filled with random values), replayed sequentially from a cold cache, temperature 0, `max_tokens` 256, one fixed system prompt.
- Three runs: direct to vLLM; gateway pure 0.98 (verifier off); gateway tuned (verifier on, tau_low 0.87, p_verify 0.9).
- Total runtime: 1h 51m 45s.

## 2. Results

| metric | direct | pure 0.98 | tuned |
|---|---|---|---|
| requests | 2500 | 2500 | 2500 |
| hit rate | 0.0% | 8.2% | 45.0% |
| bypass rate | 0.0% | 14.7% | 14.7% |
| hits (exact / semantic / verified) | 0 / 0 / 0 | 12 / 163 / 0 | 7 / 90 / 862 |
| hit latency p50 / p95 (ms) | - | 34 / 43 | 69 / 82 |
| miss latency p50 / p95 (ms) | 865 / 1656 | 851 / 1655 | 877 / 1675 |
| tokens generated | 118222 | 109479 | 73221 |
| tokens avoided | 0 | 8904 | 45689 |
| GPU-seconds generated | 2321.2 | 2156.3 | 1461.5 |
| GPU-seconds avoided | 0.0 | 175.2 | 919.2 |
| intent-mismatch rate | - | 0.0% | 3.9% |
| truncated | 1 | 1 | 0 |

Median miss overhead vs direct: pure 0.98 -14 ms, tuned +12 ms

- The tuned gateway served 45.0% of cacheable requests from the cache, against 8.2% for pure 0.98; 862 of its 959 hits came from the verifier's grey zone.
- Compared with direct, the tuned run generated 38.1% fewer tokens and used 37.0% fewer GPU-seconds (pure 0.98: 7.4% and 7.1%).
- A tuned hit took 69 ms at p50 against 877 ms for a miss; all 368 bypasses (14.7%) were the identifier rule.
- The miss overhead (-14 ms and +12 ms at p50) is within run-to-run noise.

GPU-seconds avoided here uses the client-side latency of the original MISS row; the gateway's own `/stats` estimate (`gpu_seconds_saved`, from upstream time only) is 866.55 s for the tuned run.

## 3. Correctness

| measure | tuned run |
|---|---|
| intent-mismatch rate (all 959 hits) | 3.9% |
| hand-check false-hit rate (200 sampled hits) | 4.0% (8 / 200), 95% interval 1.3% to 6.7% |
| **final false-hit rate (the stricter)** | **4.0%** |

Hand-check by type: HIT-EXACT 0 of 1, HIT-SEMANTIC 0 of 20, HIT-VERIFIED 8 of 179 (4.5%). Interval: normal approximation, 0.04 ± 1.96·sqrt(0.04·0.96/200).

Provenance: labels were written by Claude (an LLM judge) and reviewed by me; I checked all 8 rows marked wrong and agreed with each.

The 8 wrong hits (all HIT-VERIFIED):

| text | matched_prompt |
|---|---|
| can you help me create a premium account? | i need assistance changing to the premium account |
| edit business account | change to business account |
| i want assistance to removce the premium account | i need assistance changing to the premium account |
| could you help me check my invoices from Anna? | I need to see the invoices from Maria, can you help me? |
| i weant help using the student account | need assistance with opening my student account |
| could ya help me to use the standard account | I need help to open a standard account |
| can I open a basic account for my daughter? | opening new student account for daughter |
| I don't know what I need to do to switch to the pro account | I want assistance to open a different damn pro account |

Common pattern: a different account action (create / switch / edit / remove / use), a different account type, or a different person's name.

## 4. Rolling hit rate

![Rolling hit rate, pure 0.98 vs tuned](results/full_rolling.png)

The tuned run climbs from about 20% to about 50% over the first ~900 cacheable requests as the cache fills, then stays around 50%; pure 0.98 stays below about 18% throughout.

## 5. Near misses (tuned run)

MISS rows by what the cache lookup found, from the `X-Cache-Similarity` / `X-Cache-Verifier` debug headers:

| MISS rows | count | share |
|---|---|---|
| no stored neighbour (first request) | 1 | 0.1% |
| similarity < 0.87 (tau_low) | 418 | 35.6% |
| grey zone (0.87 ≤ similarity < 0.98), verifier < 0.9 | 754 | 64.3% |
| total | 1173 | 100% |

One row's similarity is recorded as 0.8700 but the verifier was not called, so its unrounded value was just below 0.87; it is counted under < 0.87.

Most misses (754, 64.3%) were close calls: a stored neighbour in the grey zone that the verifier rejected (median verifier score of those rows: 0.24). The other 418 were questions with no close neighbour. The matched candidate isn't recorded on misses (the gateway sends `X-Cache-Matched-Prompt` only on hits), so we can't tell how many of these rejections were right. Eight examples (highest similarity):

| text | matched candidate | similarity | verifier |
|---|---|---|---|
| wherer to restore the pwd of my user profile | not recorded | 0.9796 | 0.8638 |
| help me to see in what cases can i request a reimbursement | not recorded | 0.9795 | 0.8990 |
| can i check the withdrawal penalty | not recorded | 0.9794 | 0.2664 |
| need to modify the user info help me | not recorded | 0.9791 | 0.8268 |
| could you help me notify of problems with a sign-up? | not recorded | 0.9781 | 0.2162 |
| help me demand a compensation of money | not recorded | 0.9780 | 0.8417 |
| I need to inform of an error with registrations | not recorded | 0.9779 | 0.8815 |
| I can't report errors with signup | not recorded | 0.9777 | 0.2112 |

Results that needed the debug headers (`DEBUG_HEADERS=true`):

- `X-Cache-Matched-Prompt`: the intent-mismatch check, GPU-seconds avoided, and the hand-check sample.
- `X-Cache-Bypass-Reason`: the bypass breakdown (368 identifier).
- `X-Cache-Similarity` / `X-Cache-Verifier` on misses: this near-miss table.

Conclusion: keep `debug_headers` as an off-by-default setting for benchmarks.

## 6. Caveats

- Bitext is synthetic (template rewordings), so its repetition rate is likely higher than real traffic and the absolute hit rate is optimistic; the comparison between modes carries over.
- In-memory store instead of Redis on Kaggle.
- Prefix caching was off. In production it would also speed up misses; the two caches are complementary.
- Single run, sequential, one GPU.
- The hand-check is one sample of 200 from the tuned run's hits.
- Person names are not treated as identifiers by the skip rules, and the verifier still misses action and account-type changes (the main source of the 4.0%).

## 7. Why sequential replay

Requests were sent one at a time because concurrent requests would share the GPU: per-request latency and GPU-seconds would blur, and savings couldn't be attributed to individual requests.
