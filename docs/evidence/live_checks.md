# Live checks

Manual end-to-end checks on a MacBook Air M1 (8 GB), Ollama `qwen2.5:1.5b`,
Redis Stack in Docker, bge-small-en-v1.5 embedder. Single runs, not a benchmark.

## 1. Exact cache (Task 4)

| Request | X-Cache | Time (curl, end to end) |
|---|---|---|
| "How do I reset my password?" | MISS | 5.371 s |
| same again | HIT-EXACT | 0.025 s |

## 2. Similarity alone can't separate right from wrong (Task 6, τ_high = 0.85, no verifier)

| Request (after "How do I reset my password?") | Similarity | X-Cache | Correct? |
|---|---|---|---|
| "how can i reset my password" | 0.9789 | HIT-SEMANTIC | yes |
| "How do I reset my username?" | 0.8634 | HIT-SEMANTIC | **no: served the password answer** |

The real paraphrase (0.9789) is below the founder's 0.98, so pure 0.98 would miss it.
The look-alike (0.8634) is above 0.85, so a lower threshold serves a wrong answer.
No single cosine threshold separates the two.

## 3. Cross-encoder verifier fixes it (Task 9, default settings: τ_high 0.98, τ_low 0.85, p_verify 0.8)

| Request | Similarity | Verifier | X-Cache | Correct? |
|---|---|---|---|---|
| "How do I reset my password?" | n/a | n/a | MISS | n/a |
| "how can i reset my password" | 0.9789 | 0.9944 | HIT-VERIFIED | yes |
| "How do I reset my username?" | 0.8634 | 0.0217 | MISS | yes |

Same similarities as check 2. The cross-encoder reads both questions together and
separates them sharply (0.99 vs 0.02), so the paraphrase is served and the look-alike is not.

## 4. Fail-open (Task 8)

With the gateway running, `docker compose stop redis` → the next request was still
answered by the LLM with `X-Cache: BYPASS` (error logged). After
`docker compose start redis`, caching resumed without restarting the gateway.

Stats from that session: 1 BYPASS, 2 HIT-EXACT, 2 MISS → hit rate 0.5
(bypass excluded), 326 tokens and 8.46 s of LLM time saved.

## 5. Kaggle smoke test (Task 11B): vLLM 0.34.0 on a T4, CACHE_BACKEND=memory

- GPU: Tesla T4 (compute capability 7.5). vLLM ready after 151 s, gateway after 30 s.
- Direct to vLLM: 200, 86 completion tokens.
- Gateway: 1st request MISS, same request HIT-EXACT, paraphrase HIT-SEMANTIC (similarity 0.9935).
- Timing trial (Bitext stream): direct p50 749 ms (30 requests);
  gateway (60 requests, cold cache): MISS p50 816 ms, HIT-VERIFIED p50 67 ms,
  6 verified hits with 0 intent mismatches, 9 bypassed (all identifiers).
- Projected: ~34 min (direct) / ~36 min (gateway) for 2,500 requests.
- Redis Stack's apt package is unavailable for Ubuntu 24.04 on Kaggle, so the
  in-memory store was used; Redis was validated locally with the same contract tests.
- Note: the draft session's output files were lost when the session was stopped
  (draft-session files are temporary); the numbers above were copied from the cell outputs.
