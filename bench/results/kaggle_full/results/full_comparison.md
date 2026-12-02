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
