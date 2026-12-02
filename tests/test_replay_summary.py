"""Tests for bench/replay_summary.py on a 10-row fixture CSV whose expected numbers are worked out by hand."""

import csv
import json

import pytest

from bench.replay_summary import compare, main, plot_rolling, summarize

COLUMNS = ["i", "text", "intent", "status", "x_cache", "bypass_reason", "similarity", "verifier",
           "matched_prompt", "matched_intent", "latency_ms", "completion_tokens", "finish_reason"]


def row(i, text, intent, x_cache, latency, tokens, matched="", matched_intent="", reason="", finish="stop"):
    return {"i": i, "text": text, "intent": intent, "status": 200, "x_cache": x_cache, "bypass_reason": reason,
            "similarity": "", "verifier": "", "matched_prompt": matched, "matched_intent": matched_intent,
            "latency_ms": latency, "completion_tokens": tokens, "finish_reason": finish}


ROWS = [
    row(0, "q a", "A", "MISS", 1000, 50),
    row(1, "q b", "B", "MISS", 2000, 100),
    row(2, "q c", "C", "MISS", 3000, 150, finish="length"),  # truncated: never stored
    row(3, "q d", "D", "MISS", 4000, 200),
    row(4, "q a", "A", "HIT-EXACT", 10, 50, matched="q a", matched_intent="A"),
    row(5, "q b2", "B", "HIT-SEMANTIC", 20, 100, matched="q b", matched_intent="B"),
    row(6, "q c2", "X", "HIT-SEMANTIC", 40, 150, matched="q c", matched_intent="C"),  # wrong intent
    row(7, "q d2", "D", "HIT-VERIFIED", 30, 200, matched="q zz", matched_intent="D"),  # no MISS row has "q zz"
    row(8, "order 123", "A", "BYPASS", 500, 20, reason="identifier"),
    row(9, "hot", "A", "BYPASS", 700, 30, reason="temperature"),
]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def summary(tmp_path):
    path = tmp_path / "r.csv"
    write_csv(path, ROWS)
    return summarize(path)


def test_counts_and_rates(summary):
    # MISS 4 (rows 0-3), HIT-EXACT 1, HIT-SEMANTIC 2, HIT-VERIFIED 1, BYPASS 2.
    assert summary["counts"] == {"MISS": 4, "HIT-EXACT": 1, "HIT-SEMANTIC": 2, "HIT-VERIFIED": 1, "BYPASS": 2}
    # hits = 1+2+1 = 4; hit_rate = 4 / (4 hits + 4 MISS) = 0.5; bypass_rate = 2 / 10 = 0.2
    assert summary["hit_rate"] == 0.5
    assert summary["bypass_rate"] == 0.2
    assert summary["bypass_reasons"] == {"identifier": 1, "temperature": 1}


def test_latency_percentiles(summary):
    lat = summary["latency_ms"]
    # MISS [1000,2000,3000,4000]: p50 = 2500; p95 = position 0.95*3 = 2.85 -> 3000 + 0.85*1000 = 3850
    assert lat["MISS"] == {"p50": 2500, "p95": 3850}
    # HIT-SEMANTIC [20,40]: p50 = 30; p95 = 20 + 0.95*20 = 39
    assert lat["HIT-SEMANTIC"] == {"p50": 30, "p95": 39}
    # One-row groups: p50 = p95 = the value
    assert lat["HIT-EXACT"] == {"p50": 10, "p95": 10}
    assert lat["HIT-VERIFIED"] == {"p50": 30, "p95": 30}
    # BYPASS [500,700]: p50 = 600; p95 = 500 + 0.95*200 = 690
    assert lat["BYPASS"] == {"p50": 600, "p95": 690}


def test_tokens(summary):
    # generated (MISS+BYPASS) = 50+100+150+200 + 20+30 = 550; avoided (hits) = 50+100+150+200 = 500
    assert summary["tokens_generated"] == 550
    assert summary["tokens_avoided"] == 500


def test_gpu_seconds(summary):
    # generated = (1000+2000+3000+4000 + 500+700) / 1000 = 11.2
    assert summary["gpu_seconds_generated"] == pytest.approx(11.2)
    # avoided: row4 -> MISS "q a" 1000; row5 -> "q b" 2000; row6 -> "q c" 3000; row7 "q zz" not found, skipped
    # = 6000 / 1000 = 6.0, with 1 hit skipped
    assert summary["gpu_seconds_avoided"] == pytest.approx(6.0)
    assert summary["gpu_hits_skipped"] == 1


def test_intent_mismatch_rate(summary):
    rate = summary["intent_mismatch_rate"]
    # only row 6 (X vs C) mismatches. EXACT 0/1, SEMANTIC 1/2, VERIFIED 0/1, overall 1/4
    assert rate == {"HIT-EXACT": 0.0, "HIT-SEMANTIC": 0.5, "HIT-VERIFIED": 0.0, "overall": 0.25}


def test_truncated(summary):
    assert summary["truncated"] == 1  # row 2


def test_direct_mode_counts_every_row_as_generated(tmp_path):
    # Direct mode: x_cache is empty. 2 rows, 1000 ms / 10 tokens and 3000 ms / 30 tokens.
    path = tmp_path / "d.csv"
    write_csv(path, [row(0, "a", "A", "", 1000, 10), row(1, "b", "B", "", 3000, 30)])
    s = summarize(path)
    assert s["counts"] == {"DIRECT": 2}
    assert s["hit_rate"] == 0.0
    assert s["latency_ms"]["DIRECT"] == {"p50": 2000, "p95": 2900}  # 1000 + 0.95*2000 = 2900
    assert s["tokens_generated"] == 40
    assert s["gpu_seconds_generated"] == pytest.approx(4.0)


def test_failed_request_is_counted_apart(tmp_path):
    bad = row(1, "b", "B", "", 5, 0)
    bad["status"] = "error: timeout"
    path = tmp_path / "f.csv"
    write_csv(path, [row(0, "a", "A", "MISS", 1000, 10), bad])
    s = summarize(path)
    assert s["errors"] == 1
    assert s["counts"] == {"MISS": 1}


def test_plot_and_cli(tmp_path, monkeypatch):
    path = tmp_path / "r.csv"
    write_csv(path, ROWS)
    png = tmp_path / "p.png"
    plot_rolling([path], ["tuned"], png, window=3)
    assert png.stat().st_size > 0
    monkeypatch.setattr("sys.argv", ["replay_summary.py", str(path)])
    main()
    saved = json.loads((tmp_path / "r.csv.summary.json").read_text())
    assert saved["hit_rate"] == 0.5


# --- compare(): ROWS above as the gateway run, plus a 2-row direct run ---
DIRECT_ROWS = [row(0, "a", "A", "", 1000, 10), row(1, "b", "B", "", 3000, 30)]


@pytest.fixture
def table(tmp_path):
    write_csv(tmp_path / "direct.csv", DIRECT_ROWS)
    write_csv(tmp_path / "tuned.csv", ROWS)
    return compare([tmp_path / "direct.csv", tmp_path / "tuned.csv"], ["direct", "tuned"])


def test_compare_header_and_counts(table):
    assert "| metric | direct | tuned |" in table
    assert "| requests | 2 | 10 |" in table
    # tuned: 4 hits / (4 hits + 4 MISS) = 50.0%; 2 BYPASS / 10 = 20.0%
    assert "| hit rate | 0.0% | 50.0% |" in table
    assert "| bypass rate | 0.0% | 20.0% |" in table
    assert "| hits (exact / semantic / verified) | 0 / 0 / 0 | 1 / 2 / 1 |" in table


def test_compare_latency(table):
    # tuned hits [10, 20, 30, 40]: p50 = 25; p95 = position 2.85 -> 30 + 0.85*10 = 38.5, shown as 38
    # (format rounds a half to the even neighbour). direct has no hits.
    assert "| hit latency p50 / p95 (ms) | - | 25 / 38 |" in table
    # misses: direct = all requests [1000, 3000] -> 2000 / 2900; tuned MISS -> 2500 / 3850
    assert "| miss latency p50 / p95 (ms) | 2000 / 2900 | 2500 / 3850 |" in table


def test_compare_tokens_gpu_mismatch_truncated(table):
    # Same numbers as the summarize tests: tuned 550 / 500 tokens, 11.2 / 6.0 s; direct 40 tokens, 4.0 s
    assert "| tokens generated | 40 | 550 |" in table
    assert "| tokens avoided | 0 | 500 |" in table
    assert "| GPU-seconds generated | 4.0 | 11.2 |" in table
    assert "| GPU-seconds avoided | 0.0 | 6.0 |" in table
    # tuned: 1 of 4 hits has another intent = 25.0%; direct has no hits
    assert "| intent-mismatch rate | - | 25.0% |" in table
    assert "| truncated | 0 | 1 |" in table


def test_compare_miss_overhead_line(table):
    # tuned MISS p50 2500 - direct p50 2000 = +500 ms
    assert "Median miss overhead vs direct: tuned +500 ms" in table


def test_compare_cli(tmp_path, monkeypatch, capsys):
    write_csv(tmp_path / "direct.csv", DIRECT_ROWS)
    write_csv(tmp_path / "tuned.csv", ROWS)
    out = tmp_path / "cmp.md"
    argv = ["replay_summary.py", "--compare", str(tmp_path / "direct.csv"), str(tmp_path / "tuned.csv"),
            "--labels", "direct", "tuned", "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    main()
    assert "| hit rate | 0.0% | 50.0% |" in capsys.readouterr().out
    assert "| hit rate | 0.0% | 50.0% |" in out.read_text()


def test_plot_cli(tmp_path, monkeypatch):
    write_csv(tmp_path / "tuned.csv", ROWS)
    png = tmp_path / "roll.png"
    monkeypatch.setattr("sys.argv", ["replay_summary.py", "--plot", str(tmp_path / "tuned.csv"),
                                     "--labels", "tuned", "--out", str(png)])
    main()
    assert png.stat().st_size > 0
