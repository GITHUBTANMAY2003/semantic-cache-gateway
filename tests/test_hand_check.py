"""Tests for bench/hand_check.py: sampling hits for hand labelling, and scoring the labels."""

import csv

import pytest
from test_replay_summary import ROWS, write_csv

from bench.hand_check import COLUMNS, make_sample, score


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_labels(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_sample_keeps_all_hits_when_fewer_than_n(tmp_path):
    write_csv(tmp_path / "run.csv", ROWS)
    make_sample(tmp_path / "run.csv", tmp_path / "s.csv", n=200)
    rows = read(tmp_path / "s.csv")
    # ROWS has 4 hits: i = 4 (exact), 5, 6 (semantic), 7 (verified)
    assert [r["i"] for r in rows] == ["4", "5", "6", "7"]
    assert list(rows[0].keys()) == COLUMNS
    assert all(r["wrong_for_user"] == "" for r in rows)
    assert rows[2]["matched_prompt"] == "q c" and rows[2]["matched_intent"] == "C"


def test_sample_takes_n_hits_with_seed(tmp_path):
    write_csv(tmp_path / "run.csv", ROWS)
    make_sample(tmp_path / "run.csv", tmp_path / "a.csv", n=2, seed=1)
    make_sample(tmp_path / "run.csv", tmp_path / "b.csv", n=2, seed=1)
    a = read(tmp_path / "a.csv")
    assert len(a) == 2
    assert {r["x_cache"] for r in a} <= {"HIT-EXACT", "HIT-SEMANTIC", "HIT-VERIFIED"}
    assert a == read(tmp_path / "b.csv")


def test_sample_never_overwrites(tmp_path):
    write_csv(tmp_path / "run.csv", ROWS)
    (tmp_path / "s.csv").write_text("my labels")
    with pytest.raises(FileExistsError):
        make_sample(tmp_path / "run.csv", tmp_path / "s.csv")
    assert (tmp_path / "s.csv").read_text() == "my labels"


def label(i, x_cache, wrong):
    return {"i": i, "x_cache": x_cache, "wrong_for_user": wrong}


def test_score_rates(tmp_path):
    # SEMANTIC: 1 wrong of 2 = 0.5; VERIFIED: 1 of 1 = 1.0; EXACT: 0 of 1 = 0.0; overall 2 of 4 = 0.5
    path = tmp_path / "s.csv"
    write_labels(path, [label(1, "HIT-SEMANTIC", "1"), label(2, "HIT-SEMANTIC", "0"),
                        label(3, "HIT-VERIFIED", "1"), label(4, "HIT-EXACT", "0")])
    assert score(path) == {
        "rows": 4,
        "hand_false_hit_rate": {"HIT-EXACT": 0.0, "HIT-SEMANTIC": 0.5, "HIT-VERIFIED": 1.0, "overall": 0.5},
    }


def test_score_reports_unlabelled(tmp_path):
    path = tmp_path / "s.csv"
    write_labels(path, [label(1, "HIT-SEMANTIC", "1"), label(2, "HIT-SEMANTIC", ""), label(3, "HIT-EXACT", "x")])
    assert score(path) == {"rows": 3, "unlabelled": 2}
