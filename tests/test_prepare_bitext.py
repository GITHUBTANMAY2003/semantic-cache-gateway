"""Tests for the placeholder filler in bench/prepare_bitext.py. Fast: no dataset download."""

import random
import re

from bench.prepare_bitext import fill_placeholders


def test_order_number_is_filled_with_a_code():
    out = fill_placeholders("Where is my order {{Order Number}}?", random.Random(1))
    assert "{{" not in out
    assert re.search(r"order (ORD-)?\d{5}\?$", out)


def test_two_placeholders_are_both_filled():
    out = fill_placeholders("Hi, I am {{Person Name}} and want to cancel {{Order Number}}", random.Random(1))
    assert "{{" not in out and "}}" not in out
    assert out.startswith("Hi, I am ") and " and want to cancel " in out


def test_text_without_placeholders_is_unchanged():
    assert fill_placeholders("How do I reset my password?", random.Random(1)) == "How do I reset my password?"


def test_same_seed_gives_same_result():
    text = "Order {{Order Number}} for {{Person Name}}"
    assert fill_placeholders(text, random.Random(7)) == fill_placeholders(text, random.Random(7))
