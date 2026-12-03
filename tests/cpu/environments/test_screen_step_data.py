#!/usr/bin/env python
"""The ``screen_step`` dataset builder: the scroll cap, and the score of answers that ignore the screenshot."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "competition" / "data" / "build_screen_steps.py"
SPEC = importlib.util.spec_from_file_location("build_screen_steps", SCRIPT)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def row(row_id, kind, **params):
    answer = {"name": kind, "params": params, "bbox": [0, 0, 10, 10] if kind == "click" else None}
    return {"id": row_id, "action_type": kind, "answer": json.dumps({**answer, "width": 100, "height": 100})}


ROWS = (
    [row(f"d{i}", "scroll", delta_y=100) for i in range(8)]
    + [row(f"u{i}", "scroll", delta_y=-100) for i in range(3)]
    + [row("c", "click", x=5, y=5), row("k", "keyboard_press", key="Enter")]
)


def test_the_cap_holds_per_direction_and_leaves_the_other_rows():
    kept = [r["id"] for r in builder.cap_scrolls(ROWS, 2)]
    assert sum(i.startswith("d") for i in kept) == 2 and sum(i.startswith("u") for i in kept) == 2
    assert {"c", "k"} <= set(kept)


def test_the_kept_scrolls_do_not_depend_on_the_order_of_the_states():
    assert {r["id"] for r in builder.cap_scrolls(ROWS, 2)} == {r["id"] for r in builder.cap_scrolls(ROWS[::-1], 2)}


def test_blind_answers_are_scored_with_the_environments_grader():
    scores = builder.blind_scores(ROWS)
    assert scores["scroll down"] == pytest.approx(8 / 13)
    assert scores["scroll up"] == pytest.approx(3 / 13)
    assert scores["keyboard_press Enter"] == pytest.approx(1 / 13)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
