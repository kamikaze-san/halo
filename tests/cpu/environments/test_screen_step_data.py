#!/usr/bin/env python
"""The ``screen_step`` dataset builder: the click-then-type merge, the scroll cap, and the score of blind answers."""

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


def history_row(row_id, kind, history, **params):
    built = row(row_id, kind, **params)
    return {**built, "prompt": f"Task: t\nSteps so far:\n{history}\nNext step JSON:"}


def test_a_click_and_the_typing_after_it_become_one_row():
    before = "1. goto(https://x.org) - open"
    after = f"{before}\n2. click() - focus the box\nwith a second line"
    done = f"{after}\n3. keyboard_type(shoes) - type"
    merged = builder.merge_click_then_type(
        [
            history_row("a:2", "click", before, x=5, y=5),
            history_row("a:3", "keyboard_type", after, text="shoes"),
            history_row("a:4", "keyboard_press", done, key="Enter"),
            history_row("b:7", "keyboard_type", "6. click() - alone", text="hats"),
        ]
    )
    assert [r["id"] for r in merged] == ["a:2", "a:4", "b:7"]
    typed, press, alone = merged
    answer = json.loads(typed["answer"])
    assert typed["action_type"] == "keyboard_type" and answer["params"] == {"text": "shoes"}
    assert answer["bbox"] == [0, 0, 10, 10] and "click" not in typed["prompt"]
    assert press["prompt"] == f"Task: t\nSteps so far:\n{before}\n3. keyboard_type(shoes) - type\nNext step JSON:"
    assert json.loads(alone["answer"])["bbox"] is None and "6. click()" in alone["prompt"]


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
