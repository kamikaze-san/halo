#!/usr/bin/env python
"""``screen_step``: the screenshot reaches the engine once, and the one action is graded against the human's."""

import base64
import io
import json

import pytest
from PIL import Image

from halo.environments.episodes.messages import message_images, message_text
from halo.environments.tasks.screen_step import (
    SCREENSHOT_KEY,
    ScreenStepEnvironment,
    load_expected,
    parse_action,
    score_action,
)


def shot():
    b = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(b, "JPEG")
    return base64.b64encode(b.getvalue()).decode()


CLICK = {"name": "click", "params": {"x": 30, "y": 30}, "bbox": [20, 20, 40, 20], "width": 200, "height": 100}


def reply(**action):
    return json.dumps({"thought": "t", "action": action})


def play(answer, text, env=None, **ctx):
    env = env or ScreenStepEnvironment()
    ids, [first] = env.reset(["Task: x\nNext step JSON:"], [{SCREENSHOT_KEY: shot(), "answer": json.dumps(answer)}])
    [step] = env.step(ids, [text], [ctx] if ctx else None)
    return first, step


def test_the_first_observation_carries_the_text_and_the_screenshot_once():
    first, _ = play(CLICK, reply(name="click", point=[300, 150]))
    system, user = first.observation
    assert system["role"] == "system" and message_text(user["content"]).startswith("Task: x")
    assert [im.size for im in message_images(user["content"])] == [(200, 100)]


def test_one_turn_ends_the_episode_and_a_click_inside_the_box_scores():
    # [y, x] = [300, 150] on the 0-1000 grid is pixel (30, 30)
    _, step = play(CLICK, reply(name="click", point=[300, 150]))
    assert step.done and not step.truncated and step.trajectory.total_reward == 1.0
    assert "answer" not in step.trajectory.info["context"] and SCREENSHOT_KEY not in step.trajectory.info["context"]


def test_the_point_order_is_y_then_x():
    assert play(CLICK, reply(name="click", point=[150, 300]))[1].trajectory.total_reward == 0.0


@pytest.mark.parametrize("tolerance,reward", [(0, 0.0), (20, 1.0)])
def test_tolerance_widens_the_box(tolerance, reward):
    env = ScreenStepEnvironment(click_tolerance_px=tolerance)
    assert (
        play(CLICK, reply(name="click", point=[300, 350]), env)[1].trajectory.total_reward == reward
    )  # pixel x 70, box ends at 60


@pytest.mark.parametrize(
    "text",
    [
        "no json here",
        '{"action": 3}',
        reply(name="scroll", direction="down"),
        reply(name="click", point=["a", 1]),
        reply(name="click"),
    ],
)
def test_an_unusable_or_other_action_scores_zero(text):
    assert play(CLICK, text)[1].trajectory.total_reward == 0.0


def test_scroll_goto_key_and_text():
    s = load_expected({"name": "scroll_at", "params": {"delta_y": 400}})
    assert (
        score_action({"name": "scroll", "direction": "down"}, s) == 1.0
        and score_action({"name": "scroll", "direction": "up"}, s) == 0.0
    )
    g = load_expected({"name": "goto", "params": {"url": "https://www.example.org/a"}})
    assert (
        score_action({"name": "goto", "url": "example.org/b?x=1"}, g) == 1.0
        and score_action({"name": "goto", "url": "https://example.com"}, g) == 0.0
    )
    k = load_expected({"name": "keyboard_press", "params": {"key": "Enter"}})
    assert score_action({"name": "keyboard_press", "key": "enter"}, k, text_match="f1") == 1.0
    t = load_expected({"name": "keyboard_type", "params": {"text": "red running shoes"}})
    assert score_action({"name": "keyboard_type", "text": "running shoes"}, t) == 0.0
    assert score_action({"name": "keyboard_type", "text": "running shoes"}, t, text_match="f1") == pytest.approx(0.8)
    m = load_expected({"name": "send_msg_to_user", "params": {"msg": "[ANSWER] 42 dollars"}})
    assert (
        score_action({"name": "send_msg_to_user", "text": "[ANSWER] seven"}, m) == 0.0
    )  # sending any message is not enough


TYPE_AT = {
    "name": "keyboard_type",
    "params": {"text": "red shoes"},
    "bbox": [20, 20, 40, 20],
    "width": 200,
    "height": 100,
}


def test_typing_into_an_unfocused_field_needs_the_point_and_the_text():
    expected = load_expected(TYPE_AT)
    good = {"name": "keyboard_type", "point": [300, 150], "text": "red shoes"}
    assert score_action(good, expected) == 1.0
    assert score_action({**good, "point": [150, 300]}, expected) == 0.0
    assert score_action({"name": "keyboard_type", "text": "red shoes"}, expected) == 0.0
    assert score_action({**good, "text": "shoes"}, expected) == 0.0
    assert score_action({**good, "text": "shoes"}, expected, text_match="f1") == pytest.approx(2 / 3)
    near = {**good, "point": [300, 350]}  # pixel x 70, box ends at 60
    assert score_action(near, expected) == 0.0 and score_action(near, expected, click_tolerance_px=20) == 1.0
    assert score_action({"name": "click", "point": [300, 150]}, expected) == 0.0


def test_typing_into_a_focused_field_ignores_a_point():
    expected = load_expected({"name": "keyboard_type", "params": {"text": "red shoes"}, "bbox": None})
    assert score_action({"name": "keyboard_type", "point": [999, 999], "text": "red shoes"}, expected) == 1.0


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "click", "params": {}, "bbox": None, "width": 1, "height": 1},
        {"name": "scroll", "params": {"delta_y": 0}},
        {"name": "send_msg_to_user", "params": {"msg": "[EXIT]"}},
        {"name": "drag", "params": {}},
        {"name": "keyboard_type", "params": {"text": "a"}, "bbox": [1, 1, 0, 1], "width": 10, "height": 10},
    ],
)
def test_an_ungradable_row_raises_at_reset(bad):
    with pytest.raises(ValueError):
        ScreenStepEnvironment().reset(["p"], [{SCREENSHOT_KEY: shot(), "answer": json.dumps(bad)}])


def test_a_row_without_a_screenshot_raises():
    with pytest.raises(ValueError, match=SCREENSHOT_KEY):
        ScreenStepEnvironment().reset(["p"], [{"answer": json.dumps(CLICK)}])


@pytest.mark.parametrize("text,ctx", [("", {}), ('{"thought": "cut', {"finish_reason": "length"})])
def test_an_empty_or_cut_turn_ends_truncated_with_zero(text, ctx):
    _, step = play(CLICK, text, **ctx)
    assert (
        step.done
        and step.truncated
        and step.trajectory.total_reward == 0.0
        and step.trajectory.messages[-1].untrainable
    )


def test_trailing_comma_is_forgiven():
    assert parse_action('{"action": {"name": "scroll", "direction": "down",},}') == {
        "name": "scroll",
        "direction": "down",
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# Distance 2 here; the small box on top of the wide one leads closer, the wide one leads away.
PROGRESS = {
    "name": "progress",
    "params": {
        "distance": 2,
        "scroll": {"down": 1, "up": 2},
        "boxes": [{"bbox": [0, 0, 100, 50], "distance": 3}, {"bbox": [20, 20, 40, 20], "distance": 1}],
    },
    "width": 200,
    "height": 100,
}


@pytest.mark.parametrize(
    "action,reward",
    [
        ({"name": "click", "point": [300, 150]}, 1.0),  # pixel (30, 30): both boxes, the smaller one decides
        ({"name": "click", "point": [100, 50]}, 0.0),  # the wide box alone leads away
        ({"name": "click", "point": [150, 300]}, 0.0),  # x and y swapped: pixel (60, 15), the wide box
        ({"name": "click", "point": [900, 900]}, 0.0),  # no link there
        ({"name": "click"}, 0.0),
        ({"name": "scroll", "direction": "down"}, 1.0),
        ({"name": "scroll", "direction": "up"}, 0.0),
        ({"name": "scroll", "direction": "left"}, 0.0),
        ({"name": "keyboard_type", "point": [300, 150], "text": "x"}, 0.0),
    ],
)
def test_a_progress_row_scores_any_action_that_gets_closer(action, reward):
    _, step = play(PROGRESS, reply(**action), env=ScreenStepEnvironment(click_tolerance_px=500))
    assert step.trajectory.total_reward == reward


def test_a_progress_row_no_action_can_earn_is_refused():
    params = {**PROGRESS["params"], "scroll": {"down": 2, "up": 3}, "boxes": [{"bbox": [0, 0, 10, 10], "distance": 2}]}
    with pytest.raises(ValueError, match="gets closer"):
        load_expected({**PROGRESS, "params": params})


@pytest.mark.parametrize("tail", ["}", "}}", " trailing words", '\n{"thought": "again", "action": {"name": "scroll"}}'])
def test_text_after_a_finished_reply_does_not_void_it(tail):
    reply = '{"thought": "done", "action": {"name": "send_msg_to_user", "text": "a } in the text"}}'
    assert parse_action(reply + tail) == {"name": "send_msg_to_user", "text": "a } in the text"}


@pytest.mark.parametrize(
    "reply",
    [
        '{"thought": "t", "action": "scroll(down)"}}',
        '{"thought": "t", "action": "scroll", "direction": "down"}',
        '{"thought": "t", "action": "send_msg_to_user": "x"}',
        '{"thought": "cut off", "action": {"name": "click", "point": [1,',
        "no braces at all",
    ],
)
def test_a_reply_without_a_whole_action_object_stays_unread(reply):
    assert parse_action(reply) is None
