#!/usr/bin/env python
"""An environment's messages may carry screenshots as OpenAI content parts: the helpers that build and read them, the
Message round trip, and the two plain-text readers (the rollout metrics' transcript and the tool-call watch)."""

import io

import pytest
from PIL import Image

from halo.environments.episodes.messages import (
    Message,
    Trajectory,
    engine_view,
    image_part,
    message_images,
    message_text,
)
from halo.trainers.grpo.environmental.rollout_metrics import RolloutMetricsMixin


def _jpeg(width, height, color=(200, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, "JPEG")
    return buffer.getvalue()


def _observation(width=64, height=48, text="Which button?"):
    return [image_part(_jpeg(width, height)), {"type": "text", "text": text}]


def test_an_image_part_round_trips_through_its_data_uri():
    [image] = message_images([image_part(_jpeg(64, 48))])

    assert image.size == (64, 48) and image.mode == "RGB"


def test_text_reads_a_string_as_is_and_a_part_list_by_its_text_parts_only():
    assert message_text("plain") == "plain"
    assert message_text(None) == ""
    assert message_text(_observation(text="Which button?")) == "Which button?"
    assert message_text([image_part(_jpeg(8, 8))]) == ""
    assert message_images("plain") == []


def test_images_come_back_in_part_order():
    content = [image_part(_jpeg(10, 5)), {"type": "text", "text": "then"}, image_part(_jpeg(20, 5))]

    assert [image.size for image in message_images(content)] == [(10, 5), (20, 5)]


def test_an_image_url_that_is_not_a_data_uri_is_refused_because_the_trainer_fetches_nothing():
    part = {"type": "image_url", "image_url": {"url": "https://example.com/page.png"}}

    with pytest.raises(ValueError, match="base64 data URI"):
        message_images([part])


def test_a_message_with_parts_keeps_them_through_to_dict_from_dict_and_the_engine_view():
    message = Message.user(_observation())

    as_dict = message.to_dict()
    assert as_dict["content"] == message.content
    assert Message.from_dict(as_dict).content == message.content
    [viewed] = engine_view([message], carry_reasoning=False)
    assert viewed.content == message.content


def test_a_nudge_after_a_silent_turn_joins_a_screenshot_turn_without_losing_its_image():
    messages = [Message.user(_observation(text="goal")), Message.assistant("", empty=True), Message.user("try again")]

    [joined] = engine_view(messages, carry_reasoning=False)

    assert len(message_images(joined.content)) == 1
    assert message_text(joined.content) == "goal\n\ntry again"
    plain = engine_view([Message.user("goal"), Message.assistant("", empty=True), Message.user("try again")], False)
    assert [m.content for m in plain] == ["goal\n\ntry again"]


def test_appending_to_the_last_user_turn_adds_a_text_part_to_a_part_list_and_extends_a_string():
    parts = Trajectory(messages=[Message.system("s"), Message.user(_observation(text="goal"))])
    parts.append_to_last_user(" (step 2)")
    assert message_text(parts.messages[-1].content) == "goal (step 2)"
    assert len(message_images(parts.messages[-1].content)) == 1

    plain = Trajectory(messages=[Message.user("goal")])
    plain.append_to_last_user(" (step 2)")
    assert plain.messages[-1].content == "goal (step 2)"


def test_the_logged_transcript_shows_the_text_of_a_screenshot_turn_and_never_its_base64():
    trajectory = Trajectory(
        messages=[
            Message.system("s"),
            Message.user(_observation(text="Which button?")),
            Message.assistant('{"action": "click"}'),
        ]
    )

    transcript = RolloutMetricsMixin._render_trajectory_for_log(trajectory)

    assert transcript == '[user] Which button?\n[assistant] {"action": "click"}'
    assert "base64" not in transcript


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
