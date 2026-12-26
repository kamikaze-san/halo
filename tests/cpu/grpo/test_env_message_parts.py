#!/usr/bin/env python
"""An environment's messages may carry screenshots as OpenAI content parts: the helpers that build and read them, the
Message round trip, and the two plain-text readers (the rollout metrics' transcript and the tool-call watch)."""

import io

import numpy as np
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


def test_a_transparent_png_is_pasted_on_white_as_the_engines_loader_does():
    """vLLM pastes transparency on white; ``convert("RGB")`` keeps the colour stored under the alpha. Values measured
    from vLLM's ImageMediaIO on the same file (0.34.0): opaque red stays, a half-transparent blue pixel becomes
    (127, 127, 255), a fully transparent one white."""
    rgba = np.zeros((4, 8, 4), np.uint8)
    rgba[:, :4] = (255, 0, 0, 255)
    rgba[:, 4:] = (0, 0, 255, 0)
    rgba[0, 4] = (0, 0, 255, 128)
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, "PNG")

    [image] = message_images([image_part(buffer.getvalue(), "image/png")])

    pixels = np.array(image)
    assert image.mode == "RGB"
    assert pixels[0, 3].tolist() == [255, 0, 0]
    assert pixels[0, 4].tolist() == [127, 127, 255]
    assert pixels[1, 5].tolist() == [255, 255, 255]


def test_a_palette_png_with_a_transparent_colour_is_pasted_on_white_too():
    palette = Image.new("P", (2, 1))
    palette.putpalette([255, 0, 0, 0, 0, 255])
    palette.putpixel((1, 0), 1)
    buffer = io.BytesIO()
    palette.save(buffer, "PNG", transparency=1)

    [image] = message_images([image_part(buffer.getvalue(), "image/png")])

    assert np.array(image)[0].tolist() == [[255, 0, 0], [255, 255, 255]]


def test_an_rgb_png_with_a_transparent_colour_is_left_as_it_is_as_vllm_0_32_0_does():
    """vLLM 0.32.0 returns an image already in RGB untouched, a ``tRNS`` colour included (0.34.0 pastes it on white;
    Halo's image is 0.32.0). Checked against that release's own functions on this file."""
    pixels = np.array([[[10, 20, 30], [200, 100, 50]]], np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGB").save(buffer, "PNG", transparency=(10, 20, 30))

    [image] = message_images([image_part(buffer.getvalue(), "image/png")])

    assert np.array_equal(np.array(image), pixels)


def test_a_jpeg_with_an_orientation_tag_is_turned_upright_as_the_engines_loader_does():
    """Orientation 6 stores the picture a quarter turn off: an 8 x 4 file displays as 4 x 8, as vLLM loads it."""
    stored = Image.new("RGB", (8, 4))
    stored.paste((255, 0, 0), (0, 0, 4, 4))
    stored.paste((0, 255, 0), (4, 0, 8, 4))
    tags = Image.Exif()
    tags[0x0112] = 6
    buffer = io.BytesIO()
    stored.save(buffer, "JPEG", exif=tags.tobytes(), quality=100)

    [image] = message_images([image_part(buffer.getvalue())])

    assert image.size == (4, 8)
    top, bottom = np.array(image)[1, 2], np.array(image)[6, 2]
    assert top[0] > 200 > top[1] and bottom[1] > 200 > bottom[0], "the red half must lead after the turn"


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
