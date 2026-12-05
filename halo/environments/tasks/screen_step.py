"""One-action screen environment: the row gives a task, the steps so far and one screenshot; the model answers with one
action; the reward is its match with the recorded human action, or whether it brings the page graph the row was cut
from closer to the target. No browser, so it runs wherever the dataset does."""

import base64
import json
import math
import re
from typing import Any
from urllib.parse import urlsplit

from halo.config_validation import require_finite
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import ANSWER_KEY, CONTEXT_KEY, LAST_TURN_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory, image_part
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

# The context field holding the screenshot as base64 JPEG text. A text column on purpose: the training scripts refuse
# image columns, and the pixels reach the engine through the message the environment builds.
SCREENSHOT_KEY = "screenshot_b64"
ACTION_TYPE_MATCH_KEY = "action_type_match"
TEXT_MATCHES = ("exact", "f1")
# Points are [y, x] on this grid, Gemma 4's native pointing convention.
POINT_GRID = 1000
SCROLL_DIRECTIONS = ("down", "up")

SYSTEM_PROMPT = (
    "You are a web browsing agent. You see one screenshot of the current page and the steps so far. Reply with ONE "
    'JSON object only: {"thought": "<short reasoning>", "action": {...}} where action is one of: '
    '{"name":"click","point":[y,x]} (point on a 0-1000 grid, y first, x second), '
    '{"name":"scroll","direction":"down"|"up"}, '
    '{"name":"keyboard_type","point":[y,x],"text":"..."} (clicks the field at that point, then types the text into it; '
    "use this directly instead of a separate click when you want to type), "
    '{"name":"keyboard_press","key":"Enter"}, {"name":"goto","url":"https://..."}, '
    '{"name":"send_msg_to_user","text":"[ANSWER] ..."} (only when the task is finished). Keep the thought under 30 words. '
    '"action" is always a JSON object with a "name" key, never a string, and the action\'s other fields go inside that '
    'object: {"thought": "<short reasoning>", "action": {"name": "<action name>", "<field>": "<value>"}}.'
)

_ACTION_ALIASES = {"scroll_at": "scroll"}
_TEXT_FIELDS = {
    "keyboard_type": ("text", "text"),
    "send_msg_to_user": ("text", "msg"),
    "keyboard_press": ("key", "key"),
}


def parse_action(text: str) -> dict[str, Any] | None:
    """The reply's ``action`` object, or ``None``. The first-to-last brace span is read first, with a trailing comma
    forgiven; failing that, the first complete JSON object in it, so that text after a finished reply (one stray
    brace) does not void it. An ``action`` that is not an object stays ``None``."""
    match = re.search(r"\{.*\}", text, re.S)
    if match is None:
        return None
    span = match.group(0)
    candidates = (span, re.sub(r",\s*([}\]])", r"\1", span))
    for read in (json.loads, _first_object):
        for candidate in candidates:
            try:
                action = read(candidate).get("action")
            except (json.JSONDecodeError, AttributeError):
                continue
            return action if isinstance(action, dict) else None
    return None


def _first_object(text: str) -> Any:
    """The JSON value ``text`` starts with, whatever follows it."""
    return json.JSONDecoder().raw_decode(text)[0]


def _words(text: Any) -> str:
    return re.sub(r"\W+", " ", str(text or "").lower()).strip()


def _token_f1(predicted: Any, expected: Any) -> float:
    got, want = set(_words(predicted).split()), set(_words(expected).split())
    shared = len(got & want)
    return 2 * shared / (len(got) + len(want)) if shared else 0.0


def _host(url: Any) -> str:
    text = str(url or "").strip()
    host = urlsplit(text if "//" in text else f"//{text}").netloc.lower()
    return host.removeprefix("www.")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_box(expected: dict[str, Any], name: str) -> None:
    box = expected.get("bbox")
    if not (isinstance(box, list) and len(box) == 4 and all(map(_is_number, box)) and box[2] > 0 and box[3] > 0):
        raise ValueError(f"a {name} row needs bbox [x, y, width, height] in pixels, got {box!r}")
    if not (expected.get("width", 0) > 0 and expected.get("height", 0) > 0):
        raise ValueError(f"a {name} row needs the screenshot's width and height in pixels")


def _require_progress(expected: dict[str, Any]) -> None:
    params = expected["params"]
    distance, boxes, scroll = params.get("distance"), params.get("boxes"), params.get("scroll")
    if not (
        _is_number(distance)
        and isinstance(scroll, dict)
        and all(_is_number(scroll.get(way)) for way in SCROLL_DIRECTIONS)
        and isinstance(boxes, list)
        and all(
            isinstance(box, dict)
            and _is_number(box.get("distance"))
            and isinstance(box.get("bbox"), list)
            and len(box["bbox"]) == 4
            and all(map(_is_number, box["bbox"]))
            for box in boxes
        )
    ):
        raise ValueError(
            "a progress row needs params distance, scroll {down, up} and boxes [{bbox: [x, y, width, height], distance}]"
        )
    if not (expected.get("width", 0) > 0 and expected.get("height", 0) > 0):
        raise ValueError("a progress row needs the screenshot's width and height in pixels")
    if not gaining_actions(expected):
        raise ValueError(f"no action of this progress row gets closer than distance {distance}")


def _pixel(point: Any, expected: dict[str, Any]) -> tuple[float, float] | None:
    """The ``(x, y)`` pixel of a ``[y, x]`` grid point, or ``None`` for anything else."""
    if not (isinstance(point, list) and len(point) == 2 and all(map(_is_number, point))):
        return None
    return point[1] / POINT_GRID * expected["width"], point[0] / POINT_GRID * expected["height"]


def _distance_to_box(pixel: tuple[float, float], bbox: list[float]) -> float:
    x, y = pixel
    left, top, width, height = bbox
    return math.hypot(max(left - x, 0.0, x - (left + width)), max(top - y, 0.0, y - (top + height)))


def _hits_box(point: Any, expected: dict[str, Any], tolerance_px: float) -> bool:
    """Whether a ``[y, x]`` grid point lies inside the target box or within ``tolerance_px`` of it."""
    pixel = _pixel(point, expected)
    return pixel is not None and _distance_to_box(pixel, expected["bbox"]) <= tolerance_px


def _distance_after(action: dict[str, Any], expected: dict[str, Any]) -> float:
    """The graph distance to the target after ``action``; an action the graph cannot carry leaves it unchanged. Of the
    boxes under a click, the smallest is the one on top."""
    params = expected["params"]
    if action.get("name") == "scroll" and action.get("direction") in SCROLL_DIRECTIONS:
        return params["scroll"][action["direction"]]
    pixel = _pixel(action.get("point"), expected) if action.get("name") == "click" else None
    if pixel is not None:
        under = [box for box in params["boxes"] if _distance_to_box(pixel, box["bbox"]) == 0]
        if under:
            return min(under, key=lambda box: box["bbox"][2] * box["bbox"][3])["distance"]
    return params["distance"]


def gaining_actions(expected: dict[str, Any]) -> set[str]:
    """The action names that can earn a reward on this row."""
    if expected["name"] != "progress":
        return {expected["name"]}
    params = expected["params"]
    names = set()
    if any(box["distance"] < params["distance"] for box in params["boxes"]):
        names.add("click")
    if any(params["scroll"][way] < params["distance"] for way in SCROLL_DIRECTIONS):
        names.add("scroll")
    return names


def load_expected(answer: str | dict[str, Any]) -> dict[str, Any]:
    """The row's answer: a human action ``{"name", "params", "bbox", "width", "height"}``, or ``name: "progress"`` with
    the page-graph distances in ``params``. A row that cannot be graded raises at episode start: a silent 0 for every
    sample of its group would read as a hard state."""
    expected = json.loads(answer) if isinstance(answer, str) else answer
    name = _ACTION_ALIASES.get(expected["name"], expected["name"])
    params = expected["params"]
    if name == "click":
        _require_box(expected, name)
    elif name == "progress":
        _require_progress(expected)
    elif name == "scroll":
        if not params.get("delta_y"):
            raise ValueError("a scroll row needs a non-zero delta_y: only vertical scrolling is gradable")
    elif name == "goto":
        if not _host(params.get("url")):
            raise ValueError(f"a goto row needs a url with a host, got {params.get('url')!r}")
    elif name in _TEXT_FIELDS:
        wanted = params.get(_TEXT_FIELDS[name][1])
        if not _words(wanted) or str(wanted).strip() == "[EXIT]":
            raise ValueError(f"a {name} row needs the human's {_TEXT_FIELDS[name][1]!r}, got {wanted!r}")
        if name == "keyboard_type" and expected.get("bbox") is not None:
            _require_box(expected, name)
    else:
        raise ValueError(f"unknown human action {expected['name']!r}")
    return {**expected, "name": name}


def score_action(
    action: dict[str, Any] | None, expected: dict[str, Any], click_tolerance_px: float = 0.0, text_match: str = "exact"
) -> float:
    """Reward in [0, 1] of one parsed action against :func:`load_expected`'s record: on a progress row 1 for an action
    that lowers the graph distance, else 0 for a different action type than the human's."""
    if action is None:
        return 0.0
    name, params = expected["name"], expected["params"]
    if name == "progress":
        return float(_distance_after(action, expected) < params["distance"])
    if action.get("name") != name:
        return 0.0
    if name == "click":
        return float(_hits_box(action.get("point"), expected, click_tolerance_px))
    # Typing into a field the row still has to focus also has to point at it.
    unfocused = name == "keyboard_type" and expected.get("bbox") is not None
    if unfocused and not _hits_box(action.get("point"), expected, click_tolerance_px):
        return 0.0
    if name == "scroll":
        wanted = "down" if params["delta_y"] > 0 else "up"
        return float(action.get("direction") == wanted)
    if name == "goto":
        return float(_host(action.get("url")) == _host(params["url"]))
    answer_field, human_field = _TEXT_FIELDS[name]
    # A key name has no partial credit.
    if text_match == "f1" and name != "keyboard_press":
        return _token_f1(action.get(answer_field), params[human_field])
    return float(_words(action.get(answer_field)) == _words(params[human_field]))


class ScreenStepEnvironment(EnvironmentBase):
    """One turn per episode. The row's ``prompt`` is the task and history text, ``screenshot_b64`` (a context field) the
    screenshot and ``answer`` the human action or the page-graph distances as JSON (see :func:`load_expected`).

    ``click_tolerance_px``: how far outside the human's target box a click or a typing point still counts (a progress
    row's link boxes are exact). ``text_match``: ``"exact"``
    (normalized words equal) or ``"f1"`` (word overlap) for typed text and final messages.
    """

    DEFAULT_MAX_TURNS = 1
    requires_answer = True
    observes_images = True

    LENGTH_CUTOFF_NUDGE = "Your previous turn was cut off, so no action was recorded. Reply with your action now."
    EMPTY_TURN_NUDGE = "Your previous turn ended without an action. Reply with your action now."

    def __init__(
        self,
        click_tolerance_px: float = 0.0,
        text_match: str = "exact",
        system_prompt: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        require_finite(type(self).__name__, ge=0, click_tolerance_px=click_tolerance_px)
        if text_match not in TEXT_MATCHES:
            raise ValueError(f"{type(self).__name__}: text_match must be one of {TEXT_MATCHES}, got {text_match!r}")
        self.click_tolerance_px = float(click_tolerance_px)
        self.text_match = text_match
        self.system_prompt = system_prompt or SYSTEM_PROMPT

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        context = dict(context or {})
        screenshot = context.pop(SCREENSHOT_KEY, None)
        if not screenshot:
            raise ValueError(f"the row has no {SCREENSHOT_KEY!r}; pass it as a context field")
        if context.get(ANSWER_KEY) is not None:
            load_expected(context[ANSWER_KEY])
        trajectory = self._init_trajectory(prompt, context, self.system_prompt)
        message = trajectory.messages[-1]
        if message.role != "user" or not isinstance(message.content, str):
            raise ValueError("the prompt must be a string, or a conversation ending in a text user turn")
        message.content = [{"type": "text", "text": message.content}, image_part(base64.b64decode(screenshot))]
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        answer = (trajectory.info.get(CONTEXT_KEY) or {}).get(ANSWER_KEY)
        if answer is None:
            return self._null_answer_grade(trajectory)
        if trajectory.truncated:
            return EpisodeGrade(0.0)
        expected = load_expected(answer)
        action = parse_action(trajectory.last_assistant_message().content)
        trajectory.info[ACTION_TYPE_MATCH_KEY] = action is not None and action.get("name") in gaining_actions(expected)
        return EpisodeGrade(score_action(action, expected, self.click_tolerance_px, self.text_match))
