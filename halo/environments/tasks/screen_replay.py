"""Multi-step offline replay environment over saved screenshots (page-graph + recorded in-between states).

Combines ``ScreenStepEnvironment``'s reply parser and action scoring with multi-turn transitions over a single
self-contained episode JSON format (no browser, no network):

Episode JSON format (one dict per episode, passed via ``context["episode"]`` or looked up by ``context["episode_id"]``
from ``episodes_path``)::

    {
      "episode_id": str,
      "host": str,
      "task": str,
      "history": [str, ...],      # optional pre-window recorded history lines
      "window_start_step": int,   # optional 1-based step index of the first action in the episode (default len(history)+1)
      "start_state": str,         # initial state id, e.g. "0:0" or "r:0"
      "goal_states": [str, ...],  # reaching any of these ends the episode with reward 1.0
      "start_distance": int,      # shortest transition count from start_state to goal_states (>= 1)
      "needed_moves": int,        # recorded URL-changing moves (link + submit)
      "states": {
        "<state_id>": {
          "kind": "graph" | "recorded",
          "url": str,
          "width": int,
          "height": int,
          "image_path": str,      # relative path under images_root (optional if screenshot_b64 is set)
          "screenshot_b64": str,  # optional inline base64 image
          "distance": int | None, # shortest steps from this state to goal_states
          # --- When kind == "graph" (page-graph state, env.py / molmo_env.py semantics) ---
          "scroll": {"down": str | None, "up": str | None},
          "boxes": [
            {
              "x": int, "y": int, "w": int, "h": int,
              "tag": str, "text": str,
              "next_state": str | None,                  # target state if clicked
              "submits": [{"text": str, "next_state": str}]  # optional, for INPUT/TEXTAREA boxes
            }, ...
          ],
          # --- When kind == "recorded" (in-between step state: open menu, filter, typed field) ---
          "expected": dict,       # screen_step.load_expected() schema (click bbox or keyboard_type text)
          "next_state": str       # state id reached when action scores a match
        }
      }
    }
"""

import base64
import json
import math
import os
import re
from collections.abc import Sequence
from typing import Any

from halo.config_validation import require_finite
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    LAST_TURN_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import (
    IMAGE_PART_TYPE,
    Message,
    StepOutcome,
    Trajectory,
    engine_view,
    image_part,
)
from halo.environments.tasks.screen_step import (
    ACTION_TYPE_MATCH_KEY,
    POINT_GRID,
    SCREENSHOT_KEY,
    SCROLL_DIRECTIONS,
    TEXT_MATCHES,
    _hits_box,
    _words,
    load_expected,
    parse_action,
    score_action,
)
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

EPISODE_KEY = "episode"
EPISODE_ID_KEY = "episode_id"
_REPLAY_STATE_KEY = "_replay"
_MAX_VIEW_IMAGES = 2
_MAX_HISTORY = 6
_SUBMIT_F1_THRESHOLD = 0.6
_ANSWER_F1_THRESHOLD = 0.5
_KEY_ALIASES = {"return": "enter", "numpadenter": "enter", "enter": "enter"}
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)


def _raw_word_list(text: Any) -> list[str]:
    return re.sub(r"\W+", " ", str(text or "").lower()).strip().split()


def _raw_words(text: Any) -> set[str]:
    return set(_raw_word_list(text))


def _content_words(text: Any) -> set[str]:
    words = _raw_words(text)
    filtered = words - _STOPWORDS
    return filtered if filtered else words


def _numbers(text: Any) -> set[str]:
    return set(re.findall(r"\d+", str(text or "")))


def _norm_key(key: Any) -> str:
    w = _words(key)
    return _KEY_ALIASES.get(w, w)


def _strip_answer_tag(text: Any) -> str:
    return re.sub(r"^\s*\[answer\]\s*", "", str(text or ""), flags=re.I).strip()


def _dir_roles(seq: list[str]) -> tuple[set[str], set[str], str | None, str | None]:
    """Extract (origin_words, dest_words, anchor_origin, anchor_dest) around 'from' and 'to'."""
    from_w: set[str] = set()
    to_w: set[str] = set()
    anchor_from: str | None = None
    anchor_to: str | None = None
    has_from = "from" in seq
    has_to = "to" in seq
    if has_from:
        i = seq.index("from")
        end = seq.index("to", i + 1) if "to" in seq[i + 1 :] else len(seq)
        seg = [w for w in seq[i + 1 : end] if w not in ("from", "to")]
        from_w.update(seg)
        for w in seg:
            if w not in _STOPWORDS:
                anchor_from = anchor_from or w
    if has_to:
        i = seq.index("to")
        if not has_from:
            pre = [w for w in seq[:i] if w not in ("from", "to")]
            from_w.update(pre)
            for w in reversed(pre):
                if w not in _STOPWORDS:
                    anchor_from = w
                    break
        end = seq.index("from", i + 1) if "from" in seq[i + 1 :] else len(seq)
        seg = [w for w in seq[i + 1 : end] if w not in ("from", "to")]
        to_w.update(seg)
        for w in seg:
            if w not in _STOPWORDS:
                anchor_to = anchor_to or w
    return from_w, to_w, anchor_from, anchor_to


def _ordered_direction_ok(typed: Any, wanted: Any) -> bool:
    """Reject swapped origin/destination when 'from' or 'to' appears in the expected query."""
    w_seq = _raw_word_list(wanted)
    if "from" not in w_seq and "to" not in w_seq:
        return True
    t_seq = _raw_word_list(typed)
    w_from, w_to, a_from, a_to = _dir_roles(w_seq)
    w_from_only = (w_from - w_to) - _STOPWORDS
    w_to_only = (w_to - w_from) - _STOPWORDS
    if "from" in t_seq or "to" in t_seq:
        t_from, t_to, _, _ = _dir_roles(t_seq)
        if (t_from & w_to_only) or (t_to & w_from_only):
            return False
        return True
    if a_from and a_to and a_from != a_to and a_from in t_seq and a_to in t_seq:
        w_from_before_to = w_seq.index(a_from) < w_seq.index(a_to)
        t_from_before_to = t_seq.index(a_from) < t_seq.index(a_to)
        if w_from_before_to != t_from_before_to:
            return False
    return True


def _typed_f1(predicted: Any, expected: Any) -> float:
    got, want = _content_words(predicted), _content_words(expected)
    shared = len(got & want)
    return 2 * shared / (len(got) + len(want)) if shared else 0.0


def _score_keyboard_type(
    action: dict[str, Any], expected: dict[str, Any], click_tolerance_px: float, text_match: str, task: str = ""
) -> float:
    if action.get("name") != "keyboard_type":
        return 0.0
    if expected.get("bbox") is not None and not _hits_box(action.get("point"), expected, click_tolerance_px):
        return 0.0
    typed = action.get("text")
    wanted = expected["params"]["text"]
    if text_match == "f1":
        if not (_raw_words(typed) - _STOPWORDS).issubset(_raw_words(wanted) | _raw_words(task)):
            return 0.0
        if not _numbers(wanted).issubset(_numbers(typed)):
            return 0.0
        if not _ordered_direction_ok(typed, wanted):
            return 0.0
        return _typed_f1(typed, wanted)
    return float(_words(typed) == _words(wanted))


def _score_send_msg(action: dict[str, Any], expected: dict[str, Any], text_match: str, task: str = "") -> float:
    if action.get("name") != "send_msg_to_user":
        return 0.0
    pred = _strip_answer_tag(action.get("text"))
    want = _strip_answer_tag(expected["params"].get("msg"))
    if text_match != "f1":
        return float(_words(pred) == _words(want))
    want_nums = _numbers(want)
    pred_nums = _numbers(pred)
    if want_nums and not want_nums.issubset(pred_nums):
        return 0.0
    f1 = _typed_f1(pred, want)
    if f1 >= _ANSWER_F1_THRESHOLD:
        return f1
    # Accept terse numeric answers when every recorded number is present without bogus extra numbers
    if want_nums and want_nums.issubset(pred_nums) and pred_nums.issubset(want_nums | _numbers(task)):
        got_w, want_w = _content_words(pred), _content_words(want)
        prec = len(got_w & want_w) / len(got_w) if got_w else 0.0
        if prec >= 0.5:
            return _ANSWER_F1_THRESHOLD
    return f1

SYSTEM_PROMPT = (
    "You are a web browsing agent. You see the task, recent action history, and the current page screenshot. "
    "After each action you will receive the next screenshot until you reach the goal or run out of turns. "
    'Reply with ONE JSON object only: {"thought": "<short reasoning>", "action": {...}} where action is one of: '
    '{"name":"click","point":[y,x]} (point on a 0-1000 grid, y first, x second), '
    '{"name":"scroll","direction":"down"|"up"}, '
    '{"name":"keyboard_type","point":[y,x],"text":"..."} (clicks the field at that point, then types the text into it), '
    '{"name":"keyboard_press","key":"Enter"}, {"name":"goto","url":"https://..."}, '
    '{"name":"send_msg_to_user","text":"[ANSWER] ..."} (only when the task is finished). Keep the thought under 30 words.'
)


def _hit_box(
    boxes: list[dict[str, Any]], px: float, py: float, tolerance_px: float = 0.0
) -> dict[str, Any] | None:
    """Topmost (smallest-area) box containing pixel (px, py), with optional tolerance fallback on actionable boxes."""
    hits = [b for b in boxes if b["x"] <= px <= b["x"] + b["w"] and b["y"] <= py <= b["y"] + b["h"]]
    top = min(hits, key=lambda b: b["w"] * b["h"]) if hits else None
    if top is not None and (
        top.get("next_state") is not None or top.get("tag") in ("INPUT", "TEXTAREA") or tolerance_px <= 0.0
    ):
        return top
    if tolerance_px > 0.0:
        near: list[tuple[float, int, dict[str, Any]]] = []
        for b in boxes:
            if b.get("next_state") is None and b.get("tag") not in ("INPUT", "TEXTAREA"):
                continue
            dx = max(b["x"] - px, 0.0, px - (b["x"] + b["w"]))
            dy = max(b["y"] - py, 0.0, py - (b["y"] + b["h"]))
            dist = math.hypot(dx, dy)
            if dist <= tolerance_px:
                near.append((dist, b["w"] * b["h"], b))
        if near:
            return min(near, key=lambda item: (item[0], item[1]))[2]
    return top


def _to_pixel(point: Any, width: int, height: int) -> tuple[float, float] | None:
    if not isinstance(point, list) or len(point) != 2:
        return None
    y, x = point
    if isinstance(y, bool) or isinstance(x, bool) or not isinstance(y, (int, float)) or not isinstance(x, (int, float)):
        return None
    if not (0.0 <= y <= POINT_GRID and 0.0 <= x <= POINT_GRID):
        return None
    return (float(x) / POINT_GRID * width, float(y) / POINT_GRID * height)


def _history_line(
    step_num: int, action: dict[str, Any] | None, state: dict[str, Any], submitted: bool = False
) -> str:
    if action is None:
        return f"{step_num}. invalid() - Unreadable reply."
    name = "scroll" if action.get("name") == "scroll_at" else action.get("name")
    if name == "click":
        px_py = _to_pixel(action.get("point"), int(state["width"]), int(state["height"]))
        bx = _hit_box(state.get("boxes", []), *px_py) if px_py else None
        label = (bx.get("text") or "")[:60] if bx else ""
        return f'{step_num}. click() - I clicked "{label}".'
    if name == "scroll":
        return f"{step_num}. scroll({action.get('direction', '')}) - I scrolled {action.get('direction', '')}."
    if name == "keyboard_type":
        tail = "I typed and submitted the query." if submitted else "I typed into the field."
        return f'{step_num}. keyboard_type(text="{str(action.get("text", ""))[:60]}") - {tail}'
    if name == "keyboard_press":
        return f'{step_num}. keyboard_press({str(action.get("key", ""))[:30]}) - I pressed {action.get("key", "")}.'
    if name == "goto":
        return f'{step_num}. goto({str(action.get("url", ""))[:80]}) - I navigated to {action.get("url", "")}.'
    if name == "send_msg_to_user":
        return f'{step_num}. send_msg_to_user({str(action.get("text", ""))[:60]}) - I sent the final answer.'
    return f"{step_num}. {name}() - I executed {name}."


def format_initial_prompt(ep: dict[str, Any]) -> str:
    """Initial user prompt for one episode matching ``build_screen_steps.py`` formatting."""
    hist = "\n".join((ep.get("history") or [])[-_MAX_HISTORY:]) or "none"
    return f"Task: {ep['task']}\nSteps so far:\n{hist}\nNext step JSON:"


class ScreenReplayEnvironment(EnvironmentBase):
    """Multi-turn replay environment over saved page-graph and recorded-step screenshots."""

    DEFAULT_MAX_TURNS = 4
    requires_answer = True
    observes_images = True
    rewrites_history_in_view = True

    LENGTH_CUTOFF_NUDGE = "Your previous turn was cut off, so no action was recorded. Reply with your action now."
    EMPTY_TURN_NUDGE = "Your previous turn ended without an action. Reply with your action now."

    def __init__(
        self,
        click_tolerance_px: float = 0.0,
        text_match: str = "f1",
        episodes_path: str | None = None,
        images_root: str | Sequence[str] | None = None,
        max_view_images: int = _MAX_VIEW_IMAGES,
        system_prompt: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        require_finite(type(self).__name__, ge=0, click_tolerance_px=click_tolerance_px)
        if text_match not in TEXT_MATCHES:
            raise ValueError(f"{type(self).__name__}: text_match must be one of {TEXT_MATCHES}, got {text_match!r}")
        if max_view_images < 1:
            raise ValueError(f"{type(self).__name__}: max_view_images must be >= 1, got {max_view_images}")
        self.click_tolerance_px = float(click_tolerance_px)
        self.text_match = text_match
        self.max_view_images = int(max_view_images)
        self.images_root = images_root or (os.path.dirname(os.path.abspath(episodes_path)) if episodes_path else None)
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self._episodes_by_id: dict[str, dict[str, Any]] = {}
        if episodes_path:
            with open(episodes_path) as f:
                for line in f:
                    if line.strip():
                        ep = json.loads(line)
                        self._episodes_by_id[ep["episode_id"]] = ep

    def _resolve_image_bytes(self, state: dict[str, Any], images_root: str | Sequence[str] | None) -> bytes:
        if state.get(SCREENSHOT_KEY):
            return base64.b64decode(state[SCREENSHOT_KEY])
        path = state.get("image_path")
        if path:
            if os.path.isabs(path):
                candidates = [path]
            else:
                roots = [images_root] if isinstance(images_root, str) else list(images_root or [])
                candidates = [os.path.join(r, path) for r in roots if r] or [path]
            for full in candidates:
                if os.path.exists(full):
                    with open(full, "rb") as f:
                        return f.read()
        raise ValueError(f"state has neither {SCREENSHOT_KEY!r} nor readable 'image_path' ({path!r})")

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """Keep at most the last ``max_view_images`` (default 2) screenshots in user turns."""
        viewed = engine_view(messages, self.carry_reasoning)
        img_indices = [
            i
            for i, m in enumerate(viewed)
            if m.role == "user"
            and isinstance(m.content, list)
            and any(isinstance(p, dict) and p.get("type") == IMAGE_PART_TYPE for p in m.content)
        ]
        if len(img_indices) <= self.max_view_images:
            return viewed
        drop = set(img_indices[: -self.max_view_images])
        out: list[Message] = []
        for i, m in enumerate(viewed):
            if i not in drop:
                out.append(m)
                continue
            text_parts = [p for p in m.content if isinstance(p, dict) and p.get("type") == "text" and p.get("text")]
            if not text_parts:
                text_parts = [{"type": "text", "text": "[earlier screenshot omitted]"}]
            out.append(
                Message(
                    role=m.role,
                    content=text_parts,
                    name=m.name,
                    tool_calls=m.tool_calls,
                    tool_call_id=m.tool_call_id,
                    thinking=m.thinking,
                )
            )
        return out

    def _load_episode(self, context: dict[str, Any]) -> dict[str, Any]:
        raw = context.get(EPISODE_KEY)
        if raw is None and ANSWER_KEY in context and isinstance(context[ANSWER_KEY], (dict, str)):
            candidate = json.loads(context[ANSWER_KEY]) if isinstance(context[ANSWER_KEY], str) else context[ANSWER_KEY]
            if isinstance(candidate, dict) and "states" in candidate and "start_state" in candidate:
                raw = candidate
        if raw is None and EPISODE_ID_KEY in context:
            raw = self._episodes_by_id.get(str(context[EPISODE_ID_KEY]))
        if raw is None:
            raise ValueError(
                f"replay episode missing: pass {EPISODE_KEY!r}, {EPISODE_ID_KEY!r}, or episode JSON in {ANSWER_KEY!r}"
            )
        ep = json.loads(raw) if isinstance(raw, str) else raw
        for req in ("start_state", "goal_states", "start_distance", "states"):
            if req not in ep:
                raise ValueError(f"episode missing required key {req!r}")
        if ep["start_distance"] < 1:
            raise ValueError(f"episode start_distance must be >= 1, got {ep['start_distance']}")
        for st in ep["states"].values():
            if st.get("kind") == "recorded":
                load_expected(st["expected"])
        return ep

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        context = dict(context or {})
        ep = self._load_episode(context)
        images_root = context.pop("images_root", None) or self.images_root
        context.pop(EPISODE_KEY, None)
        context.pop(SCREENSHOT_KEY, None)
        context.pop(ANSWER_KEY, None)

        start_sid = ep["start_state"]
        start_state = ep["states"][start_sid]
        shot_bytes = self._resolve_image_bytes(start_state, images_root)

        trajectory = self._init_trajectory(prompt, context, self.system_prompt)
        message = trajectory.messages[-1]
        if message.role != "user" or not isinstance(message.content, str):
            raise ValueError("the prompt must be a string, or a conversation ending in a text user turn")
        message.content = [{"type": "text", "text": message.content}, image_part(shot_bytes)]

        init_hist = list(ep.get("history") or [])
        trajectory.info[_REPLAY_STATE_KEY] = {
            "episode": ep,
            "task": ep.get("task", ""),
            "images_root": images_root,
            "cur_state": start_sid,
            "goal_states": set(ep["goal_states"]),
            "start_distance": int(ep["start_distance"]),
            "history": init_hist,
            "next_step_num": int(ep.get("window_start_step", len(init_hist) + 1)),
            "cut_short": False,
        }
        trajectory.info[COMPLETED_KEY] = False
        return trajectory

    def _match_threshold(self, expected_name: str) -> float:
        if self.text_match != "f1":
            return 1.0
        if expected_name == "keyboard_type":
            return _SUBMIT_F1_THRESHOLD
        if expected_name == "send_msg_to_user":
            return _ANSWER_F1_THRESHOLD
        return 1.0

    def _step_recorded(self, ep: dict[str, Any], state: dict[str, Any], action: dict[str, Any]) -> tuple[str | None, str]:
        expected = load_expected(state["expected"])
        act = {**action, "name": "scroll"} if action.get("name") == "scroll_at" else action
        # Merged click + keyboard_type: SYSTEM_PROMPT says keyboard_type clicks the field then types
        if expected["name"] == "click" and act.get("name") == "keyboard_type":
            nxt = state.get("next_state")
            nxt_st = ep["states"].get(nxt) if nxt else None
            if nxt_st and nxt_st.get("kind") == "recorded":
                same_url = str(nxt_st.get("url") or "").split("#", 1)[0] == str(state.get("url") or "").split("#", 1)[0]
                nxt_exp = load_expected(nxt_st["expected"])
                if same_url and nxt_exp["name"] == "keyboard_type" and _hits_box(act.get("point"), expected, self.click_tolerance_px):
                    sc2 = _score_keyboard_type(
                        act, nxt_exp, self.click_tolerance_px, self.text_match, ep.get("task", "")
                    )
                    if sc2 >= self._match_threshold("keyboard_type"):
                        nxt2 = nxt_st.get("next_state")
                        if nxt2 and nxt2 in ep["states"]:
                            return nxt2, "Action accepted; moved to next screen."

        if expected["name"] == "keyboard_type":
            if act.get("name") == "click" and expected.get("bbox") is not None and _hits_box(
                act.get("point"), expected, self.click_tolerance_px
            ):
                return None, "Focused input field; page unchanged."
            sc = _score_keyboard_type(act, expected, self.click_tolerance_px, self.text_match, ep.get("task", ""))
        elif expected["name"] == "keyboard_press":
            sc = float(
                act.get("name") == "keyboard_press"
                and _norm_key(act.get("key")) == _norm_key(expected["params"].get("key"))
            )
        elif expected["name"] == "send_msg_to_user":
            sc = _score_send_msg(act, expected, self.text_match, ep.get("task", ""))
        else:
            sc = score_action(act, expected, click_tolerance_px=self.click_tolerance_px, text_match=self.text_match)

        if sc >= self._match_threshold(expected["name"]):
            nxt = state.get("next_state")
            if nxt and nxt in ep["states"]:
                return nxt, "Action accepted; moved to next screen."
            return None, "Next recorded screen is missing; page unchanged."
        return None, "Action did not match the recorded step; page unchanged."

    def _step_graph(self, ep: dict[str, Any], state: dict[str, Any], action: dict[str, Any]) -> tuple[str | None, str]:
        name = "scroll" if action.get("name") == "scroll_at" else action.get("name")
        w, h = int(state["width"]), int(state["height"])
        states = ep["states"]
        if name == "click":
            px_py = _to_pixel(action.get("point"), w, h)
            if px_py is None:
                return None, "Invalid click coordinates; page unchanged."
            box = _hit_box(state.get("boxes", []), *px_py, tolerance_px=self.click_tolerance_px)
            nxt = box.get("next_state") if box else None
            if nxt and nxt in states:
                return nxt, "Clicked element; navigated to next page."
            if box and box.get("tag") in ("INPUT", "TEXTAREA"):
                return None, "Focused input field; page unchanged."
            return None, "Clicked outside any captured link; page unchanged."
        if name == "scroll":
            direction = action.get("direction")
            if direction not in SCROLL_DIRECTIONS:
                return None, "Invalid scroll direction; page unchanged."
            nxt = (state.get("scroll") or {}).get(direction)
            if nxt and nxt in states:
                return nxt, f"Scrolled {direction}."
            return None, f"Cannot scroll {direction}; page unchanged."
        if name == "keyboard_type":
            px_py = _to_pixel(action.get("point"), w, h)
            if px_py is None:
                return None, "Invalid keyboard_type coordinates; page unchanged."
            box = _hit_box(state.get("boxes", []), *px_py, tolerance_px=self.click_tolerance_px)
            if not box or box.get("tag") not in ("INPUT", "TEXTAREA"):
                return None, "Point did not hit an input field; page unchanged."
            thresh = self._match_threshold("keyboard_type")
            task = ep.get("task", "")
            matches: list[tuple[float, int, str]] = []
            for sub in box.get("submits") or []:
                nxt = sub["next_state"]
                if nxt not in states:
                    continue
                expected_sub = {
                    "name": "keyboard_type",
                    "params": {"text": sub["text"]},
                    "bbox": None,
                    "width": w,
                    "height": h,
                }
                sc = _score_keyboard_type(action, expected_sub, click_tolerance_px=0.0, text_match=self.text_match, task=task)
                if sc >= thresh:
                    d = states[nxt].get("distance")
                    matches.append((sc, -(int(d) if d is not None else 10**9), nxt))
            if matches:
                _, _, best_nxt = max(matches)
                return best_nxt, "Submitted search query; results loaded."
            return None, "Typed query did not match any captured search result; page unchanged."
        return None, f"Action {name!r} has no captured transition; page unchanged."

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        rs = trajectory.info[_REPLAY_STATE_KEY]

        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            rs["cut_short"] = True
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip():
            rs["cut_short"] = True
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        rs["cut_short"] = False
        parsed = parse_action(action)
        cur_sid = rs["cur_state"]
        ep = rs["episode"]
        state = ep["states"][cur_sid]

        if parsed is None:
            nxt_sid, note = None, "Reply was not valid action JSON; page unchanged."
        elif state["kind"] == "recorded":
            nxt_sid, note = self._step_recorded(ep, state, parsed)
        else:
            nxt_sid, note = self._step_graph(ep, state, parsed)

        submitted = state["kind"] == "graph" and parsed is not None and parsed.get("name") == "keyboard_type" and nxt_sid is not None
        rs["history"].append(_history_line(rs["next_step_num"], parsed, state, submitted=submitted))
        rs["next_step_num"] += 1

        if nxt_sid is not None and nxt_sid in ep["states"]:
            cur_sid = nxt_sid
            rs["cur_state"] = cur_sid

        at_goal = cur_sid in rs["goal_states"]
        if at_goal:
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

        ended = last_turn or trajectory.num_turns >= self.max_turns
        if not ended:
            nxt_state = ep["states"][cur_sid]
            nxt_bytes = self._resolve_image_bytes(nxt_state, rs["images_root"])
            hist_block = "\n".join(rs["history"][-_MAX_HISTORY:]) or "none"
            text = f"Task: {rs['task']}\nSteps so far:\n{hist_block}\n{note}\nNext step JSON:"
            trajectory.add_message(Message.user([{"type": "text", "text": text}, image_part(nxt_bytes)]))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        rs = trajectory.info.pop(_REPLAY_STATE_KEY, None)
        if rs is None:
            return self._invalid_grade(trajectory, "missing replay state")
        cur_sid = rs["cur_state"]
        at_goal = cur_sid in rs["goal_states"]
        start_dist = rs["start_distance"]
        cur_dist = rs["episode"]["states"][cur_sid].get("distance")
        trajectory.info[SOLVE_RATE_KEY] = float(at_goal)
        trajectory.info[ACTION_TYPE_MATCH_KEY] = cur_dist is not None and cur_dist < start_dist

        if rs.get("cut_short"):
            return EpisodeGrade(0.0)
        if at_goal:
            return EpisodeGrade(1.0)
        if cur_dist is None or start_dist <= 0:
            return EpisodeGrade(0.0)
        closed = max(0, start_dist - int(cur_dist))
        return EpisodeGrade(min(1.0, closed / start_dist))
