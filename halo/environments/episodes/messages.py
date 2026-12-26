"""An episode's conversation: messages, the trajectory holding them, step results, and the engine's view."""

import base64
import contextlib
import io
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

from PIL import Image, ImageOps

from halo.environments.episodes.candidate_logprobs import CandidateLogprobs
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY

TRUNCATION_MARKER = "\n…[truncated {dropped} chars]"

# Harmony (gpt-oss) templates read ``thinking``, other reasoning families ``reasoning_content``, and a template
# ignores a spelling it does not know. transformers fills both from either before it renders; a rollout server
# renders with its own stack, so the message carries both.
REASONING_KEYS = ("thinking", "reasoning_content")


def _content_text(content: Any) -> Any:
    """Text parts concatenated, the way a chat template renders them. Any other part raises: an environment's
    conversation is text, so an image part would be dropped unseen."""
    if not isinstance(content, list):
        return content
    other = [
        part
        for part in content
        if not (isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str))
    ]
    if other:
        kinds = sorted({str(part.get("type")) if isinstance(part, dict) else type(part).__name__ for part in other})
        raise ValueError(
            f"the task's user turn carries content parts other than text ({kinds}); an environment's "
            "conversation is text, so only {'type': 'text', 'text': ...} parts can be handed to it"
        )
    return "".join(part["text"] for part in content)


IMAGE_PART_TYPE = "image_url"
_DATA_URI_PREFIX = "data:image/"


def image_part(image_bytes: bytes, mime: str = "image/jpeg") -> dict[str, Any]:
    """One OpenAI-style image content part (a base64 data URI), the form the rollout engines read."""
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return {"type": IMAGE_PART_TYPE, "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def message_text(content: Any) -> str:
    """A string as is, a content-part list by its text parts joined (image parts carry no text), ``None`` as empty."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(
        part["text"] for part in content if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
    )


_WHITE = (255, 255, 255)


def _as_the_engine_loads(image: Image.Image) -> Image.Image:
    """``image`` as vLLM 0.32.0's image loader hands it to the model: turned by its EXIF orientation; an image already
    in RGB left as it is (a ``tRNS`` colour on an RGB PNG included); otherwise, where it carries transparency, pasted on
    white (a plain ``convert("RGB")`` would keep the colour stored under the alpha, often black). The trainer's pixels
    must be the engine's, or the same ids score against another picture."""
    with contextlib.suppress(Exception):  # metadata that does not parse holds no orientation to turn by
        image = ImageOps.exif_transpose(image)
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, _WHITE)
        flat.paste(rgba, mask=rgba.getchannel("A"))
        return flat
    return image.convert("RGB")


def message_images(content: Any) -> list[Image.Image]:
    """The images a content-part list carries, decoded from their data URIs in order and as the engine loads them
    (:func:`_as_the_engine_loads`); none for a string. A part that is not a base64 data URI raises: the trainer cannot
    rebuild pixels from a URL it does not fetch."""
    if not isinstance(content, list):
        return []
    images = []
    for part in content:
        if not (isinstance(part, dict) and part.get("type") == IMAGE_PART_TYPE):
            continue
        url = (part.get("image_url") or {}).get("url", "")
        if not url.startswith(_DATA_URI_PREFIX) or ";base64," not in url:
            raise ValueError(f"an image part must be a base64 data URI (data:image/...;base64,...), got {url[:40]!r}")
        images.append(_as_the_engine_loads(Image.open(io.BytesIO(base64.b64decode(url.split(";base64,", 1)[1])))))
    return images


def task_prompt(prompt: str | list[dict[str, Any]]) -> Any:
    """A string as is, or a conversation's last user turn (the rest is framing) as text; none raises."""
    if not isinstance(prompt, list):
        return prompt
    for message in reversed(prompt):
        if message.get("role") == "user":
            return _content_text(message["content"])
    raise ValueError(
        f"the conversation has no 'user' message (roles: {[m.get('role') for m in prompt]}); an environment "
        "is handed the last user turn as the task, so there is nothing to send it"
    )


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + TRUNCATION_MARKER.format(dropped=len(text) - max_chars)


@dataclass(slots=True)
class Message:
    role: str  # "user", "assistant", "system", "tool"
    # Text, or OpenAI content parts (text and base64 image parts) for an observation that carries screenshots.
    content: str | list[dict[str, Any]]
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    # Rendered by to_dict only under include_thinking: the training render, and the request of a carrying env.
    thinking: str | None = None
    # Engine captures, dropped by to_dict; ``routing_mask`` stays raw base64, cheap to pickle through Ray.
    token_ids: list[int] | None = None
    token_logprobs: list[float] | None = None
    candidates: CandidateLogprobs | None = None
    routing_mask: str | None = None
    routing_prompt_tokens: int | None = None
    prompt_token_ids: list[int] | None = None
    thinking_cap: int | None = None
    reasoning_tokens: int | None = None
    # The turn flags behind ``untrainable``: cut by the engine, every call refused or unknown, ended on nothing.
    truncated: bool = False
    # The calls a cut turn was writing, never run: dropped by to_dict, shown marked to a scorer and the record.
    cut_tool_calls: list[dict[str, Any]] | None = None
    calls_rejected: bool = False
    # The calls the environment refused unrun or that named no tool: a scorer's view marks them as never run.
    refused_call_ids: tuple[str, ...] = ()
    # What the environment alone knows of a call, by call id: a scorer's view shows it beside the call.
    call_notes: dict[str, str] | None = None
    empty: bool = False

    def to_dict(self, include_thinking: bool = False) -> dict[str, Any]:
        """``include_thinking`` is opt-in: the training render and a carrying env's engine request; the default keeps
        assistant CoT out."""
        d = {"role": self.role, "content": self.content}
        if self.name:
            d["name"] = self.name
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        # Only when truthy: the harmony template concats a present-but-None CoT and raises TypeError.
        if include_thinking and self.thinking:
            d.update(dict.fromkeys(REASONING_KEYS, self.thinking))
        return d

    @property
    def untrainable(self) -> bool:
        """No tokenization path may reward this turn: it stays in the render, trained only on a negative advantage."""
        return self.truncated or self.calls_rejected or self.empty

    @property
    def reasoning_capped(self) -> bool:
        """The engine closed the reasoning at the cap, so what the turn wrote after was written past it."""
        cap, sampled = self.thinking_cap, self.reasoning_tokens
        return cap is not None and sampled is not None and sampled >= cap

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Message":
        return cls(
            role=d["role"],
            content=d.get("content", ""),
            name=d.get("name"),
            tool_calls=d.get("tool_calls"),
            tool_call_id=d.get("tool_call_id"),
            thinking=next((d[key] for key in REASONING_KEYS if d.get(key)), None),
        )

    @classmethod
    def user(cls, content: str | list[dict[str, Any]]) -> "Message":
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str, **fields) -> "Message":
        """``fields`` are this class's optional fields; an unknown name raises TypeError rather than being dropped."""
        return cls(role="assistant", content=content, **fields)

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role="system", content=content)

    @classmethod
    def tool(cls, content: str, tool_call_id: str, name: str) -> "Message":
        return cls(role="tool", content=content, tool_call_id=tool_call_id, name=name)


def is_silent_turn(message: Message, carried: bool) -> bool:
    """A cut or empty turn that shows the engine nothing: no visible text, no tool call, and no reasoning, or reasoning
    the view does not carry (``carried``)."""
    return (
        (message.truncated or message.empty)
        and not message_text(message.content).strip()
        and not message.tool_calls
        and not (carried and message.thinking)
    )


def _joined_user_content(first: Any, second: Any) -> Any:
    """Two user turns as one: strings joined by a blank line; with content parts, the second's parts follow the first's."""
    if isinstance(first, str) and isinstance(second, str):
        return f"{first}\n\n{second}"
    return [*_as_parts(first), {"type": "text", "text": "\n\n"}, *_as_parts(second)]


def _as_parts(content: Any) -> list[dict[str, Any]]:
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def _shown_turns(messages: Sequence[Message], carry_reasoning: bool) -> list[tuple[Message, bool]]:
    """The messages the engine reads, each with whether its reasoning is carried. A silent turn is left out, since a
    strict chat template (Mistral's) refuses an empty assistant message; a nudge that then follows a user turn joins
    it, for alternating templates."""
    last = max((i for i, m in enumerate(messages) if m.role == "assistant"), default=None)
    shown: list[tuple[Message, bool]] = []
    left_out = False
    for i, message in enumerate(messages):
        carried = carry_reasoning and i == last
        if is_silent_turn(message, carried):
            left_out = True
            continue
        previous = shown[-1][0] if shown else None
        if left_out and message.role == "user" and previous is not None and previous.role == "user":
            shown[-1] = (replace(previous, content=_joined_user_content(previous.content, message.content)), False)
        else:
            shown.append((message, carried))
        left_out = False
    return shown


def shown_messages(messages: Sequence[Message]) -> list[Message]:
    """The messages every request after a turn's own retry shows, each with its reasoning left for the template to
    place: what one render of the whole trajectory trains its turns after."""
    return [message for message, _carried in _shown_turns(messages, carry_reasoning=False)]


def engine_view(messages: Sequence[Message], carry_reasoning: bool) -> list[Message]:
    """Every shown message's visible text and, with ``carry_reasoning``, the last assistant turn's reasoning, so a
    request grows by at most one turn's reasoning. The rollout observation and the trainer's re-render both use this;
    the trajectory keeps every turn the view leaves out."""
    return [
        message if message.thinking is None or carried else replace(message, thinking=None)
        for message, carried in _shown_turns(messages, carry_reasoning)
    ]


@dataclass
class Trajectory:
    messages: list[Message] = field(default_factory=list)
    total_reward: float = 0.0
    done: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)
    # The level the rollout stamps, so a re-render states what the model ran under and the reasoning terms read the
    # level's budget and price.
    reasoning_effort: str | None = None

    _assistant_count: int = field(default=0, repr=False)

    def append_to_last_user(self, text: str) -> None:
        """How an env states per-episode facts inside the prompt the model already reads."""
        for message in reversed(self.messages):
            if message.role == "user":
                if isinstance(message.content, list):
                    message.content = [*message.content, {"type": "text", "text": text}]
                else:
                    message.content += text
                return
        raise ValueError("the trajectory has no user message to append to")

    def add_message(self, message: Message) -> None:
        self.messages.append(message)
        if message.role == "assistant":
            self._assistant_count += 1

    def last_assistant_message(self) -> Message:
        """Every step appends the model's message before it is handled."""
        message = next((m for m in reversed(self.messages) if m.role == "assistant"), None)
        if message is None:
            raise ValueError(
                "the trajectory holds no assistant turn to flag; a step records the model's message first"
            )
        return message

    @property
    def num_turns(self) -> int:
        return self._assistant_count

    @property
    def episode_invalid(self) -> bool:
        """The environment marked this reward as carrying no learning signal; the trainer excludes it from the GRPO
        group baseline."""
        return bool(self.info.get(EPISODE_INVALID_KEY, False))


@dataclass(slots=True)
class EnvStep:
    """Gym-shaped: ``reward`` is this step's delta; ``info`` is the trajectory's by identity, so mutating it mutates
    the trajectory."""

    trajectory: Trajectory
    observation: list[dict[str, Any]]
    reward: float = 0.0
    done: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)


class StepOutcome(NamedTuple):
    """An :class:`EnvStep` before ``_finalize_step``: no observation, reward unrecorded."""

    trajectory: Trajectory
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any]
