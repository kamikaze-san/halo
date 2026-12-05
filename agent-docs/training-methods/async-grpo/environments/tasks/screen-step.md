# Screen Step

`screen_step` is a one-turn environment: the row gives a task, the steps so far and one screenshot, the model answers with one action, and the reward is its match with the recorded human action, or whether it gets closer to a target page on a captured page graph. No browser runs, so a dataset evaluates anywhere the engine does.

[`eval_env.py`](../../evaluation.md) evaluates it against any OpenAI-compatible endpoint that serves a vision model. Environmental GRPO trains on it; see [Training](#training).

## Dataset

| Column | Content |
|---|---|
| `prompt` | The task and the steps so far, as text |
| `screenshot_b64` | The screenshot as base64 JPEG text, passed with `--context_fields screenshot_b64` |
| `answer` | As JSON: the human action (`name`, `params`, and for a click, or typing into a field not yet focused, `bbox` as `[x, y, width, height]` in pixels) or a [progress record](#progress-rows), with the screenshot's `width` and `height` |

A row that cannot be graded (a click without a target box, a scroll without a vertical direction, an `[EXIT]` message, a progress row no action of which gets closer, an unknown action) raises at episode start.

## Actions and reward

The model replies with one JSON object, `{"thought": ..., "action": {...}}`. A click point is `[y, x]` on a 0-1000 grid, Gemma 4's convention. On a human-action row the reward is 0 for an unreadable reply or another action type, else:

| Action | Reward |
|---|---|
| `click` | 1 inside the human's target box, or within `click_tolerance_px` of it |
| `scroll` | 1 in the same vertical direction |
| `goto` | 1 on the same host |
| `keyboard_press` | 1 for the same key |
| `keyboard_type`, `send_msg_to_user` | `text_match: exact`: 1 for the same normalized words; `f1`: word overlap. A `keyboard_type` row with a `bbox` scores 0 unless the reply's `point` hits it like a click |

## Progress rows

A page graph is a set of captured screens joined by their links and scroll steps, so the number of actions from a screen to a target page is known in advance. A progress row stores it: `name: "progress"` with `params.distance` (from this screen), `params.scroll` (`down` and `up`: the distance after each) and `params.boxes` (each link's `bbox` and the `distance` after following it). The reward is 1 for a click or scroll that lowers the distance, else 0: any route that gets closer counts. Of the boxes under a click, the smallest decides; `click_tolerance_px` does not apply. Typing, keys, `goto` and messages score 0.

`competition/data/build_screen_steps.py` writes both kinds of row.

## Configuration

| `environment_kwargs` key | Default | Meaning |
|---|---|---|
| `click_tolerance_px` | `0` | Pixels outside the target box that still count, for clicks and typing points |
| `text_match` | `exact` | `exact` or `f1` |
| `system_prompt` | built in | Replaces the action-format instructions |

## Training

`ScreenStepEnvironment` sets `observes_images`, so `scripts/training/grpo/environmental.py` loads the checkpoint's processor and each training row carries its turn's pixels beside the engine's own prompt ids. Pass `--context_fields screenshot_b64`.

| Requirement | Why |
|---|---|
| A multimodal checkpoint whose processor returns `pixel_values`, `image_position_ids` and `num_soft_tokens_per_image` (Gemma 4) | The one image layout the trainer carries |
| `rollout_backend: vllm` with `--return-tokens-as-token-ids`, and `train_on_sampled_tokens: true` | A client render expands no image tokens |
| The server and the trainer on the same processor settings: with `image_max_soft_tokens: N`, a vLLM server launched with `--mm-processor-kwargs '{"max_soft_tokens": N}'` | An episode whose engine prompt holds another number of image tokens than the trainer expands leaves the batch |

Refused at startup: `use_chunked_grpo_logprobs`, `packed_microbatch_tokens`, `routing_replay: rollout`, `isr_engine_reference`, and context, pipeline, tensor or expert-tensor parallelism.

The image path is covered on CPU with a tiny Gemma 4; it has not run on GPUs against a live server.
