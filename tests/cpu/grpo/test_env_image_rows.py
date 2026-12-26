#!/usr/bin/env python
"""Environmental GRPO on an image environment: each turn's pixels ride beside the engine's own prompt ids through row
building, stacking, TRL's buffer shuffle and the scoring forward. The processor is the Gemma 4 release's and the model a
tiny random-weight Gemma 4, so a score here equals a plain forward of that row alone or the layout is wrong."""

import base64
import inspect
import io
import json
import types
from collections import defaultdict

import numpy as np
import pytest
import torch
from PIL import Image
from trl.trainer.utils import shuffle_sequence_dict, split_pixel_values_by_grid, split_tensor_dict
from trl.trainer.utils import unsplit_pixel_values_by_grid as unsplit

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.episodes.messages import Message, message_images, message_text
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.environments.tasks.screen_step import SCREENSHOT_KEY, ScreenStepEnvironment
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_trainable_vision_tower,
    reject_unsupported_image_environment,
    reject_whole_trajectory_render_of_rewritten_view,
)
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow
from halo.trainers.grpo.environmental.vision_rows import ImageRowEncoder, select_image_rows, stack_image_rows
from tests.common.models import GEMMA4_26B_A4B
from tests.common.offline_grpo_vlm import VLM_PROCESSOR
from tests.common.tiny_models import (
    TINY_MOE_VLM_FAMILIES,
    TINY_QWEN3_5_COMPOSITE_FAMILY,
    TINY_QWEN3_VL_FAMILY,
    tiny_family_model,
)
from tests.common.tiny_processors import tiny_processor
from tests.common.tokenizers import load_cached_processor
from tests.common.world_metrics import attach_world_metrics

CLICK = {"name": "click", "params": {}, "bbox": [10, 10, 20, 20], "width": 160, "height": 100}


@pytest.fixture(scope="module")
def processor():
    return load_cached_processor(GEMMA4_26B_A4B)


def _screenshot(color, size=(160, 100)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG")
    return buffer.getvalue()


def _engine_prompt_ids(processor, messages) -> list[int]:
    """What the server tokenizes: the template's text with each image expanded to the checkpoint's soft tokens."""
    conversation, images = [], []
    for message in messages:
        if isinstance(message.content, str):
            conversation.append({"role": message.role, "content": [{"type": "text", "text": message.content}]})
            continue
        parts = [{"type": "text", "text": message_text(message.content)}]
        for image in message_images(message.content):
            parts.append({"type": "image"})
            images.append(image)
        conversation.append({"role": message.role, "content": parts})
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    return processor(text=text, images=images, add_special_tokens=False)["input_ids"][0]


def _episode(processor, color, task, reply, size=(160, 100)) -> RolloutResult:
    env = ScreenStepEnvironment()
    context = {SCREENSHOT_KEY: base64.b64encode(_screenshot(color, size)).decode(), "answer": json.dumps(CLICK)}
    trajectory = env._reset_single(task, context)
    prompt_ids = _engine_prompt_ids(processor, env.observation_view(trajectory.messages))
    completion = processor.tokenizer(reply, add_special_tokens=False)["input_ids"]
    trajectory.messages.append(Message.assistant(reply, token_ids=completion, prompt_token_ids=list(prompt_ids)))
    return RolloutResult(prompt=task, trajectory=trajectory)


def _trainer(processor):
    trainer = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer._image_rows = ImageRowEncoder(processor)
    trainer._rollout_env = ScreenStepEnvironment()
    trainer._rollout_routing_replay = False
    trainer._rollout_backend = "vllm"
    trainer._batch_errors = BatchBuildFence()
    trainer._warned_once = set()
    trainer.async_config = types.SimpleNamespace(
        rollout_chat_template_kwargs={},
        max_train_row_tokens=None,
        train_on_sampled_tokens=True,
        drop_degenerate_groups=False,
        score_centering_top_k=None,
    )
    trainer._rows_over_cap = 0
    trainer._context_limit = lambda: 100_000
    trainer._metrics = {"train": defaultdict(list)}
    attach_world_metrics(trainer)
    trainer._tokenizer = processor.tokenizer
    trainer.pad_token_id = processor.tokenizer.pad_token_id
    trainer.eos_token_id = processor.tokenizer.eos_token_id
    trainer._is_correction = False
    trainer._use_chunked_grpo_logprobs = False
    trainer._pp_runner = None
    trainer.temperature = 1.0
    trainer._scoring_batch_size = lambda: 1
    trainer.accelerator = types.SimpleNamespace(gather=lambda x: x, unwrap_model=lambda m: m, is_main_process=False)
    return trainer


def _direct_logps(model, processor, row: TurnRow) -> torch.Tensor:
    """The row alone, unpadded, straight through the model."""
    ids = torch.cat([row.prompt_ids, row.completion_ids])[None]
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
    if row.images is not None:
        inputs["pixel_values"] = row.images.pixel_values
        inputs[row.images.layout_key] = row.images.layout
        inputs["mm_token_type_ids"] = (ids == processor.image_token_id).long()
    logits = model(**inputs).logits[0, len(row.prompt_ids) - 1 : -1]
    return logits.float().log_softmax(-1).gather(1, row.completion_ids[:, None]).squeeze(1)


def _assert_rows_score_like_plain_forwards(trainer, model, processor, rows, num_images) -> None:
    """The rows stacked, shuffled and split as a run does, then scored: each equals a plain forward of that row alone,
    and the pixels reach the scores."""
    step = trainer._stack_rows(rows, torch.device("cpu"))
    assert step.vision["num_images"] == num_images
    with torch.no_grad():
        expected = [_direct_logps(model, processor, row) for row in rows]
        order = torch.tensor([2, 0, 3, 1])
        scored = trainer._scored_rows(
            model,
            step.prompt_completion_ids[order],
            step.attention_mask[order],
            step.logits_to_keep,
            order,
            vision=step.vision,
        )
        for row, want in enumerate(expected):
            torch.testing.assert_close(scored[row, : len(want)], want, atol=1e-4, rtol=1e-4)

        # TRL's buffer refill, then each micro-batch scored the way its loss forward calls the scorer.
        batch = {
            "ids": step.prompt_completion_ids,
            "mask": step.attention_mask,
            "row": torch.arange(len(rows)),
            **step.vision,
        }
        torch.manual_seed(3)
        shuffled = shuffle_sequence_dict(split_pixel_values_by_grid(batch))
        for micro in map(unsplit, split_tensor_dict(shuffled, 2)):
            logps, _, _ = trainer._get_per_token_logps_and_entropies(
                model,
                micro["ids"],
                micro["mask"],
                step.logits_to_keep,
                compute_entropy=False,
                **{key: micro[key] for key in step.vision},
            )
            for position, row in enumerate(micro["row"].tolist()):
                torch.testing.assert_close(logps[position, : len(expected[row])], expected[row], atol=1e-4, rtol=1e-4)

        first_image = num_images.index(next(count for count in num_images if count))
        blank = {**step.vision, "pixel_values": torch.zeros_like(step.vision["pixel_values"])}
        unseen = trainer._scored_rows(
            model, step.prompt_completion_ids, step.attention_mask, step.logits_to_keep, None, vision=blank
        )
    assert not torch.allclose(unseen[first_image, : len(expected[first_image])], expected[first_image]), (
        "the screenshot must reach the scores"
    )


def test_screenshot_rows_score_on_gemma4_like_a_plain_forward_after_trls_shuffle_and_split(processor):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], processor.tokenizer).eval()
    trainer = _trainer(processor)
    trainer.model_kwarg_keys = set(inspect.signature(model.forward).parameters)
    results = [
        _episode(processor, (200, 30, 30), "Open the menu", '{"action": {"name": "scroll"}}'),
        _episode(processor, (30, 200, 30), "Search for a lamp on this page", "click", size=(100, 200)),
    ]
    rows = [row for per_episode in trainer._tokenize_step_rows(results) for row in per_episode]
    assert [row.images is not None for row in rows] == [True, True]
    text_ids = torch.tensor(processor.tokenizer("a plain text row", add_special_tokens=False)["input_ids"])
    rows.append(TurnRow(text_ids, text_ids[:2], torch.ones(2, dtype=torch.bool), None, None))
    rows.append(rows[0]._replace(completion_ids=rows[0].completion_ids[:3], loss_mask=rows[0].loss_mask[:3]))

    step = trainer._stack_rows(rows, torch.device("cpu"))
    assert step.vision["num_images"] == [1, 1, 0, 1]
    _assert_rows_score_like_plain_forwards(trainer, model, processor, rows, [1, 1, 0, 1])


QWEN_FAMILIES = {"qwen3_vl": TINY_QWEN3_VL_FAMILY, "qwen3_5": TINY_QWEN3_5_COMPOSITE_FAMILY}


def _qwen_row(processor, encoder, sizes, reply) -> TurnRow:
    """One turn over ``sizes`` images, its prompt ids what the engine returns: the template's text with every image
    expanded to the grid's placeholders."""
    images = [
        Image.fromarray(np.random.RandomState(index).randint(0, 255, (h, w, 3), dtype="uint8"))
        for index, (w, h) in enumerate(sizes)
    ]
    parts = [{"type": "image"} for _ in images] + [{"type": "text", "text": "Describe the image ."}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True
    )
    prompt = processor(text=text, images=images or None, add_special_tokens=False)["input_ids"][0]
    completion = processor.tokenizer(reply, add_special_tokens=False)["input_ids"]
    held = encoder.encode(images, prompt)
    return TurnRow(
        torch.tensor(prompt),
        torch.tensor(completion),
        torch.ones(len(completion), dtype=torch.bool),
        None,
        None,
        images=held,
    )


@pytest.mark.parametrize("family", QWEN_FAMILIES)
def test_qwen_rows_with_zero_one_and_two_images_score_like_a_plain_forward_after_trls_shuffle_and_split(family):
    """Qwen's layout: ``pixel_values`` one row per patch and an ``image_grid_thw`` row per image, so a round of rows
    holding none, one and two images of different sizes is cut by patches, not by images."""
    processor = tiny_processor(VLM_PROCESSOR)
    torch.manual_seed(0)
    model = tiny_family_model(QWEN_FAMILIES[family], processor.tokenizer)
    model.config.image_token_id = processor.image_token_id
    model = model.eval()
    trainer = _trainer(processor)
    trainer.model_kwarg_keys = set(inspect.signature(model.forward).parameters)
    encoder = trainer._image_rows
    assert encoder.layout_key == "image_grid_thw"
    rows = [
        _qwen_row(processor, encoder, [(56, 56)], "click"),
        _qwen_row(processor, encoder, [], "a plain text row"),
        _qwen_row(processor, encoder, [(56, 56), (120, 70)], "scroll down"),
        _qwen_row(processor, encoder, [(100, 40)], "click"),
    ]
    grids = [row.images.layout.tolist() for row in rows if row.images is not None]
    assert len({tuple(map(tuple, grid)) for grid in grids}) == 3, "the images must differ in size"

    _assert_rows_score_like_plain_forwards(trainer, model, processor, rows, [1, 0, 2, 1])


@pytest.mark.parametrize("fault", ["no prompt ids", "other image budget", "no sampled ids", "sampled image token"])
def test_an_episode_whose_pixels_cannot_be_lined_up_leaves_the_batch(processor, fault):
    result = _episode(processor, (10, 10, 10), "Open the menu", "click")
    turn = result.trajectory.messages[-1]
    if fault == "no prompt ids":
        turn.prompt_token_ids = None
    elif fault == "other image budget":
        turn.prompt_token_ids.remove(processor.image_token_id)
    elif fault == "sampled image token":
        turn.token_ids = [*turn.token_ids, processor.image_token_id]
    else:
        turn.token_ids = None

    [[row]] = _trainer(processor)._tokenize_step_rows([result])

    assert row.images is None and not row.loss_mask.any()
    assert result.trajectory.info[EPISODE_INVALID_KEY]


def test_the_encoder_counts_the_engines_image_tokens_against_its_own(processor):
    encoder = ImageRowEncoder(processor)
    image = Image.new("RGB", (160, 100))
    count = int(processor.image_processor(images=[image], return_tensors="pt")["num_soft_tokens_per_image"].sum())

    held = encoder.encode([image], [encoder.image_token_id] * count)

    assert len(held.pixel_values) == len(held.layout) == 1
    assert held.layout_key == "image_position_ids"
    assert encoder.encode([], [1, 2, 3]) is None
    with pytest.raises(ValueError, match="image tokens"):
        encoder.encode([image], [encoder.image_token_id] * (count - 1))
    with pytest.raises(ValueError, match="image tokens"):
        encoder.encode([], [encoder.image_token_id])


def test_a_tokenizer_is_refused_as_the_image_processing_class(processor):
    with pytest.raises(ValueError, match="processor with an image token"):
        ImageRowEncoder(processor.tokenizer)


def test_rows_without_images_are_selected_without_pixel_tensors(processor):
    encoder = ImageRowEncoder(processor)
    image = Image.new("RGB", (160, 100))
    count = int(processor.image_processor(images=[image], return_tensors="pt")["num_soft_tokens_per_image"].sum())
    held = encoder.encode([image], [encoder.image_token_id] * count)
    vision = stack_image_rows([None, held], torch.zeros(2, 4, dtype=torch.long), encoder.image_token_id)

    assert sorted(select_image_rows(vision, [0])) == ["mm_token_type_ids"]
    assert select_image_rows(vision, [1, 0])["num_images"] == [1, 0]
    assert stack_image_rows([None], torch.zeros(1, 4, dtype=torch.long), encoder.image_token_id) == {}


def test_the_default_run_takes_an_image_environment():
    reject_unsupported_image_environment(ScreenStepEnvironment(), AsyncRolloutConfig(), ParallelismConfig())


@pytest.mark.parametrize(
    "overrides, layout, message",
    [
        ({"use_chunked_grpo_logprobs": True}, {}, "use_chunked_grpo_logprobs"),
        ({"rollout_backend": "sglang"}, {}, "rollout_backend"),
        ({"isr_engine_reference": True}, {}, "isr_engine_reference"),
        ({}, {"is_cp_mode": True}, "context or pipeline"),
        ({}, {"is_tp_mode": True}, "tensor or expert-tensor"),
    ],
)
def test_an_image_run_refuses_what_would_score_rows_without_their_pixels(overrides, layout, message):
    defaults = AsyncRolloutConfig()
    config = types.SimpleNamespace(
        rollout_backend=defaults.rollout_backend,
        use_chunked_grpo_logprobs=defaults.use_chunked_grpo_logprobs,
        packed_microbatch_tokens=defaults.packed_microbatch_tokens,
        routing_replay=defaults.routing_replay,
        isr_engine_reference=defaults.isr_engine_reference,
    )
    vars(config).update(overrides)
    flags = dict.fromkeys(("is_cp_mode", "is_pp_mode", "is_tp_mode", "is_expert_tp_mode"), False)

    with pytest.raises(ValueError, match=message):
        reject_unsupported_image_environment(
            ScreenStepEnvironment(), config, types.SimpleNamespace(**{**flags, **layout})
        )


@pytest.mark.parametrize(
    "use_peft, freeze, refused",
    [(False, False, True), (False, True, False), (True, False, False), (True, True, False)],
    ids=["full-fine-tune-trains-tower", "full-fine-tune-frozen-tower", "adapters", "adapters-frozen-tower"],
)
def test_a_full_fine_tune_of_an_image_run_must_freeze_the_vision_tower(use_peft, freeze, refused):
    env = ScreenStepEnvironment()
    if refused:
        with pytest.raises(ValueError, match="freeze_vision_tower"):
            reject_trainable_vision_tower(env, use_peft=use_peft, freeze_vision_tower=freeze)
    else:
        reject_trainable_vision_tower(env, use_peft=use_peft, freeze_vision_tower=freeze)


def test_an_image_environment_needs_per_turn_rows():
    with pytest.raises(ValueError, match="carries screenshots"):
        reject_whole_trajectory_render_of_rewritten_view(ScreenStepEnvironment(), False)
    reject_whole_trajectory_render_of_rewritten_view(ScreenStepEnvironment(), True)


def test_the_encoder_refuses_a_turn_that_sampled_the_image_token_on_either_layout(processor):
    """The forward counts the sampled id among the row's image tokens and raises on one rank: refused before it."""
    image = Image.new("RGB", (160, 100))
    for encoder_processor in (processor, tiny_processor(VLM_PROCESSOR)):
        encoder = ImageRowEncoder(encoder_processor)
        prompt = [encoder.image_token_id] * len(
            [
                t
                for t in encoder_processor(text="x " + encoder_processor.image_token, images=[image])["input_ids"][0]
                if t == encoder.image_token_id
            ]
        )
        assert encoder.encode([image], prompt) is not None
        with pytest.raises(ValueError, match="sampled the image token"):
            encoder.encode([image], prompt, [5, encoder.image_token_id])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
