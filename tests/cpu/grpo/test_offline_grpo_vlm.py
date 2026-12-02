#!/usr/bin/env python
"""Offline GRPO on images: the group rows, the collator's tensors and the scorer's pass-through to the model, which a GPU
test cannot cheaply pin. The stub processor expands each image placeholder to four pad tokens, left-pads the batch and
emits Gemma-style extras: row-major ``pixel_values`` (fill value = the image's width, so patch order shows) and the
sequence-aligned ``mm_token_type_ids``."""

import contextlib
import re
import types

import pytest
import torch
from datasets import Dataset
from PIL import Image
from torch import nn

from halo.data.collators.offline_grpo import OfflineGRPOVLMDataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from halo.trainers.grpo.offline.group_rows import (
    VLM_OFFLINE_GRPO_FEATURES,
    split_vlm_offline_grpo_row,
    tokenize_vlm_offline_grpo_rows,
)
from halo.trainers.grpo.offline.offline_rules import reject_offline_vlm_options
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer, vision_scoring_kwargs
from tests.common.models import GEMMA4_26B_A4B
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.tokenizers import load_cached_processor

IMAGE_TOKEN = "<image>"
IMAGE_PAD_TOKEN = "<imgpad>"
PATCHES_PER_IMAGE = 4
PATCH_DIM = 8
EOS_ID = 2
PAD_ID = 0
METHOD = "z_norm"


class StubTokenizer:
    """Whitespace tokenizer with special image tokens and a growable vocab."""

    bos_token_id = None
    eos_token_id = EOS_ID
    pad_token_id = PAD_ID

    def __init__(self):
        self.vocab = {IMAGE_TOKEN: 5, IMAGE_PAD_TOKEN: 6}
        self._next_id = 10

    def _encode(self, text):
        ids = []
        for part in re.split(rf"({re.escape(IMAGE_TOKEN)}|{re.escape(IMAGE_PAD_TOKEN)})", text):
            if not part:
                continue
            if part in (IMAGE_TOKEN, IMAGE_PAD_TOKEN):
                ids.append(self.vocab[part])
                continue
            for token in part.split():
                if token not in self.vocab:
                    self.vocab[token] = self._next_id
                    self._next_id += 1
                ids.append(self.vocab[token])
        return ids

    def __call__(self, text, add_special_tokens=False, **kwargs):
        return {"input_ids": self._encode(text)}

    def decode(self, ids):
        reverse = {v: k for k, v in self.vocab.items()}
        return " ".join(reverse.get(i, f"t{i}") for i in ids)

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        assert not tokenize
        rendered = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = " ".join(IMAGE_TOKEN if p.get("type") == "image" else p.get("text") or "" for p in content)
            rendered.append(f"[{message['role']}] {content} [end]\n")
        return "".join(rendered)


class StubProcessor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        return self.tokenizer.apply_chat_template(messages, tokenize=tokenize, **kwargs)

    def _expand(self, text, images):
        image_id, pad_id = self.tokenizer.vocab[IMAGE_TOKEN], self.tokenizer.vocab[IMAGE_PAD_TOKEN]
        expanded, placeholders = [], 0
        for token_id in self.tokenizer(text)["input_ids"]:
            if token_id == image_id:
                expanded.extend([pad_id] * PATCHES_PER_IMAGE)
                placeholders += 1
            else:
                expanded.append(token_id)
        if placeholders != len(images):
            raise ValueError(f"{placeholders} image placeholders but {len(images)} images")
        return expanded

    def __call__(self, text, images=None, return_tensors="pt", add_special_tokens=True, padding=False, **kwargs):
        assert return_tensors == "pt" and add_special_tokens is False
        texts = [text] if isinstance(text, str) else text
        row_images = images or [[] for _ in texts]
        rows = [self._expand(row, row_image) for row, row_image in zip(texts, row_images, strict=True)]
        width = max(len(row) for row in rows)
        pad_id = self.tokenizer.vocab[IMAGE_PAD_TOKEN]
        out = {
            "input_ids": torch.tensor([[PAD_ID] * (width - len(r)) + r for r in rows], dtype=torch.long),
            "attention_mask": torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], dtype=torch.long),
            "mm_token_type_ids": torch.tensor(
                [[0] * (width - len(r)) + [int(t == pad_id) for t in r] for r in rows], dtype=torch.long
            ),
        }
        flat = [image for row_image in row_images for image in row_image]
        if flat:
            out["pixel_values"] = torch.cat(
                [torch.full((PATCHES_PER_IMAGE, PATCH_DIM), float(image.size[0])) for image in flat], dim=0
            )
        return out


def _processor():
    return StubProcessor(StubTokenizer())


def _group(
    prompt_words="What now", completions=("click A", "click B", "scroll down"), rewards=(1.0, 0.0, 0.0), width=7
):
    """One stored group as a dataset batch row: a screenshot prompt, completions, rewards."""
    return {
        "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_words}]}],
        "completions": [[{"role": "assistant", "content": text}] for text in completions],
        "rewards": list(rewards),
        "images": [Image.new("RGB", (width, 5))],
    }


def _batch(*groups):
    return {key: [group[key] for group in groups] for key in groups[0]}


def _rows(*groups, **overrides):
    kwargs = {
        "processing_class": _processor(),
        "max_completion_length": None,
        "advantage_method": METHOD,
        "best_completion_emphasis": 0.0,
        "eos_token_ids": frozenset({EOS_ID}),
    }
    kwargs.update(overrides)
    return tokenize_vlm_offline_grpo_rows(_batch(*groups), list(range(len(groups))), **kwargs)


def test_each_completion_becomes_a_row_with_the_shared_prompt_images_and_its_group_advantage():
    columns = _rows(_group())

    assert set(columns) == set(VLM_OFFLINE_GRPO_FEATURES)
    assert len(columns["completion_input_ids"]) == 3
    assert columns["group_id"] == [0, 0, 0] and columns["group_size"] == [3, 3, 3]
    assert columns["advantage"] == pytest.approx(compute_group_advantages([1.0, 0.0, 0.0], METHOD, 0.0))
    # The prompt keeps its placeholder as text, the image rides along once per completion row (no pixels stored).
    assert all(text.count(IMAGE_TOKEN) == 1 for text in columns["prompt_text"])
    assert all(len(images) == 1 and images[0].size == (7, 5) for images in columns["images"])
    assert not any("pixel" in key for key in columns)
    # Completions end on the closing token the template names.
    assert all(ids and ids[-1] == EOS_ID for ids in columns["completion_input_ids"])


def test_the_prepared_columns_fit_the_pinned_schema_so_pil_images_survive_the_arrow_round_trip():
    columns = _rows(_group(), _group(width=9, rewards=(0.0, 1.0, 0.0)))

    dataset = Dataset.from_dict(columns, features=VLM_OFFLINE_GRPO_FEATURES)

    assert len(dataset) == 6
    assert dataset[3]["images"][0].size == (9, 5)
    assert dataset["group_id"] == [0, 0, 0, 1, 1, 1]


def test_a_completion_carrying_an_image_is_refused_and_names_the_row():
    group = _group()
    group["completions"][1] = [
        {
            "role": "assistant",
            "content": [{"type": "image", "image": Image.new("RGB", (3, 3))}, {"type": "text", "text": "x"}],
        }
    ]

    with pytest.raises(ValueError, match=r"Offline GRPO row 0 carries images inside completion 1"):
        _rows(group)


def test_a_reward_count_that_does_not_match_the_completions_is_refused():
    with pytest.raises(ValueError, match="3 completions but 2 rewards"):
        _rows(_group(rewards=(1.0, 0.0)))


def test_degenerate_groups_are_dropped_only_on_request():
    alike, mixed = _group(rewards=(1.0, 1.0, 1.0)), _group(rewards=(1.0, 0.0, 0.0))

    assert _rows(alike, mixed, drop_degenerate_groups=True)["group_id"] == [1, 1, 1]
    assert _rows(alike, mixed)["group_id"] == [0, 0, 0, 1, 1, 1]


def test_the_image_column_may_be_named_image_and_a_text_only_group_has_no_images():
    plain = {
        "prompt": [{"role": "user", "content": "no picture here"}],
        "completions": [[{"role": "assistant", "content": "ok"}], [{"role": "assistant", "content": "fine"}]],
        "rewards": [1.0, 0.0],
    }
    history, images, completions = split_vlm_offline_grpo_row(plain["prompt"], plain["completions"], None, "row")
    assert images == [] and len(completions) == 2 and history[0]["role"] == "user"


def _collated(groups, **collator_args):
    dataset = Dataset.from_dict(
        _rows(*groups), features=VLM_OFFLINE_GRPO_FEATURES
    )  # through arrow, as the trainer's map hands them over
    collator = OfflineGRPOVLMDataCollatorWithPadding(pad_token_id=PAD_ID, processor=_processor(), **collator_args)
    return collator([dataset[i] for i in range(len(dataset))])


def test_the_collator_pads_text_as_before_and_carries_the_image_tensors_row_major():
    groups = [_group(prompt_words="short", width=7), _group(prompt_words="a much longer question here", width=11)]
    batch = _collated(groups)

    rows = 6
    assert batch["prompt_input_ids"].shape[0] == rows and batch["completion_input_ids"].shape[0] == rows
    # Rows 0-2 share the first prompt, rows 3-5 the second; the shorter prompt is left-padded.
    assert (batch["prompt_attention_mask"][0] == 0).sum() > (batch["prompt_attention_mask"][3] == 0).sum()
    assert batch["prompt_input_ids"][0, 0] == PAD_ID
    # One image per row, in row order: pixel fill values are the image widths.
    assert batch["pixel_values"].shape == (rows * PATCHES_PER_IMAGE, PATCH_DIM)
    assert batch["pixel_values"][::PATCHES_PER_IMAGE, 0].tolist() == [7.0] * 3 + [11.0] * 3
    assert batch["advantage"].shape == (rows,) and batch["group_size"].tolist() == [3] * rows


def test_the_sequence_aligned_token_types_cover_the_joined_row_and_mark_exactly_the_image_pad_tokens():
    batch = _collated([_group(prompt_words="short"), _group(prompt_words="a much longer question here")])

    joined_ids = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1)
    types_ = batch["mm_token_type_ids"]

    assert types_.shape == joined_ids.shape
    pad_id = StubTokenizer().vocab[IMAGE_PAD_TOKEN]
    # The marker sits on every image pad token and nowhere else, after the left padding moved the prompt right, and the
    # completion region is zero.
    assert torch.equal(types_.bool(), joined_ids == pad_id)
    assert types_[:, batch["prompt_input_ids"].shape[1] :].sum() == 0
    assert types_.sum(dim=1).tolist() == [PATCHES_PER_IMAGE] * 6


def test_an_over_length_prompt_raises_instead_of_being_truncated():
    with pytest.raises(ValueError, match="cannot be truncated"):
        _collated([_group()], max_prompt_length=3)


def test_the_collator_needs_a_processor():
    with pytest.raises(ValueError, match="requires a processor"):
        OfflineGRPOVLMDataCollatorWithPadding(pad_token_id=PAD_ID)


# --- the scorer -------------------------------------------------------------------------------------------------


class TinyVisionLM(nn.Module):
    """Logits depend on the pixels: every position flagged by ``mm_token_type_ids`` gets its row's pooled patch vector."""

    vocab, hidden = 40, 6

    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.embed, self.vision = nn.Embedding(self.vocab, self.hidden), nn.Linear(PATCH_DIM, self.hidden)
        self.head = nn.Linear(self.hidden, self.vocab)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=0, pixel_values=None, mm_token_type_ids=None):
        hidden = self.embed(input_ids)
        if pixel_values is not None:
            per_image = self.vision(pixel_values.view(input_ids.size(0), PATCHES_PER_IMAGE, PATCH_DIM).mean(dim=1))
            hidden = hidden + mm_token_type_ids.unsqueeze(-1).to(hidden.dtype) * per_image[:, None, :]
        # A running mean over the prefix stands in for attention: later positions see the image positions before them.
        hidden = hidden.cumsum(dim=1) / torch.arange(1, hidden.size(1) + 1).view(1, -1, 1)
        logits = self.head(hidden)
        return types.SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)


def _scoring_host(chunked=False):
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._use_chunked_grpo_logprobs = chunked
    trainer._pp_runner = None
    trainer.temperature = 1.0
    return trainer


def _joined(batch):
    return OfflineGRPOTrainer._joined_rows(batch)


def test_pixels_reach_the_model_and_change_the_scored_log_probs():
    batch = _collated([_group(width=7)])
    other = _collated([_group(width=13)])
    model, host = TinyVisionLM(), _scoring_host()
    ids, mask, keep = _joined(batch)

    with_pixels = host._get_per_token_logps(model, ids, mask, keep, **vision_scoring_kwargs(batch))
    other_pixels = host._get_per_token_logps(model, ids, mask, keep, **vision_scoring_kwargs(other))
    dropped = host._get_per_token_logps(model, ids, mask, keep)

    assert with_pixels.shape == (3, keep)
    assert not torch.allclose(with_pixels, other_pixels), "a different screenshot must change the scores"
    assert not torch.allclose(with_pixels, dropped), "dropping the screenshot must change the scores"


def test_a_text_batch_forwards_no_vision_kwargs_so_text_runs_call_the_scorer_as_before():
    text_batch = {
        "prompt_input_ids": torch.ones(2, 3, dtype=torch.long),
        "prompt_attention_mask": torch.ones(2, 3, dtype=torch.long),
        "completion_input_ids": torch.ones(2, 2, dtype=torch.long),
        "completion_attention_mask": torch.ones(2, 2, dtype=torch.long),
        "group_id": torch.zeros(2, dtype=torch.long),
        "group_size": torch.full((2,), 2),
        "advantage": torch.zeros(2),
    }
    assert vision_scoring_kwargs(text_batch) == {}
    assert set(vision_scoring_kwargs(_collated([_group()]))["vision"]) == {"pixel_values", "mm_token_type_ids"}


def test_the_chunked_sweep_refuses_image_rows_instead_of_dropping_the_pixels():
    batch = _collated([_group()])
    ids, mask, keep = _joined(batch)

    with pytest.raises(ValueError, match="full-logits scoring path"):
        _scoring_host(chunked=True)._get_per_token_logps(
            TinyVisionLM(), ids, mask, keep, **vision_scoring_kwargs(batch)
        )


class _Policy(nn.Module):
    """Stands for a PEFT policy: ``disable_adapter`` is the live reference's context manager."""

    def disable_adapter(self):
        return contextlib.nullcontext()


def test_the_loss_scores_policy_and_reference_on_the_same_pixels():
    batch = _collated([_group()])
    seen = []

    def per_token_logps(model, input_ids, attention_mask, logits_to_keep, vision=None):
        seen.append((model, sorted(vision or {})))
        return torch.zeros(input_ids.size(0), logits_to_keep)

    reference = object()
    host = types.SimpleNamespace(
        model=None,
        _live_min_log_prob=None,
        beta=0.1,
        _precompute_reference=False,
        parallelism_config=ParallelismConfig(),
        ref_model=reference,
        accelerator=types.SimpleNamespace(unwrap_model=lambda model: model),
        _get_per_token_logps=per_token_logps,
        _joined_rows=OfflineGRPOTrainer._joined_rows,
        _token_objective=lambda logps, advantages, ref_logps, floor: (logps, {}),
        _record_sign_metrics=lambda *args: None,
        loss_type="grpo",
        max_completion_length=None,
    )
    host._reference_policy = types.MethodType(LogprobScoringMixin._reference_policy, host)

    policy = _Policy()
    OfflineGRPOTrainer._compute_loss_inner(host, policy, batch)

    assert [vision for _, vision in seen] == [["mm_token_type_ids", "pixel_values"]] * 2
    assert seen[0][0] is policy and seen[1][0] is reference


def test_a_real_gemma4_forward_scores_the_collated_batch_and_the_screenshot_moves_the_log_probs():
    """The release's processor and Gemma4ForConditionalGeneration (tiny, random weights) at the trainer's scoring seam:
    the collator's ``pixel_values``, ``image_position_ids`` and ``mm_token_type_ids`` are exactly what the model takes."""
    processor = load_cached_processor(GEMMA4_26B_A4B)
    tokenizer = processor.tokenizer
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], tokenizer).eval()
    group = _group(prompt_words="What now", completions=("click A", "done"), rewards=(1.0, 0.0))
    group["images"] = [Image.new("RGB", (96, 64), (200, 30, 30))]
    columns = tokenize_vlm_offline_grpo_rows(
        _batch(group),
        [0],
        processing_class=processor,
        max_completion_length=None,
        advantage_method=METHOD,
        best_completion_emphasis=0.0,
        eos_token_ids=frozenset({tokenizer.eos_token_id}),
    )
    dataset = Dataset.from_dict(columns, features=VLM_OFFLINE_GRPO_FEATURES)
    batch = OfflineGRPOVLMDataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id, processor=processor)(
        [dataset[0], dataset[1]]
    )
    ids, mask, keep = _joined(batch)
    vision = vision_scoring_kwargs(batch)
    assert set(vision["vision"]) == {"pixel_values", "image_position_ids", "mm_token_type_ids"}

    host = _scoring_host()
    with torch.no_grad():
        scored = host._get_per_token_logps(model, ids, mask, keep, **vision)
        blank = {"vision": {**vision["vision"], "pixel_values": torch.zeros_like(vision["vision"]["pixel_values"])}}
        scored_blank = host._get_per_token_logps(model, ids, mask, keep, **blank)

    assert scored.shape == (2, keep) and torch.isfinite(scored).all()
    assert not torch.allclose(scored, scored_blank), "the screenshot must reach the model's scores"


@pytest.mark.parametrize(
    "parallel, chunked, precompute, message",
    [
        ({"is_cp_mode": True}, False, False, "context parallelism"),
        ({"is_pp_mode": True}, False, False, "pipeline parallelism"),
        ({}, True, False, "use_chunked_grpo_logprobs"),
        ({}, False, True, "run-start reference sweep"),
    ],
)
def test_an_image_run_refuses_the_layouts_that_would_drop_the_pixels(parallel, chunked, precompute, message):
    args = types.SimpleNamespace(use_chunked_grpo_logprobs=chunked)
    layout = types.SimpleNamespace(**{"is_cp_mode": False, "is_pp_mode": False, **parallel})

    with pytest.raises(ValueError, match=message):
        reject_offline_vlm_options(args, layout, precompute_reference=precompute)


def test_a_plain_image_run_is_accepted():
    layout = types.SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
    reject_offline_vlm_options(
        types.SimpleNamespace(use_chunked_grpo_logprobs=False), layout, precompute_reference=False
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
