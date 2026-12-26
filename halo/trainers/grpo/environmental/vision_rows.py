"""Pixels beside an image environment's training rows. Each turn's screenshots go through the checkpoint's image
processor and ride with the engine's own prompt ids, which already hold the expanded image tokens. A batch carries them
in TRL's layout (``num_images`` per row, pixel tensors concatenated in row order, ``mm_token_type_ids`` over the ids)
for two processor layouts: Gemma 4's (``pixel_values`` per image, ``image_position_ids``) and Qwen's (``pixel_values``
per patch, a patch grid ``image_grid_thw`` per image)."""

from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
from PIL import Image
from trl.trainer.utils import split_pixel_values_by_grid

from halo.environments.episodes.messages import Message, message_images

_IMAGE_COUNTS_KEY = "num_soft_tokens_per_image"
_POSITIONS_KEY = "image_position_ids"
_GRID_KEY = "image_grid_thw"
_LAYOUT_KEYS = (_POSITIONS_KEY, _GRID_KEY)


class RowImages(NamedTuple):
    """One training row's screenshots as the model takes them: ``layout`` is the per-image tensor beside the pixels,
    named by ``layout_key`` (one row per image either way)."""

    pixel_values: torch.Tensor  # [images, patches, dim] under image_position_ids, [total patches, dim] under the grid
    layout: torch.Tensor  # image_position_ids [images, patches, 2], or image_grid_thw [images, 3]
    layout_key: str


def view_images(messages: Sequence[Message]) -> list[Image.Image]:
    """The images one request carried, in the order the template places them."""
    return [image for message in messages for image in message_images(message.content)]


class ImageRowEncoder:
    """Refuses at construction a processor whose output it cannot lay out (Gemma 4's and Qwen's layouts are carried)."""

    def __init__(self, processor):
        image_processor = getattr(processor, "image_processor", None)
        image_token_id = getattr(processor, "image_token_id", None)
        if image_processor is None or image_token_id is None:
            raise ValueError(
                f"an environment that observes images needs the checkpoint's processor with an image token as "
                f"processing_class, got {type(processor).__name__}"
            )
        self._image_processor = image_processor
        self.image_token_id = int(image_token_id)
        probe = self._process([Image.new("RGB", (64, 64))])
        if _POSITIONS_KEY in probe and _IMAGE_COUNTS_KEY in probe:
            self.layout_key = _POSITIONS_KEY
        elif _GRID_KEY in probe and getattr(image_processor, "merge_size", None):
            self.layout_key = _GRID_KEY
            self._merge_area = int(image_processor.merge_size) ** 2
        else:
            raise ValueError(
                f"image environments train on processors that return pixel_values with either {_POSITIONS_KEY} and "
                f"{_IMAGE_COUNTS_KEY} (Gemma 4) or {_GRID_KEY} and a merge_size (Qwen); {type(image_processor).__name__} "
                f"returns {sorted(probe)}"
            )

    def _process(self, images: list[Image.Image]):
        return self._image_processor(images=images, return_tensors="pt")

    def _image_tokens(self, encoded) -> int:
        """The placeholders the engine's template puts in for these images."""
        if self.layout_key == _POSITIONS_KEY:
            return int(encoded[_IMAGE_COUNTS_KEY].sum())
        return int(encoded[_GRID_KEY].prod(-1).sum()) // self._merge_area

    def encode(
        self, images: list[Image.Image], prompt_ids: Sequence[int], sampled_ids: Sequence[int] = ()
    ) -> RowImages | None:
        """``None`` for a text-only request. Raises ``ValueError`` where the engine's prompt holds another number of
        image tokens than the processor expands these images to (the pixels would score against the wrong tokens), or
        where the policy sampled the image token itself (the forward counts it among the row's image tokens and raises
        on one rank while the others wait in the next collective)."""
        if self.image_token_id in sampled_ids:
            raise ValueError(
                "the policy sampled the image token, which the model's forward would count among the row's image "
                "tokens and fail on: the turn leaves the batch"
            )
        encoded = self._process(images) if images else None
        expected = 0 if encoded is None else self._image_tokens(encoded)
        found = sum(token == self.image_token_id for token in prompt_ids)
        if found != expected:
            raise ValueError(
                f"the engine's prompt holds {found} image tokens and the trainer's processor expands the turn's "
                f"{len(images)} image(s) to {expected}: serve the checkpoint's own processor settings (image resolution "
                f"or soft-token budget differ), or the engine returned a prompt without expanded image tokens"
            )
        if encoded is None:
            return None
        return RowImages(encoded["pixel_values"], encoded[self.layout_key], self.layout_key)


def stack_image_rows(rows: Sequence[RowImages | None], input_ids: torch.Tensor, image_token_id: int) -> dict[str, Any]:
    """The batch's vision inputs, ``rows`` aligned with ``input_ids``' rows; empty when no row holds an image."""
    held = [row for row in rows if row is not None]
    if not held:
        return {}
    return {
        "pixel_values": torch.cat([row.pixel_values for row in held]).to(input_ids.device),
        held[0].layout_key: torch.cat([row.layout for row in held]).to(input_ids.device),
        "num_images": [0 if row is None else len(row.layout) for row in rows],
        "mm_token_type_ids": (input_ids == image_token_id).long(),
    }


def select_image_rows(vision: dict[str, Any], rows: Sequence[int]) -> dict[str, Any]:
    """``vision`` for ``rows``, in that order. Without pixel tensors where none of them holds an image: the model's
    forward cannot reshape an empty one. The per-row cut is TRL's own (``split_pixel_values_by_grid``), which knows
    each layout's row bounds: patches per image under the grid, images otherwise."""
    if not vision:
        return {}
    selected: dict[str, Any] = {"mm_token_type_ids": vision["mm_token_type_ids"][list(rows)]}
    counts = [int(vision["num_images"][row]) for row in rows]
    if not sum(counts):
        return selected
    layout_key = next(key for key in _LAYOUT_KEYS if key in vision)
    per_row = split_pixel_values_by_grid({key: vision[key] for key in ("pixel_values", layout_key, "num_images")})
    for key in ("pixel_values", layout_key):
        selected[key] = torch.cat([per_row[key][row] for row in rows])
    selected["num_images"] = counts
    return selected


class ImageRowScoringMixin:
    """Chunks TRL's full-logits forward itself on an image batch, so a chunk holding no image (a masked or padding row)
    is scored without pixel tensors. Mixed in ahead of ``GRPOTrainer``."""

    def _full_logits_logps(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        compute_aux_loss=False,
        **kwargs,
    ):
        if kwargs.get("pixel_values") is None:
            return super()._full_logits_logps(
                model,
                input_ids,
                attention_mask,
                logits_to_keep,
                batch_size=batch_size,
                compute_entropy=compute_entropy,
                compute_aux_loss=compute_aux_loss,
                **kwargs,
            )
        size = batch_size or input_ids.size(0)
        logps, entropies = [], []
        for start in range(0, input_ids.size(0), size):
            rows = range(start, min(start + size, input_ids.size(0)))
            scored = super()._full_logits_logps(
                model,
                input_ids[start : rows.stop],
                attention_mask[start : rows.stop],
                logits_to_keep,
                compute_entropy=compute_entropy,
                **select_image_rows(kwargs, rows),
            )
            logps.append(scored[0])
            entropies.append(scored[1])
        return torch.cat(logps), torch.cat(entropies) if compute_entropy else None, None
