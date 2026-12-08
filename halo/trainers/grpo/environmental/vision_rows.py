"""Pixels beside an image environment's training rows. Each turn's screenshots go through the checkpoint's image
processor and ride with the engine's own prompt ids, which already hold the expanded image tokens. A batch carries them
in TRL's layout: ``num_images`` per row, the pixel tensors concatenated in row order, ``mm_token_type_ids`` over the
joined ids."""

from collections.abc import Sequence
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, NamedTuple

import torch
from PIL import Image

from halo.environments.episodes.messages import Message, message_images

_IMAGE_COUNTS_KEY = "num_soft_tokens_per_image"
_PIXEL_KEYS = ("pixel_values", "image_position_ids")


class RowImages(NamedTuple):
    """One training row's screenshots as the model takes them."""

    pixel_values: torch.Tensor  # [images, patches, dim]
    image_position_ids: torch.Tensor  # [images, patches, 2]


def view_images(messages: Sequence[Message]) -> list[Image.Image]:
    """The images one request carried, in the order the template places them."""
    return [image for message in messages for image in message_images(message.content)]


class ImageRowEncoder:
    """Refuses at construction a processor whose output it cannot lay out (Gemma 4's layout is the one carried)."""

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
        missing = {*_PIXEL_KEYS, _IMAGE_COUNTS_KEY} - set(self._process([Image.new("RGB", (64, 64))]))
        if missing:
            raise ValueError(
                f"image environments train on processors that return {sorted((*_PIXEL_KEYS, _IMAGE_COUNTS_KEY))} "
                f"(Gemma 4); {type(image_processor).__name__} returns no {sorted(missing)}"
            )

    def _process(self, images: list[Image.Image]):
        return self._image_processor(images=images, return_tensors="pt")

    def encode(self, images: list[Image.Image], prompt_ids: Sequence[int]) -> RowImages | None:
        """``None`` for a text-only request. Raises ``ValueError`` where the engine's prompt holds another number of
        image tokens than the processor expands these images to: the pixels would score against the wrong tokens."""
        encoded = self._process(images) if images else None
        expected = 0 if encoded is None else int(encoded[_IMAGE_COUNTS_KEY].sum())
        found = sum(token == self.image_token_id for token in prompt_ids)
        if found != expected:
            raise ValueError(
                f"the engine's prompt holds {found} image tokens and the trainer's processor expands the turn's "
                f"{len(images)} image(s) to {expected}: serve the checkpoint's own processor settings (image resolution "
                f"or soft-token budget differ), or the engine returned a prompt without expanded image tokens"
            )
        if encoded is None:
            return None
        return RowImages(encoded["pixel_values"], encoded["image_position_ids"])


def stack_image_rows(rows: Sequence[RowImages | None], input_ids: torch.Tensor, image_token_id: int) -> dict[str, Any]:
    """The batch's vision inputs, ``rows`` aligned with ``input_ids``' rows; empty when no row holds an image."""
    held = [row for row in rows if row is not None]
    if not held:
        return {}
    return {
        "pixel_values": torch.cat([row.pixel_values for row in held]).to(input_ids.device),
        "image_position_ids": torch.cat([row.image_position_ids for row in held]).to(input_ids.device),
        "num_images": [0 if row is None else len(row.pixel_values) for row in rows],
        "mm_token_type_ids": (input_ids == image_token_id).long(),
    }


def select_image_rows(vision: dict[str, Any], rows: Sequence[int]) -> dict[str, Any]:
    """``vision`` for ``rows``, in that order. Without pixel tensors where none of them holds an image: the Gemma 4
    forward cannot reshape an empty one."""
    if not vision:
        return {}
    selected: dict[str, Any] = {"mm_token_type_ids": vision["mm_token_type_ids"][list(rows)]}
    counts = [int(vision["num_images"][row]) for row in rows]
    if not sum(counts):
        return selected
    bounds = [0, *accumulate(int(count) for count in vision["num_images"])]
    for key in _PIXEL_KEYS:
        selected[key] = torch.cat([vision[key][bounds[row] : bounds[row + 1]] for row in rows])
    selected["num_images"] = counts
    return selected


def install_vision_feature_cache(model, max_entries: int = 16) -> list:
    """``reuse_vision_features``: memoize the frozen vision tower's features per unique image, keyed on exact
    pixel content. Returns the per-step cache (a list the caller clears at every batch build); installing twice
    on one model returns the cache already in place.

    The wrapper sits on the multimodal model's ``get_image_features`` (the Gemma 4 spelling: a ``vision_tower``
    beside the language model), whose ``pooler_output`` is one tensor per image, so a call resolves hits and
    misses per image and its misses still share one tower pass. Features are stored detached: the installer
    refuses a trainable vision path, so no gradient crossed that boundary before either."""
    inner = model
    for _ in range(3):  # PeftModel -> transformers model -> the multimodal model holding the tower
        if getattr(inner, "vision_tower", None) is not None and callable(getattr(inner, "get_image_features", None)):
            break
        inner = getattr(inner, "model", None)
    if inner is None or getattr(inner, "vision_tower", None) is None:
        raise ValueError(
            "reuse_vision_features needs a model exposing get_image_features beside a vision_tower (Gemma 4); "
            f"got {type(model).__name__}"
        )
    trainable = [
        name
        for owner_name, owner in (
            ("vision_tower", inner.vision_tower),
            ("embed_vision", getattr(inner, "embed_vision", None)),
        )
        if owner is not None
        for name, param in owner.named_parameters()
        if param.requires_grad
    ]
    if trainable:
        raise ValueError(
            f"reuse_vision_features refuses a trainable vision path (its features are cached): {trainable[:3]}"
        )
    existing = getattr(inner.get_image_features, "_halo_vision_cache", None)
    if existing is not None:
        return existing
    unwrapped = inner.get_image_features
    # One entry per unique image: (pixels, positions, features).
    cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _hit(pixels: torch.Tensor, positions: torch.Tensor) -> torch.Tensor | None:
        for cached_pixels, cached_positions, features in cache:
            if (
                cached_pixels.shape == pixels.shape
                and bool(torch.equal(cached_pixels, pixels))
                and bool(torch.equal(cached_positions, positions))
            ):
                return features
        return None

    def get_image_features(pixel_values=None, image_position_ids=None, **kwargs):
        if (
            pixel_values is None
            or image_position_ids is None
            or pixel_values.dim() != 3
            or pixel_values.size(0) != image_position_ids.size(0)
        ):
            return unwrapped(pixel_values=pixel_values, image_position_ids=image_position_ids, **kwargs)
        resolved: list[torch.Tensor | None] = []
        misses: list[int] = []
        for image in range(pixel_values.size(0)):
            features = _hit(pixel_values[image], image_position_ids[image])
            resolved.append(features)
            if features is None:
                misses.append(image)
        if misses:
            computed = unwrapped(
                pixel_values=pixel_values[misses], image_position_ids=image_position_ids[misses], **kwargs
            ).pooler_output
            # Gemma 4's get_image_features splits the pooled features per image with torch.split, which
            # returns a tuple; accept both spellings and nothing else.
            if not isinstance(computed, (list, tuple)) or len(computed) != len(misses):
                raise RuntimeError(
                    "reuse_vision_features: get_image_features returned "
                    f"{type(computed).__name__} of length "
                    f"{len(computed) if isinstance(computed, (list, tuple)) else '?'} for {len(misses)} image(s); "
                    "the cache cannot align its per-image features."
                )
            for image, features in zip(misses, computed, strict=True):
                detached = features.detach()
                resolved[image] = detached
                if len(cache) < max_entries:
                    cache.append(
                        (
                            pixel_values[image].detach().clone(),
                            image_position_ids[image].detach().clone(),
                            detached,
                        )
                    )
        return SimpleNamespace(pooler_output=list(resolved))

    get_image_features._halo_vision_cache = cache
    inner.get_image_features = get_image_features
    return cache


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
