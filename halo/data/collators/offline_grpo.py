"""Offline GRPO batch collation to the layout ``OfflineGRPOTrainer.compute_loss`` expects."""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers import ProcessorMixin
from trl.trainer.utils import pad

from halo.data.chat_render import lacks_emitted_bos
from halo.data.pipeline.preferences import PROMPT_OVERLAP_COLUMN
from halo.data.vlm_render import SEQUENCE_ALIGNED_VISION_KEYS, run_vlm_processor
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.log import info_logger
from halo.runtime.ranks import is_global_main_process

logger = info_logger(__name__)

# Raw reference scores align with completion tokens, independent of the scoring parallelism.
REF_PER_TOKEN_LOGPS_COLUMN = "ref_per_token_logps"


def _group_tensors(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        column: torch.tensor([row[column] for row in features]) for column in ("group_id", "group_size", "advantage")
    }


def _has_reference_rows(features: list[dict[str, Any]]) -> bool:
    """Both layouts require references to match the same raw completion tokens."""
    if not features:
        raise ValueError("Offline GRPO needs at least one row per batch")
    has_reference = REF_PER_TOKEN_LOGPS_COLUMN in features[0]
    for row in features:
        if (REF_PER_TOKEN_LOGPS_COLUMN in row) != has_reference:
            raise ValueError("Offline GRPO cannot mix rows with and without reference log-probs")
        if has_reference:
            values, tokens = row[REF_PER_TOKEN_LOGPS_COLUMN], row["completion_input_ids"]
            if len(values) != len(tokens):
                raise ValueError(
                    f"{REF_PER_TOKEN_LOGPS_COLUMN} holds {len(values)} values for a completion of "
                    f"{len(tokens)} tokens; the raw reference must match tokenization: scores must be "
                    "one per completion token under the run's own length caps."
                )
    return has_reference


@dataclass
class OfflineGRPODataCollatorWithPadding:
    """Pads to the batch's max length, prompts left-padded."""

    pad_token_id: int = 0

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        prompt_input_ids = []
        completion_input_ids = []
        substituted_completion: list[bool] = []
        ref_logps: list[torch.Tensor] = []
        has_ref_logps = _has_reference_rows(features)

        for example in features:
            # Never empty: the trainer's tokenize map refuses a prompt with no tokens.
            prompt_input_ids.append(torch.tensor(example["prompt_input_ids"], dtype=torch.long))

            comp_ids = example["completion_input_ids"]
            substituted_completion.append(not comp_ids)
            if has_ref_logps:
                values = example[REF_PER_TOKEN_LOGPS_COLUMN]
                ref_logps.append(torch.tensor(values or [0.0], dtype=torch.float32))
            if not comp_ids:
                if is_global_main_process():
                    logger.warning("Empty completion_input_ids found, using pad token")
                comp_ids = [self.pad_token_id]
            completion_input_ids.append(torch.tensor(comp_ids, dtype=torch.long))

        prompt_attention_mask = [torch.ones_like(input_ids) for input_ids in prompt_input_ids]
        # A substituted row is masked out: the pad token stands in for a completion the policy never
        # produced, so training it would reinforce that token at this row's advantage.
        completion_attention_mask = [
            torch.zeros_like(input_ids) if substituted else torch.ones_like(input_ids)
            for input_ids, substituted in zip(completion_input_ids, substituted_completion, strict=True)
        ]

        output = {
            "prompt_input_ids": pad(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"),
            "prompt_attention_mask": pad(prompt_attention_mask, padding_value=0, padding_side="left"),
            "completion_input_ids": pad(completion_input_ids, padding_value=self.pad_token_id),
            "completion_attention_mask": pad(completion_attention_mask, padding_value=0),
            **_group_tensors(features),
        }
        if has_ref_logps:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = pad(ref_logps, padding_value=0)

        return output


@dataclass
class OfflineGRPOVLMDataCollatorWithPadding(OfflineGRPODataCollatorWithPadding):
    """Image groups. The prompt arrives as text plus PIL images, and the processor runs here, once per batch, so no pixel
    tensor is stored in the dataset. Prompts left-pad and completions right-pad exactly as in the text collator; the
    processor's extra tensors ride along: row-major ones (``pixel_values``, ``image_position_ids``, ...) as they come, and
    the sequence-aligned ones (``mm_token_type_ids``) left-padded over the prompt and zero-extended over the completion
    so they stay 1:1 with the joined row the trainer scores. A prompt is never truncated (cutting expanded image
    placeholders would desync them from the pixels): an over-length one raises."""

    processor: ProcessorMixin | None = None
    max_prompt_length: int | None = None

    def __post_init__(self):
        if self.processor is None:
            raise ValueError("OfflineGRPOVLMDataCollatorWithPadding requires a processor.")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        tokenizer = self.processor.tokenizer
        # One call for the batch: a processor that pads images to the batch's largest cannot be concatenated per row.
        encoded = run_vlm_processor(
            self.processor,
            [feature["prompt_text"] for feature in features],
            [feature.get("images") or [] for feature in features],
            padding=True,
        )
        real_tokens = encoded["attention_mask"].bool()
        enriched: list[dict[str, Any]] = []
        sequence_aligned: dict[str, list[torch.Tensor]] = {}
        for row, feature in enumerate(features):
            row_ids = encoded["input_ids"][row][real_tokens[row]]
            prompt_length = row_ids.size(0) - feature[PROMPT_OVERLAP_COLUMN]
            prompt_ids = row_ids[:prompt_length].tolist()
            bos_prepended = lacks_emitted_bos(prompt_ids, tokenizer)
            if bos_prepended:  # run_vlm_processor adds no specials: restored as on the text path
                prompt_ids = [tokenizer.bos_token_id, *prompt_ids]
            if self.max_prompt_length is not None and len(prompt_ids) > self.max_prompt_length:
                raise ValueError(
                    f"VLM prompt expands to {len(prompt_ids)} tokens, over max_prompt_length={self.max_prompt_length}. "
                    f"VLM prompts cannot be truncated (cutting expanded image placeholder tokens desyncs them from "
                    f"pixel_values); raise max_prompt_length or pre-filter over-length rows."
                )
            enriched.append({**feature, "prompt_input_ids": prompt_ids})
            for key in encoded:
                if key in SEQUENCE_ALIGNED_VISION_KEYS:
                    aligned = encoded[key][row][real_tokens[row]][:prompt_length]
                    if bos_prepended:  # keep 1:1 with prompt_input_ids (BOS is a text position: 0)
                        aligned = torch.cat([aligned.new_zeros(1), aligned])
                    sequence_aligned.setdefault(key, []).append(aligned)
        output = super().__call__(enriched)
        completion_width = output["completion_input_ids"].size(1)
        for key, value in encoded.items():
            if key not in ("input_ids", "attention_mask") and key not in SEQUENCE_ALIGNED_VISION_KEYS:
                output[key] = value
        for key, values in sequence_aligned.items():
            output[key] = F.pad(pad(values, padding_value=0, padding_side="left"), (0, completion_width), value=0)
        return output


@dataclass
class OfflineGRPOCPDataCollatorWithPadding:
    """Right-pad whole rows so CP attention never sees a pad before a real token; the labels and the optional
    reference grid are indexed by the target token's position in ``input_ids``."""

    pad_token_id: int = 0
    cp_size: int = 1

    def __post_init__(self):
        if self.cp_size < 1:
            raise ValueError(f"cp_size must be positive, got {self.cp_size}")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        has_reference = _has_reference_rows(features)

        rows: list[list[int]] = []
        labels: list[list[int]] = []
        references: list[list[float]] = []
        for row in features:
            prompt = row["prompt_input_ids"]
            completion = row["completion_input_ids"]
            rows.append([*prompt, *(completion or [self.pad_token_id])])
            labels.append(
                [LABEL_IGNORE_INDEX] * len(prompt) + (list(completion) if completion else [LABEL_IGNORE_INDEX])
            )
            if has_reference:
                values = row[REF_PER_TOKEN_LOGPS_COLUMN]
                references.append([0.0] * len(prompt) + list(values or [0.0]))

        width = max(len(row) for row in rows)
        width = max(self.cp_size, ((width + self.cp_size - 1) // self.cp_size) * self.cp_size)
        token_rows = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(token_rows)
        target_rows = torch.full_like(token_rows, LABEL_IGNORE_INDEX)
        reference_rows = torch.zeros((len(rows), width), dtype=torch.float32) if has_reference else None
        for index, (tokens, targets) in enumerate(zip(rows, labels, strict=True)):
            token_rows[index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            target_rows[index, : len(targets)] = torch.tensor(targets, dtype=torch.long)
            attention[index, : len(tokens)] = 1
            if not features[index]["completion_input_ids"]:
                attention[index, len(features[index]["prompt_input_ids"])] = 0
            if reference_rows is not None:
                reference_rows[index, : len(references[index])] = torch.tensor(references[index], dtype=torch.float32)

        output = {
            "input_ids": token_rows,
            "attention_mask": attention,
            "labels": target_rows,
            **_group_tensors(features),
        }
        if reference_rows is not None:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = reference_rows
        return output
