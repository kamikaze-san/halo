"""PEFT adapter parameters a tuner layer holds beside the module it wraps, the adapters that split a tied embedding
pair, and the LoRA merge reproduced out of place. Rank-local; a sharded fold lives in ``halo.distributed.lora_fold``."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext

import hashlib
import torch
from peft.tuners.lora.layer import Conv1d, Conv2d, Conv3d, Embedding, Linear, LoraLayer, ParamWrapper
from peft.tuners.lora.variants import (
    DoraConv1dVariant,
    DoraConv2dVariant,
    DoraConv3dVariant,
    DoraEmbeddingVariant,
    DoraLinearVariant,
)
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import ModulesToSaveWrapper

from halo.models.introspection.module_tree import embedding_module, find_module_path

# Exact types, as a subclass (torchao, Intel Neural Compressor) overrides the merge.
_FOLDABLE_LORA_LAYERS = (Linear, Embedding, Conv1d, Conv2d, Conv3d, ParamWrapper)

_CONV_LORA_LAYERS = (Conv1d, Conv2d, Conv3d)

# ``id`` of each base tensor a LoRA merge rewrites → the layers folding into it (:func:`lora_fold_targets`).
LoraFolds = dict[int, list[LoraLayer]]


def has_adapter_layers(model: torch.nn.Module) -> bool:
    """Detect injected PEFT layers without mistaking a backbone's own ``lora_`` weights for adapters."""
    return any(isinstance(module, BaseTunerLayer) for module in model.modules())


def tuner_adapter_param_ids(model: torch.nn.Module) -> set[int]:
    """Structural, so a backbone's own ``lora_A`` stays base."""
    adapters: set[int] = set()
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            base = {id(param) for param in module.get_base_layer().parameters()}
            adapters.update(id(param) for param in module.parameters() if id(param) not in base)
    return adapters


def _lora_weight(layer: LoraLayer) -> torch.nn.Parameter:
    return layer.get_param() if isinstance(layer, ParamWrapper) else layer.get_base_layer().weight


def _adapters_to_fold(layer: LoraLayer) -> list[str]:
    """Active ones not merged already (PEFT's ``check_adapters_to_merge``), that this layer carries."""
    merged = set(layer.merged_adapters)
    return [
        adapter
        for adapter in layer.active_adapters
        if adapter not in merged and (adapter in layer.lora_A or adapter in layer.lora_embedding_A)
    ]


def _unfoldable(layer: BaseTunerLayer) -> str | None:
    if type(layer) not in _FOLDABLE_LORA_LAYERS:
        return f"tuner layer {type(layer).__name__}"
    if isinstance(layer, _CONV_LORA_LAYERS) and layer.get_base_layer().groups > 1:
        return f"grouped {type(layer).__name__}"
    variants = [layer.lora_variant[adapter] for adapter in _adapters_to_fold(layer) if adapter in layer.lora_variant]
    foldable = (DoraLinearVariant, DoraEmbeddingVariant, DoraConv1dVariant, DoraConv2dVariant, DoraConv3dVariant)
    unknown = [variant for variant in variants if not isinstance(variant, foldable)]
    return f"{type(unknown[0]).__name__} adapter" if unknown else None


def adapter_base_module(module: torch.nn.Module) -> torch.nn.Module:
    """The module holding the weight ``module`` computes from with its adapters off: a tuner layer's base layer, a
    ``modules_to_save`` wrapper's original, else ``module`` itself."""
    if isinstance(module, BaseTunerLayer):
        return module.get_base_layer()
    if isinstance(module, ModulesToSaveWrapper):
        return module.original_module
    return module


def _computed_weight(module: torch.nn.Module) -> object:
    """What ``module`` computes with: the LoRA layer itself where it folds a delta into its base weight, the active
    ``modules_to_save`` copy's weight, else its base weight."""
    if isinstance(module, LoraLayer) and _adapters_to_fold(module):
        return module
    if isinstance(module, ModulesToSaveWrapper):
        copies = [module.modules_to_save[name] for name in module.active_adapters if name in module.modules_to_save]
        if copies:
            return copies[0].weight
    return adapter_base_module(module).weight


def adapted_tied_embeddings(model: torch.nn.Module) -> dict[str, str]:
    """Module path → role (``input embedding``, ``output head``) of each half of ``model``'s tied embedding pair that an
    adapter makes compute with a weight the other half does not: a LoRA layer adds its delta to one half's weight, a
    ``modules_to_save`` copy replaces it. Empty when the model has no output head, the pair is untied, no adapter
    touches it, or both halves compute with one copy."""
    # The head first: transformers answers None for it where get_input_embeddings raises (CLIPModel, Wav2Vec2Model).
    head = embedding_module(model, "output")
    if head is None:
        return {}
    halves = {"input embedding": embedding_module(model, "input"), "output head": head}
    if halves["input embedding"] is None:
        return {}
    bases = {role: getattr(adapter_base_module(module), "weight", None) for role, module in halves.items()}
    if bases["input embedding"] is None or bases["input embedding"] is not bases["output head"]:
        return {}
    computed = {role: _computed_weight(module) for role, module in halves.items()}
    if computed["input embedding"] is computed["output head"]:
        return {}
    return {find_module_path(model, halves[role]): role for role in halves if computed[role] is not bases[role]}


def lora_adapted_tied_embeddings(model: torch.nn.Module) -> dict[str, str]:
    """The halves :func:`adapted_tied_embeddings` names that a LoRA layer adapts, module path → role; a
    ``modules_to_save`` copy is left out."""
    return {
        path: role
        for path, role in adapted_tied_embeddings(model).items()
        if isinstance(model.get_submodule(path), LoraLayer)
    }


def _reject_lora_on_tied_embeddings(model: torch.nn.Module) -> None:
    lora = lora_adapted_tied_embeddings(model)
    if lora:
        leaves = ", ".join(sorted({path.rpartition(".")[2] for path in lora}))
        raise ValueError(
            f"LoRA adapts the {' and '.join(lora.values())} ({', '.join(lora)}) of a tied embedding pair "
            f"(tie_word_embeddings): training computes the two halves with different weights, but they share one "
            f"base tensor, and the out-of-place fold writes that tensor once, so the folded weights would carry the "
            f"delta in both halves. Remove {leaves} from lora_target_modules. For a merged save "
            f"(merge_expert_lora_on_save), list {leaves} in lora_modules_to_save instead: that save writes the full "
            f"copy and the other half under their own keys and the config untied."
        )


def lora_fold_targets(model: torch.nn.Module) -> LoraFolds:
    """In merge order, keyed by identity, so a weight two modules share gets every delta whichever name lists it. Raises
    for a layer the fold cannot reproduce, and for a LoRA layer on either half of a tied embedding pair, whose delta the
    shared tensor would give the other half too."""
    _reject_lora_on_tied_embeddings(model)
    targets: LoraFolds = {}
    for name, module in model.named_modules():
        if not isinstance(module, BaseTunerLayer):
            continue
        unfoldable = _unfoldable(module)
        if unfoldable:
            raise ValueError(
                f"{name}: {unfoldable} cannot be folded out of place, which is implemented for plain and DoRA "
                f"adapters on {[cls.__name__ for cls in _FOLDABLE_LORA_LAYERS]} only, so its delta would not reach "
                f"the merged weights. Use a plain LoraConfig (use_dora allowed) on unquantized linear, "
                f"embedding or ungrouped conv modules in lora_target_modules."
            )
        adapters = _adapters_to_fold(module)
        if not adapters:
            continue
        if len(adapters) > 1 and any(adapter in module.lora_variant for adapter in adapters):
            raise ValueError(
                f"{name}: folds {len(adapters)} active adapters {adapters}, one with a LoRA variant (DoRA). PEFT's "
                f"merge computes a variant against the layer's base weight with the adapters merged before it taken "
                f"out, where an out-of-place fold hands it the running sum, so the folded weights would differ from "
                f"the merge. Keep one adapter active on the layer (set_adapter), or merge the others into the base "
                f"first."
            )
        targets.setdefault(id(_lora_weight(module)), []).append(module)
        bias = getattr(module.get_base_layer(), "bias", None)
        if bias is not None and any(module.lora_bias.get(adapter) for adapter in adapters):
            targets.setdefault(id(bias), []).append(module)
    return targets


@contextmanager
def adapter_tensors_replaced(
    layer: LoraLayer, adapter: str, replace: Callable[[torch.Tensor], torch.Tensor]
) -> Iterator[None]:
    """``adapter``'s B bias, A and B weights and DoRA magnitude seen through ``replace`` inside the block, as PEFT's
    delta and merge read them."""
    holders = [(layer.lora_A[adapter], "weight"), (layer.lora_B[adapter], "weight"), (layer.lora_B[adapter], "bias")]
    if adapter in layer.lora_variant:
        holders.append((layer.lora_magnitude_vector[adapter], "weight"))
    originals = [(module, name, getattr(module, name)) for module, name in holders]
    for module, name, original in originals:
        if original is not None:
            setattr(module, name, torch.nn.Parameter(replace(original.detach()), requires_grad=False))
    try:
        yield
    finally:
        for module, name, original in originals:
            setattr(module, name, original)


@contextmanager
def _base_weight_replaced(layer: LoraLayer, weight: torch.Tensor) -> Iterator[None]:
    base = layer.get_base_layer()
    original = base.weight
    base.weight = torch.nn.Parameter(weight, requires_grad=False)
    try:
        yield
    finally:
        base.weight = original


def _dither_seed_for_param(param_name: str) -> int:
    """Stable 63-bit CPU RNG seed derived from SHA-256 of ``param_name``."""
    digest = hashlib.sha256(param_name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False) & 0x7FFFFFFFFFFFFFFF


def _dither_u(shape: torch.Size | tuple[int, ...], param_name: str) -> torch.Tensor:
    """Per-element integer thresholds in ``[0, 65536)`` on CPU from SHA-256(``param_name``)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_dither_seed_for_param(param_name))
    return torch.randint(0, 65536, shape, generator=gen, dtype=torch.int32, device="cpu")


@torch.no_grad()
def fixed_dither_bf16(base: torch.Tensor, delta: torch.Tensor, param_name: str) -> torch.Tensor:
    """Round ``base.float() + delta`` to ``bfloat16`` via fixed-dither stochastic rounding on fp32 bits.

    Elements with ``delta == 0`` return ``base`` identically; non-finite values keep ``x.to(torch.bfloat16)``.
    """
    if base.dtype != torch.bfloat16:
        raise ValueError(f"fixed_dither_bf16 requires bfloat16 base tensor, got {base.dtype}")
    if delta.shape != base.shape:
        raise ValueError(f"delta shape {tuple(delta.shape)} != base shape {tuple(base.shape)}")
    delta_f32 = delta.detach().float()
    nonzero = delta_f32 != 0
    if not torch.any(nonzero):
        return base.detach().clone()

    x = base.detach().float() + delta_f32
    bits = x.view(torch.int32)
    low = bits & 0xFFFF
    trunc = bits & ~0xFFFF

    u = _dither_u(base.shape, param_name)
    if bits.device.type != "cpu":
        u = u.to(device=bits.device)

    rounded_bits = torch.where(u < low, trunc + 0x10000, trunc)
    rounded_bf16 = (rounded_bits >> 16).to(torch.int16).view(torch.bfloat16)

    finite = torch.isfinite(x)
    if not torch.all(finite):
        rounded_bf16 = torch.where(finite, rounded_bf16, x.to(torch.bfloat16))
    return torch.where(nonzero, rounded_bf16, base.detach())


def _lora_delta_fp32(layer: LoraLayer, adapter: str) -> torch.Tensor:
    """Exact fp32 LoRA delta for ``Linear`` (matching ``scaling * B_fp32 @ A_fp32``), fallback elsewhere."""
    if isinstance(layer, Linear):
        a = layer.lora_A[adapter].weight.detach().float()
        b = layer.lora_B[adapter].weight.detach().float()
        delta = b @ a
        if layer.fan_in_fan_out:
            delta = delta.T
        return delta * float(layer.scaling[adapter])
    return layer.get_delta_weight(adapter).detach().float()


@torch.no_grad()
def lora_folded(
    param: torch.nn.Parameter,
    layers: list[LoraLayer],
    *,
    base: torch.Tensor | None = None,
    adapter_scope: Callable[[LoraLayer, str], AbstractContextManager[None]] | None = None,
    dither: bool = False,
    param_name: str | None = None,
) -> torch.Tensor:
    """A new tensor holding what PEFT's merge would write into ``param``, starting from ``base`` when given. Every
    adapter's delta is computed inside ``adapter_scope(layer, adapter)``."""
    base_tensor = (param if base is None else base).detach()
    if not dither:
        folded = base_tensor.clone()
        for layer in layers:
            folds_weight = param is _lora_weight(layer)
            for adapter in _adapters_to_fold(layer):
                with adapter_scope(layer, adapter) if adapter_scope else nullcontext():
                    if not folds_weight:
                        if layer.lora_bias.get(adapter):
                            folded += layer.lora_B[adapter].bias * layer.scaling[adapter]
                    elif adapter in layer.lora_variant:
                        # A variant merges from the layer's own base weight, so the running fold stands in for it. Its
                        # merge caches what an unmerge needs, re-caching the adapters merged before it as it merges them
                        # again, and there is no unmerge here.
                        cached = dict(layer._caches)
                        with _base_weight_replaced(layer, folded):
                            folded = layer.lora_variant[adapter].merge_safe(layer, adapter, folded)
                        layer._caches.clear()
                        layer._caches.update(cached)
                    else:
                        delta = layer.get_delta_weight(adapter)
                        # Embedding casts the delta first, as its merge does; the other layers add it in its own dtype.
                        folded += delta.to(folded.dtype) if isinstance(layer, Embedding) else delta
        return folded

    if not param_name:
        raise ValueError("lora_folded(..., dither=True) requires param_name for deterministic dither seeding")
    delta_total: torch.Tensor | None = None
    for layer in layers:
        folds_weight = param is _lora_weight(layer)
        for adapter in _adapters_to_fold(layer):
            with adapter_scope(layer, adapter) if adapter_scope else nullcontext():
                if not folds_weight:
                    if layer.lora_bias.get(adapter):
                        step = layer.lora_B[adapter].bias.detach().float() * float(layer.scaling[adapter])
                    else:
                        continue
                elif adapter in layer.lora_variant:
                    raise ValueError(
                        f"lora_folded(..., dither=True) does not support LoRA variant "
                        f"{type(layer.lora_variant[adapter]).__name__}"
                    )
                else:
                    step = _lora_delta_fp32(layer, adapter)
                delta_total = step if delta_total is None else (delta_total + step)
    if delta_total is None:
        return base_tensor.clone()
    if base_tensor.dtype == torch.bfloat16:
        return fixed_dither_bf16(base_tensor, delta_total, param_name)
    return (base_tensor.float() + delta_total).to(base_tensor.dtype)


def is_conv_lora_layer(layer: LoraLayer) -> bool:
    return isinstance(layer, _CONV_LORA_LAYERS)
