"""Async environmental GRPO trainer: multi-turn rollouts from Ray actors over vLLM or SGLang, weights synced
back over NCCL. No CP (``logits_to_keep`` and global log-prob sums)."""

from typing import Any

import torch
from trl import GRPOTrainer
from trl.extras.profiling import profiling_context

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.diagnostics.phase_timers import Phase
from halo.diagnostics.step_profile import maybe_install_step_profiler
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.messages import task_prompt
from halo.environments.episodes.reasoning_effort import resolve_reasoning_effort, stable_reasoning_effort
from halo.environments.rollout_config import RANDOM_REASONING_EFFORT, resolve_rollout_stop_token_ids
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.backend_setup import install_per_call_sdpa_backend
from halo.models.introspection.context_window import is_bounded_length
from halo.models.introspection.unwrapping import unwrap_framework_wrappers
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.environmental.async_rollouts import AsyncRolloutMixin
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_answerless_datasets,
    reject_inert_reasoning_terms,
    reject_negative_reward_terms_under_maxrl,
    reject_off_policy_mask_threshold,
    reject_open_ended_tool_turns,
    reject_straddling_eval_groups,
    reject_straddling_train_groups,
    reject_unread_grpo_knobs,
    reject_unresolved_forced_closes,
    reject_unsupported_image_environment,
    reject_unsupported_score_centering,
    reject_unverified_carried_reasoning,
    reject_vespo_loss,
    reject_whole_trajectory_render_of_rewritten_view,
)
from halo.trainers.grpo.environmental.loss.centered_scoring import ScoreCenteringMixin
from halo.trainers.grpo.environmental.loss.importance_sampling import ImportanceSamplingMixin
from halo.trainers.grpo.environmental.loss.loss_forward_weights import LossForwardImportanceMixin
from halo.trainers.grpo.environmental.packed_rounds import PackedMicrobatchMixin
from halo.trainers.grpo.environmental.reasoning import ReasoningBudgetMixin, reasoning_token_counts
from halo.trainers.grpo.environmental.rollout_metrics import RolloutMetricsMixin
from halo.trainers.grpo.environmental.routing_replay import RoutingReplayMixin
from halo.trainers.grpo.environmental.row_order import LengthOrderedRowsMixin
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence, StepBatchMixin
from halo.trainers.grpo.environmental.tool_call_watch import ToolCallParserWatch, build_tool_call_watch
from halo.trainers.grpo.environmental.trajectory_tokenize import TrajectoryTokenizeMixin
from halo.trainers.grpo.environmental.vision_rows import (
    ImageRowEncoder,
    ImageRowScoringMixin,
    install_vision_feature_cache,
    select_image_rows,
)
from halo.trainers.grpo.grpo_rules import (
    reject_conflicting_maxrl,
    reject_inert_std_floor,
    reject_unbalanceable_token_mass,
)
from halo.trainers.grpo.logprob_scoring import ChunkedGRPOLogprobsMixin, ProtectedTokenEntropyMixin
from halo.trainers.grpo.on_policy import GenerationRoundMixin, OnPolicyGRPOInitMixin
from halo.trainers.grpo.phase_timing import PhaseTimedMixin
from halo.trainers.grpo.rollout.completions_logging import DecoupledCompletionsLogMixin, unbounded_completion_logs
from halo.trainers.grpo.row_span_stash import RowSpanStashMixin
from halo.trainers.metrics.token_metrics import effective_loss_mask
from halo.trainers.metrics.world_metrics import WorldMetrics


def _resolve_environment_spec(environment_config, environment_cls, environment_kwargs) -> tuple[Any, dict]:
    if environment_config is not None:
        return environment_config.environment_type, environment_config.to_env_config()
    if environment_cls is not None:
        if not (isinstance(environment_cls, type) and issubclass(environment_cls, EnvironmentBase)):
            raise TypeError(
                f"environment_cls must be a subclass of EnvironmentBase, got {environment_cls}. "
                "Ensure your environment class inherits from halo.environments.environment_base.EnvironmentBase."
            )
        return (environment_cls, environment_kwargs or {}), {}
    raise ValueError(
        "Either environment_config (EnvironmentConfig from YAML) or "
        "environment_cls (custom EnvironmentBase subclass) is required."
    )


def placeholder_reward_func(prompts, _completions, **_kwargs) -> list[float]:
    """``GRPOTrainer``'s required reward function; the environment's rewards go straight into the batch."""
    return [0.0] * len(prompts)


class DistributedAsyncEnvironmentalGRPOTrainer(
    OnPolicyGRPOInitMixin,
    StepBatchMixin,
    PackedMicrobatchMixin,
    LengthOrderedRowsMixin,
    ImportanceSamplingMixin,
    ReasoningBudgetMixin,
    RoutingReplayMixin,
    AsyncRolloutMixin,
    RolloutMetricsMixin,
    TrajectoryTokenizeMixin,
    GenerationRoundMixin,
    LossForwardImportanceMixin,
    ScoreCenteringMixin,
    PhaseTimedMixin,
    ProtectedTokenEntropyMixin,
    ChunkedGRPOLogprobsMixin,
    RowSpanStashMixin,
    DecoupledCompletionsLogMixin,
    ImageRowScoringMixin,
    DistributedTrainerMixin,
    GRPOTrainer,
):
    """Its environment is given as ``environment_config`` or ``environment_cls`` + ``environment_kwargs``."""

    # Token rows alone unless the environment observes images, which refuses the chunked sweep this flag guards.
    _SCORED_BATCHES_CARRY_IMAGES = False

    PP_REFUSAL = (
        "inherits online GRPO's cross-stage engine weight-sync and rollout-phase forward blockers, and "
        "adds Ray-driven multi-turn async rollouts whose generation lengths vary per turn — the "
        "pipeline freezes its boundary activation shape on the first step"
    )
    # Declared so a trainer built without __init__ still reads a value on the tokenize and arm paths.
    _rollout_backend: str | None = None
    _rollout_routing_replay = False
    _replay_row_spans = False
    # The single-process speed knobs (AsyncRolloutConfig), each default-off: off is today's behaviour exactly.
    # _no_grad_scoring_chunk lives on the log-prob scorer mixin, which reads it.
    _skip_inactive_rows = False
    _vision_feature_cache: list | None = None
    _tool_call_watch: ToolCallParserWatch | None = None

    def __init__(self, *args, **kwargs):
        self.async_config = kwargs.pop("async_config", None) or AsyncRolloutConfig()
        self._use_chunked_grpo_logprobs = self.async_config.use_chunked_grpo_logprobs
        self._log_phase_times = self.async_config.log_phase_times
        _, kwargs = self._begin_on_policy_init(args, kwargs)
        self._environment_spec, self._env_config_dict = _resolve_environment_spec(
            kwargs.pop("environment_config", None),
            kwargs.pop("environment_cls", None),
            kwargs.pop("environment_kwargs", None),
        )
        # Read off the env instance, not the config dict: the class owns its defaults and validation.
        self._group_random_effort = self._rollout_env.reasoning_effort == RANDOM_REASONING_EFFORT
        reject_unverified_carried_reasoning(self._rollout_env, self.async_config.rollout_backend)
        if not self.async_config.rollout_thinking:
            self._rollout_env.reject_settings_without_thinking()
        reject_whole_trajectory_render_of_rewritten_view(self._rollout_env, self.async_config.train_on_sampled_tokens)
        kwargs.setdefault("reward_funcs", placeholder_reward_func)
        with self._supplying_kl_reference():
            super().__init__(*args, **kwargs)

        # TRL exposes no self.{pad,eos}_token_id, and a VLM processing_class nests the real tokenizer;
        # TRL's __init__ has already set a missing pad token to eos on it.
        self._tokenizer = resolve_tokenizer(self.processing_class)
        self.pad_token_id = self._tokenizer.pad_token_id
        self.eos_token_id = self._tokenizer.eos_token_id
        self._batch_errors = BatchBuildFence()
        # Fail at construction, not mid-training: the tokenize-time overflow check needs a real limit.
        self._context_limit()
        reject_straddling_train_groups(
            self.args.per_device_train_batch_size, self.args.steps_per_generation, self.num_generations
        )
        reject_straddling_eval_groups(self.args, self.async_config, self.num_generations_eval)
        # The rollout context IS the row minus ``prompt``: pruning would drop ``answer`` and the context fields.
        keep_all_dataset_columns(
            self.args,
            "Environmental GRPO requires remove_unused_columns=False (the rollout context is the row's "
            "non-prompt columns, which pruning would strip); forcing it off. Set it explicitly in your GRPOConfig.",
        )
        reject_answerless_datasets(self._rollout_env, self.train_dataset, self.eval_dataset)
        reject_inert_reasoning_terms(self.async_config, self._rollout_env, self._level_reasoning_terms)
        self._configure_rollout_state()
        self._configure_importance_sampling()
        reject_unread_grpo_knobs(self.args)
        self._init_async_state()
        self._finish_on_policy_init()
        self._configure_phase_timers()
        self._configure_row_span_stash()
        self._install_adapter_sync()
        # After _configure_distributed_modes (needs the EP layers); eager, so an unsupported setup fails now.
        self._routing_injector = self._build_routing_replay_injector(self.async_config.routing_replay)
        # After the model is placed: the deal reads its attention implementation.
        self._resolve_length_ordered_rows()
        self._configure_packed_microbatches()
        self._configure_score_centering()
        self._configure_loss_forward_weights()
        self._configure_speed_options()
        if self._rollout_env.observes_images:
            reject_unsupported_image_environment(self._rollout_env, self.async_config, self.parallelism_config)
            self._image_rows = ImageRowEncoder(self.processing_class)
            self._SCORED_BATCHES_CARRY_IMAGES = True
        maybe_install_step_profiler(self)

    @classmethod
    def declared_row_length(cls, training_config, *sources) -> int | None:
        """``max_train_row_tokens``: a row over it leaves the batch. The turn and episode budgets bound only what the
        model samples, and the tool and observation tokens of a multi-turn row ride beside it."""
        return next(
            (
                int(cap)
                for source in sources
                if is_bounded_length(cap := getattr(source, "max_train_row_tokens", None))
            ),
            None,
        )

    def _configure_rollout_state(self) -> None:
        cfg = self.async_config
        if cfg.use_maxrl:
            # First, since a floor beside MaxRL would also trip the inert-floor check, with a less direct message.
            reject_conflicting_maxrl(self.args.scale_rewards, cfg.scale_rewards_std_floor)
            reject_negative_reward_terms_under_maxrl(cfg, price_on=self._reasoning_price_on)
        self._rollout_backend = cfg.rollout_backend
        self._rollout_weight_precision = cfg.rollout_weight_precision
        if cfg.rollout_weight_dither and cfg.rollout_adapter_sync:
            raise ValueError(
                "rollout_weight_dither cannot be combined with rollout_adapter_sync: "
                "adapter_sync serves unmerged LoRA adapters rather than folded bf16 weights."
            )
        if cfg.rollout_push_changed_only and cfg.rollout_adapter_sync:
            raise ValueError(
                "rollout_push_changed_only cannot be combined with rollout_adapter_sync: "
                "adapter_sync serves unmerged LoRA adapters rather than folded weights."
            )
        if cfg.rollout_push_changed_only and cfg.rollout_weight_precision != "bf16":
            raise ValueError(
                f"rollout_push_changed_only requires rollout_weight_precision='bf16', "
                f"got {cfg.rollout_weight_precision!r}."
            )
        self._rollout_weight_dither = cfg.rollout_weight_dither
        self._rollout_push_changed_only = cfg.rollout_push_changed_only
        self._rollout_adapter_sync = cfg.rollout_adapter_sync
        self._rollout_stop_token_ids = resolve_rollout_stop_token_ids(self._tokenizer, cfg.rollout_stop_tokens)
        reject_open_ended_tool_turns(
            self._rollout_env, unwrap_framework_wrappers(self.model), self._tokenizer, self._rollout_stop_token_ids
        )
        self._reasoning_end_ids = self._resolve_reasoning_end_ids()
        self._forced_close_ids = self._resolve_forced_close_ids(self._reasoning_end_ids)
        reject_unresolved_forced_closes(
            self._any_episode_capped, self._reasoning_end_ids, cfg.rollout_backend, cfg.rollout_reasoning_end_token
        )
        self._rows_over_cap = 0
        self._logs = unbounded_completion_logs()
        self._world_metrics = WorldMetrics()
        reject_inert_std_floor(self.args.scale_rewards, cfg.scale_rewards_std_floor)
        reject_unsupported_score_centering(cfg)
        # Ahead of the balance gate, which refuses both beside it: here each is refused on its own.
        reject_off_policy_mask_threshold(self.args)
        reject_vespo_loss(self.args)
        if cfg.balance_token_mass:
            reject_unbalanceable_token_mass(self.args)
        self._arm_update_breaker()
        self._warned_once: set[str] = set()
        self._isr_mask_config = cfg.build_isr_mask_config()
        self._tool_call_watch = build_tool_call_watch(
            self._rollout_env, self._tokenizer, cfg.rollout_chat_template_kwargs or {}, cfg.tool_parser_watch_rounds
        )

    def train(self, *args, **kwargs):
        try:
            self._init_async_components()
            return super().train(*args, **kwargs)
        finally:
            self._cleanup_async_components()

    def training_step(self, model, inputs, num_items_in_batch=None):
        # Gated on the attempt stamp, not the synced one: the cadence gate declines most steps, and
        # re-entering the path on every microbatch of a declined step costs a collective and a barrier.
        if self.state.global_step > 0 and self.state.global_step != self._last_sync_attempt_step:
            self._last_sync_attempt_step = self.state.global_step
            self._sync_weights_to_engine_fenced()
        if self._routing_injector is None:
            return super().training_step(model, inputs, num_items_in_batch)
        try:
            return super().training_step(model, inputs, num_items_in_batch)
        finally:
            # Disarm only after backward (the reentrant-GC recompute reads the armed mask during it).
            self._routing_injector.disarm()

    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        """The TP/ETP leader's batch on every group rank: ranks sample apart, and compute_loss expects
        DTensor-consistent inputs."""
        return self._with_row_spans(self._broadcast_tensors_from_tp_leader(self._collect_and_score_rollouts(inputs)))

    def _collect_and_score_rollouts(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        device = self.accelerator.device
        mode = "eval" if not self.model.training else "train"
        # Rows past the split's own are never rolled out: they enter the batch as inert padding.
        episodes = self.eval_split_rows(len(inputs))
        # One rollout per row: TRL's RepeatSampler already expanded each prompt num_generations times.
        expanded_prompts, expanded_contexts = self._extract_prompts_and_contexts(inputs[:episodes])
        # Before the rollout: an unusable prompt would cost a full round and fail first inside a Ray actor.
        self._batch_errors.reject()

        # A TP/ETP follower takes the leader's rollouts below, so it neither collects nor prefetches, but joins every
        # fence the leader joins.
        collects = not self._is_tp_follower()
        prefetches = collects and self._prefetch_enabled and mode == "train"

        with profiling_context(self, "rollout_acquire"), self._phase_timers.span(Phase.ROLLOUT, "host"):
            rollout_results = None
            if prefetches:
                rollout_results = self._acquire_prefetched_round()

            # A wedged prefetch is fenced before the synchronous fallback: peers that hit are already
            # waiting here, and a full fallback round can outlast DIST_NCCL_TIMEOUT_MINUTES.
            self._batch_errors.reject()
            if collects and rollout_results is None:
                rollout_results = self._loop.run_until_complete(
                    self._rollout_manager.collect_rollouts(expanded_prompts, expanded_contexts)
                )

        # Popped prefetch_depth steps later, that many steps stale (the IS ratio corrects it); a cold round
        # rolls out twice.
        if prefetches:
            self._submit_for_prefetch(expanded_prompts, expanded_contexts)

        # Every TP/ETP group rank tokenizes the leader's rollouts (a follower passes ``None``), or the in-forward
        # collectives deadlock.
        rollout_results = self._broadcast_object_from_tp_leader(rollout_results)
        if self._tool_call_watch is not None and self._tool_call_watch.armed:
            self._tool_call_watch.observe(rollout_results)
        # Counted once: the reasoning terms price these and the rollout metrics slice them.
        reasoning_tokens = [reasoning_token_counts(self._tokenizer, r.trajectory) for r in rollout_results]

        with profiling_context(self, "build_training_tensors"), self._phase_timers.span(Phase.BUILD, "host"):
            result = self._build_training_tensors(
                rollout_results, device, mode, len(inputs) - episodes, reasoning_tokens
            )
        self._log_rollout_metrics(rollout_results, mode, reasoning_tokens)
        return result

    def _extract_prompts_and_contexts(self, inputs: list[dict]) -> tuple[list[str], list[dict | None]]:
        """The task text for the environment, which builds the messages, and the other columns as rollout context; an
        unusable prompt is recorded for the caller's fence."""
        prompts = []
        contexts = []
        for inp in inputs:
            try:
                prompt_text = task_prompt(inp["prompt"])
            except ValueError as exc:
                self._batch_errors.record(f"Environmental GRPO row: {exc}")
                prompt_text = ""
            prompts.append(prompt_text)
            ctx = {k: v for k, v in inp.items() if k != "prompt"}
            contexts.append(ctx if ctx else None)
        if self._group_random_effort:
            self._stamp_group_efforts(prompts, contexts)
        return prompts, contexts

    def _stamp_group_efforts(self, prompts: list[str], contexts: list[dict | None]) -> None:
        """One draw per generation group, since a per-episode draw would enter the advantage, which compares siblings
        under one conditioning. Evaluation draws a group's level from its problem."""
        group = (self.num_generations if self.model.training else self.num_generations_eval) or 1
        if len(contexts) % group != 0:
            self._batch_errors.record(
                f"rollout context count ({len(contexts)}) is not a multiple of the group size "
                f"({group}); group-level reasoning-effort draws require whole groups per rank. "
                f"In eval this means the eval round (eval_rollout_batch_size, else the eval batch) "
                f"does not divide by num_generations_eval."
            )
            return
        for start in range(0, len(contexts), group):
            level = (
                resolve_reasoning_effort(RANDOM_REASONING_EFFORT)
                if self.model.training
                else stable_reasoning_effort(prompts[start])
            )
            for i in range(start, start + group):
                ctx = contexts[i] or {}
                ctx["reasoning_effort"] = level
                contexts[i] = ctx

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """The routing mask stays armed through the backward, whose reentrant-GC recompute reads it;
        :meth:`training_step` disarms. A no-op slot of a packed window returns before arming, as the mask it would arm
        has no forward to consume it. Under ``skip_inactive_row_compute`` a train microbatch drops the rows whose
        loss is exactly zero today, and returns no loss at all when it holds nothing else; the no-grad scoring pass
        above already covered every row, so the IS ratio and its masks read the same values as before."""
        if self._is_noop_slot(model, inputs):
            return self._noop_loss()
        if self._skip_inactive_rows and model.training and isinstance(inputs, dict):
            keep = self._active_loss_rows(inputs)
            if not bool(keep.all()):
                if not bool(keep.any()):
                    return self._noop_loss()
                inputs = self._slice_loss_rows(inputs, keep)
        if self._routing_injector is not None and model.training and isinstance(inputs, dict):
            self._arm_loss_forward_replay(inputs)
        return super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )

    # The per-image vision tensors of a loss microbatch: rebuilt through select_image_rows when rows drop.
    _LOSS_ROW_VISION_KEYS = ("pixel_values", "image_position_ids", "num_images", "mm_token_type_ids")

    def _active_loss_rows(self, batch: dict) -> torch.Tensor:
        """The rows whose loss can be non-zero today: a kept loss token and a non-zero advantage. Every other
        row's tokens enter the loss multiplied by exactly zero, so skipping its forward leaves the gradient, the
        DAPO normalizer (``num_items_in_batch`` counts kept tokens only) and every metric as they were."""
        mask = effective_loss_mask({"completion_mask": batch["completion_mask"], "tool_mask": batch["tool_mask"]})
        keep = mask.bool().any(dim=1)
        advantages = batch["advantages"]
        keep = keep & ((advantages != 0).any(dim=-1) if advantages.ndim > 1 else advantages != 0)
        return keep

    def _slice_loss_rows(self, batch: dict, keep: torch.Tensor) -> dict:
        """``batch`` reduced to the kept rows: row-aligned tensors and lists sliced, the per-image vision tensors
        rebuilt through :func:`select_image_rows` (they are concatenated over images, not rows), everything else
        passed through."""
        idx = keep.nonzero(as_tuple=True)[0]
        rows = idx.tolist()
        width = batch["completion_ids"].size(0)
        sliced: dict[str, Any] = {}
        for key, value in batch.items():
            if key in ("pixel_values", "image_position_ids"):
                continue  # per-image, rebuilt below
            if isinstance(value, torch.Tensor):
                sliced[key] = value if value.ndim == 0 or value.size(0) != width else value[idx]
            elif isinstance(value, list):
                sliced[key] = value if len(value) != width else [value[i] for i in rows]
            else:
                sliced[key] = value
        vision = {key: batch[key] for key in self._LOSS_ROW_VISION_KEYS if key in batch}
        if vision:
            # select_image_rows owns the vision layout; drop what the generic loop sliced of it
            # (num_images, mm_token_type_ids) so the slice carries exactly its contract — an
            # imageless slice holds mm_token_type_ids alone, never num_images without pixel tensors.
            for key in self._LOSS_ROW_VISION_KEYS:
                sliced.pop(key, None)
            sliced.update(select_image_rows(vision, rows))
        return sliced

    def _configure_speed_options(self) -> None:
        """The single-process speed knobs of :class:`AsyncRolloutConfig`, each default-off. Refusals run at
        construction so a silently inert or unsafe knob never reaches a paid step; ``no_grad_scoring_batch_size``
        is additionally refused by the full-logits memory guard at its wider transient plane."""
        cfg = self.async_config
        if cfg.skip_inactive_row_compute:
            reasons = []
            if self.accelerator.num_processes > 1:
                reasons.append(
                    f"world_size={self.accelerator.num_processes} (a multi-rank run must keep every rank's "
                    "forwards and collectives aligned)"
                )
            if self.num_iterations > 1:
                reasons.append(f"num_iterations={self.num_iterations}")
            if self._misaligned_accumulation:
                reasons.append("gradient_accumulation_steps straddling a generation round")
            if self._use_chunked_grpo_logprobs:
                reasons.append(
                    "use_chunked_grpo_logprobs (the chunked sweep's row spans would not follow the slicing)"
                )
            if self.args.top_entropy_quantile < 1.0:
                reasons.append(
                    f"top_entropy_quantile={self.args.top_entropy_quantile} (the loss forward's entropy mask "
                    "reads every row)"
                )
            if self.args.entropy_coef:
                reasons.append(f"entropy_coef={self.args.entropy_coef} (the entropy bonus reads every row)")
            if self.beta != 0.0:
                reasons.append(
                    f"beta={self.beta} (a zero-advantage row still contributes its KL term today; skipping the "
                    "row would train the reference pull on a data-dependent subset)"
                )
            if self._moe_balancing != "none":
                reasons.append(
                    f"moe_balancing={self._moe_balancing!r} (bias-based balancing updates router state from "
                    "which experts the microbatch selects, so dropped rows would change that state)"
                )
            if reasons:
                raise ValueError(f"skip_inactive_row_compute is not supported here: {'; '.join(reasons)}")
            self._skip_inactive_rows = True
        if cfg.no_grad_scoring_batch_size is not None:
            self._no_grad_scoring_chunk = cfg.no_grad_scoring_batch_size
            if torch.cuda.is_available():
                head = self.accelerator.unwrap_model(self.model).get_output_embeddings()
                vocab = head.weight.shape[0] if head is not None else 0
                # The widest completion plane the no-grad pass can hold at once: chunk rows of the loss width.
                tokens = max(
                    getattr(self._loss_logits_width(), "width", None) or 0,
                    (cfg.rollout_max_tokens or 0) + 1,
                    (cfg.max_train_row_tokens or 0) + 1,
                )
                needed = self._no_grad_scoring_chunk * tokens * vocab * self._full_logits_bytes_per_logit
                free = torch.cuda.mem_get_info()[0]
                if vocab and needed > 0.5 * free:
                    raise ValueError(
                        f"no_grad_scoring_batch_size={self._no_grad_scoring_chunk} would hold about "
                        f"{needed / 2**30:.1f} GiB of completion logits at once ({self._no_grad_scoring_chunk} rows "
                        f"x {tokens} tokens x {vocab} vocab x "
                        f"{self._full_logits_bytes_per_logit} bytes) against {free / 2**30:.1f} GiB free; lower it."
                    )
        if cfg.reuse_vision_features:
            if not self._rollout_env.observes_images:
                raise ValueError("reuse_vision_features is for image environments; this run's observes none")
            self._vision_feature_cache = install_vision_feature_cache(
                unwrap_framework_wrappers(self.model), max_entries=cfg.vision_feature_cache_entries
            )
        if cfg.per_call_sdpa_backend:
            install_per_call_sdpa_backend()

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "eval" if not self.model.training else "train"
        # World reductions, gated on the config and the mode alone.
        if self._routing_injector is not None and mode == "train":
            flip = self._routing_injector.drain_flip_rate()
            if flip is not None:
                logs["routing/replay_flip_rate"] = flip
        logs.update(self.cumulative_rollout_metrics())
        if self._prefetch_enabled:
            logs.update(self.prefetch_metrics())
        super().log(logs, start_time)

    def _loss_logits_width(self) -> LogitsWidth:
        """A per-turn row completes within one turn's cap, a whole-trajectory row runs to the row cap; one logit past
        the completion is kept for the shift. Per turn this is no bound, as a trajectory that lost its ids falls back
        to one whole row."""
        cfg = self.async_config
        if cfg.train_on_sampled_tokens:
            return LogitsWidth(cfg.rollout_max_tokens + 1, "rollout_max_tokens")
        if cfg.max_train_row_tokens is not None:
            return LogitsWidth(cfg.max_train_row_tokens + 1, "max_train_row_tokens")
        context = self._context_limit()
        return LogitsWidth(context + 1, f"max_train_row_tokens (unset: the {context}-token context window)")

    def _eval_loader_batch_size(self) -> int:
        """``eval_rollout_batch_size`` sizes an eval round, one synchronous rollout as slow as its slowest
        episode; the loss forward still chunks by ``per_device_eval_batch_size``."""
        return self.async_config.eval_rollout_batch_size or super()._eval_loader_batch_size()
