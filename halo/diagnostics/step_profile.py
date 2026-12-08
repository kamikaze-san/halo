"""Opt-in torch-profiler around optimizer steps of the GRPO trainer: ``HALO_STEP_PROFILE=1`` arms it. Everything
it does is guarded and main-process-only, and nothing it installs can change training numerics — the profiler only
observes. Per traced step it exports a chrome trace and self-CUDA/CPU operator tables under
``<output_dir>/profile/``; ``HALO_STEP_PROFILE_STACK=1`` adds Python stacks (heavier). The vision spans make the
trace attribute the vision tower directly; the EP MoE layer already labels its own spans."""

import functools
import logging
import os
import time

import torch

logger = logging.getLogger(__name__)

ENABLED_KEY = "HALO_STEP_PROFILE"


def _install_span(cls, name: str, label: str) -> None:
    """Wrap ``cls.name`` in a record_function span; a missing method or a rename is skipped, never raised."""
    fn = getattr(cls, name, None)
    if fn is None or getattr(fn, "_halo_span", False):
        return

    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        with torch.profiler.record_function(label):
            return fn(self, *args, **kwargs)

    wrapped._halo_span = True
    setattr(cls, name, wrapped)


def install_spans() -> None:
    """Best-effort spans over the vision tower; every failure is swallowed (labels only)."""
    if getattr(install_spans, "_done", False):
        return
    install_spans._done = True
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4Model, Gemma4VisionModel

        _install_span(Gemma4Model, "get_image_features", ">> vision_get_image_features")
        _install_span(Gemma4VisionModel, "forward", ">> vision_tower_body")
    except Exception as error:  # a rename or a missing gemma4 module costs labels only
        logger.warning("step_profile spans skipped: %s", error)


def _is_main(trainer) -> bool:
    try:
        return bool(trainer.accelerator.is_main_process)
    except Exception:
        return True


def maybe_install_step_profiler(trainer) -> None:
    """Add the profiling callback when ``HALO_STEP_PROFILE=1``; never raises into the run it observes."""
    if os.environ.get(ENABLED_KEY, "0") != "1" or not _is_main(trainer):
        return
    try:
        from transformers import TrainerCallback

        install_spans()

        class StepProfileCallback(TrainerCallback):
            """Traces the middle steps (wait=1, warmup=1, active=3): on a 6-step speed run that is steps 3-5,
            leaving step 2 and step 6 untraced for clean step_time comparison. Every handler swallows its own
            failure, and the profiler is never left started. A run shorter than wait+warmup+active (5 steps)
            exports no trace at all."""

            def __init__(self):
                self.prof = None
                try:
                    self.out = os.path.join(trainer.args.output_dir, "profile")
                    os.makedirs(self.out, exist_ok=True)
                    self.prof = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
                        on_trace_ready=self._export,
                        record_shapes=False,
                        profile_memory=False,
                        with_stack=os.environ.get("HALO_STEP_PROFILE_STACK", "0") == "1",
                    )
                    self.prof.start()
                except Exception as error:
                    logger.warning("step profiling disabled: %s", error)
                    self.prof = None

            def _export(self, prof):
                try:
                    tag = time.strftime("%H%M%S")
                    prof.export_chrome_trace(os.path.join(self.out, f"trace_{tag}.json"))
                    with open(os.path.join(self.out, f"table_{tag}.txt"), "w") as tables:
                        tables.write(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=60))
                        tables.write("\n")
                        tables.write(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40))
                except Exception as error:
                    logger.warning("trace export failed: %s", error)

            def on_step_end(self, args, state, control, **kwargs):
                if self.prof is not None:
                    try:
                        self.prof.step()
                    except Exception:
                        self.prof = None
                return control

            def on_train_end(self, args, state, control, **kwargs):
                if self.prof is not None:
                    try:
                        self.prof.stop()
                    except Exception:
                        pass
                return control

        trainer.add_callback(StepProfileCallback())
        logger.info(
            "step profiler armed (HALO_STEP_PROFILE=1): steps 3-5 of a 6-step run traced into %s/profile "
            "(wait=1, warmup=1, active=3)",
            trainer.args.output_dir,
        )
    except Exception as error:
        logger.warning("step profiler not installed: %s", error)
