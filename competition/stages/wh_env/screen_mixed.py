"""Mixed screen environment: replay rows as before, plus live WebHarbor episodes in the same run.

A dataset row whose ``kind`` is ``"webharbor"`` (context fields: answer = JSON string
{site, task_number, task_text, start_url}, plus id/host) runs live through :class:`wh_live.LiveEpisode`:
a fresh site server and browser per episode, graded by the task's own verifier. Every other row is
handled by :class:`ScreenReplayEnvironment` unchanged.

Live episodes reuse the parent's system prompt, observation format (text + one screenshot image),
``max_view_images`` handling, action parsing and turn machinery; they carry their own turn cap
``live_max_turns`` (default 13) and the per-episode wall clock from ``WH_EPISODE_SECONDS``. Slots come
from the shared :class:`wh_live.SlotPool` (``WH_MAX_SLOTS``); a busy pool waits up to ``WH_SLOT_WAIT``
seconds and then returns a clean failed episode (reward 0) instead of raising.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

try:  # the Modal trainer: the replay patch puts screen_replay at halo/environments/tasks/; wh_live sits on PYTHONPATH (/opt/whcode)
    from halo.environments.tasks.screen_replay import ScreenReplayEnvironment, _REPLAY_STATE_KEY
except ImportError:
    try:  # deployed inside the halo package at another path
        from halo.environments.screen_replay import ScreenReplayEnvironment, _REPLAY_STATE_KEY
    except ImportError:  # running next to the module (the Mac tests)
        from screen_replay import ScreenReplayEnvironment, _REPLAY_STATE_KEY
try:
    from wh_live import LiveEpisode, PoolBusy, episode_seconds, redact, shared_pool
except ImportError:
    from halo.environments.wh_live import LiveEpisode, PoolBusy, episode_seconds, redact, shared_pool

from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    LAST_TURN_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, image_part
from halo.environments.tasks.screen_step import ACTION_TYPE_MATCH_KEY, parse_action
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

try:
    from halo.environments.tasks.screen_replay import _MAX_HISTORY
except ImportError:  # the same window the parent formats its history with
    _MAX_HISTORY = 6

_LIVE_KEY = "_wh_live"  # per-trajectory live state, popped by _grade_episode (like the parent's replay state)
LIVE_KIND = "webharbor"
DEFAULT_LIVE_MAX_TURNS = 13


def _slot_wait():
    """How long a reset waits for a slot: WH_SLOT_WAIT, default WH_EPISODE_SECONDS + 60 (C1): a waiter
    then outlives the running episode that will free its slot, instead of failing while a slot is
    about to come free."""
    fallback = episode_seconds() + 60.0
    raw = os.environ.get("WH_SLOT_WAIT")
    if raw is None:
        return fallback
    try:
        return float(raw)
    except ValueError:
        return fallback


def _live_history_line(step_num, action):
    """A 'Steps so far' line in the parent's _history_line format, without replay boxes."""
    if action is None:
        return f"{step_num}. invalid() - Unreadable reply."
    name = action.get("name")
    if name == "click":
        return f"{step_num}. click() - I clicked the page."
    if name == "scroll":
        return f"{step_num}. scroll({action.get('direction', '')}) - I scrolled {action.get('direction', '')}."
    if name == "keyboard_type":
        return f'{step_num}. keyboard_type(text="{str(action.get("text", ""))[:60]}") - I typed into the field.'
    if name == "keyboard_press":
        return f"{step_num}. keyboard_press({str(action.get('key', ''))[:30]}) - I pressed {action.get('key', '')}."
    if name == "goto":
        return f"{step_num}. goto({str(action.get('url', ''))[:80]}) - I navigated to {action.get('url', '')}."
    if name == "send_msg_to_user":
        return f"{step_num}. send_msg_to_user({str(action.get('text', ''))[:60]}) - I sent the final answer."
    if name == "go_back":
        return f"{step_num}. go_back() - I went back to the previous page."
    return f"{step_num}. {name or 'unknown'}() - I executed {name or 'an unknown action'}."


class ScreenMixedEnvironment(ScreenReplayEnvironment):
    """ScreenReplayEnvironment plus live WebHarbor rows (kind == "webharbor")."""

    def __init__(self, live_max_turns: int = DEFAULT_LIVE_MAX_TURNS, **kwargs):
        live_max_turns = DEFAULT_LIVE_MAX_TURNS if live_max_turns is None else int(live_max_turns)
        if live_max_turns < 1:
            raise ValueError(f"{type(self).__name__}: live_max_turns must be >= 1, got {live_max_turns}")
        self.live_max_turns = live_max_turns
        # Live resource handles live on the instance, keyed by episode id, never on the trajectory:
        # grading strips every '_'-prefixed trajectory key (_drop_grading_payload), and a LiveEpisode holds
        # OS resources that must not ride along to a later hop anyway.
        self._live_handles: dict[int, dict] = {}
        super().__init__(**kwargs)

    # ---------------------------------------------------------------- dispatch

    def _is_live_row(self, context: dict | None) -> bool:
        context = context or {}
        if str(context.get("kind", "")) == LIVE_KIND:
            return True
        # 13 Dec wzmix5: the trainer's rollout context did not carry `kind`, so every webharbor row went down the replay
        # path and failed ("replay episode missing"). Fall back to the row's own answer: a live spec has site and
        # task_number and no replay states. A replay episode always has `states`.
        raw = context.get(ANSWER_KEY)
        try:
            spec = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError):
            return False
        live = isinstance(spec, dict) and "site" in spec and "task_number" in spec and "states" not in spec
        if live and not getattr(type(self), "_warned_kind_missing", False):
            type(self)._warned_kind_missing = True
            print(f"screen_mixed: row context has no kind={LIVE_KIND!r} (keys {sorted(context)}); live row detected from its answer", flush=True)
        return live

    def _live_spec(self, context: dict) -> dict:
        raw = context.get(ANSWER_KEY)
        spec = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(spec, dict) or "site" not in spec or "task_number" not in spec:
            raise ValueError(f"webharbor row answer must be JSON with site and task_number, got {type(spec).__name__}")
        return spec

    # ---------------------------------------------------------------- reset

    def _reset_single(self, prompt, context=None):
        context = dict(context or {})
        if not self._is_live_row(context):
            return super()._reset_single(prompt, context)
        return self._reset_live(prompt, context)

    def _failed_trajectory(self, prompt, context, note):
        """A clean failed episode: no live resources, done at reset, graded 0 with the note in info."""
        trajectory = self._init_trajectory(prompt, context, self.system_prompt)
        message = trajectory.messages[-1]
        text = message.content if isinstance(message.content, str) else (
            " ".join(p.get("text", "") for p in message.content if isinstance(p, dict)) if isinstance(message.content, list) else "")
        message.content = [{"type": "text", "text": (text + "\n" + note).strip()}]
        trajectory.info[COMPLETED_KEY] = False
        trajectory.info[_LIVE_KEY] = dict(failed=True, note=note, episode=None)
        trajectory.info["wh_note"] = note
        print(f"screen_mixed: live episode failed at reset: {note[:300]}", flush=True)  # was silent (13 Dec wzmix6)
        trajectory.done = True
        return trajectory

    def _reset_live(self, prompt, context):
        try:
            spec = self._live_spec(context)
        except Exception as e:
            return self._failed_trajectory(prompt, context, f"bad webharbor row: {str(e)[-300:]}")
        for key in (ANSWER_KEY, "episode", "episode_id", "screenshot"):
            context.pop(key, None)  # the grading payload never rides along in the trajectory

        trajectory = self._init_trajectory(prompt, context, self.system_prompt)
        message = trajectory.messages[-1]
        if message.role != "user" or not isinstance(message.content, str):
            return self._failed_trajectory(prompt, context, "the prompt must be a string, or a conversation ending in a text user turn")

        slot, episode = None, None
        try:
            slot = shared_pool().acquire(timeout=_slot_wait())
            episode = LiveEpisode(spec["site"], spec["task_number"], slot)
            shot = episode.start()
        except PoolBusy:
            note = f"no free WebHarbor slot within {_slot_wait()}s; episode failed"
            trajectory = self._failed_trajectory(prompt, context, note)
            trajectory.info["wh_slot_failed"] = 1  # C1: the slot-starvation counter, summed over a batch
            return trajectory
        except Exception as e:
            note = f"live webharbor episode failed to start: {type(e).__name__}: {str(e)[-300:]}"
            if episode is not None:
                try:
                    episode.close()
                except Exception:
                    pass
            if slot is not None:
                shared_pool().release(slot)
            return self._failed_trajectory(prompt, context, note)

        message.content = [{"type": "text", "text": message.content}, image_part(shot)]
        trajectory.info[COMPLETED_KEY] = False
        trajectory.info[_LIVE_KEY] = dict(
            episode=episode,
            site=str(spec["site"]),
            task_number=int(spec["task_number"]),
            task=str(spec.get("task_text") or message.content[0]["text"]),
            history=[],
            next_step_num=1,
            answered=False,
            cut_short=False,
            png=shot,
            slot=slot,
        )
        return trajectory

    def _register_episode(self, episode_id, trajectory, context):
        """After the base binds the episode id, move the live handle to the instance-side registry (grading strips
        every '_'-prefixed trajectory key, and a LiveEpisode must not ride along to a later hop anyway)."""
        try:
            step = super()._register_episode(episode_id, trajectory, context)
        except Exception:  # C5: the slot and the episode must not leak when registration fails
            self._abandon_live(trajectory, "episode registration failed; live resources released")
            raise
        ls = trajectory.info.get(_LIVE_KEY)
        if ls is not None and ls.get("episode") is not None and not ls.get("failed"):
            self._live_handles[episode_id] = dict(episode=ls["episode"], slot=ls["slot"])
        return step

    def reset(self, prompts, contexts=None):
        """The parent's reset, with live (webharbor) rows started in threads (C1): waiting for a slot
        and booting an episode then happen concurrently across the batch, so a full pool no longer
        makes the whole batch wait one WH_SLOT_WAIT per row, serially. Non-live rows run exactly as
        in the parent: same per-row calls, same episode-id order, same registration order."""
        contexts_list = self._contexts(contexts, prompts)
        live = [i for i, context in enumerate(contexts_list) if self._is_live_row(context)]
        if len(prompts) < 2 or not live:
            return super().reset(prompts, contexts)
        episode_ids = [next(self._episode_ids) for _ in prompts]  # the parent's id order, kept
        outcomes = [None] * len(prompts)
        live_set = set(live)
        pool = ThreadPoolExecutor(max_workers=len(live), thread_name_prefix="wh-live-reset")
        futures = {i: pool.submit(self._reset_single, prompts[i], contexts_list[i]) for i in live}
        try:
            for i, (prompt, context) in enumerate(zip(prompts, contexts_list)):
                if i not in live_set:
                    outcomes[i] = self._reset_single(prompt, context)
            for i in live:
                outcomes[i] = futures[i].result()
        except BaseException:  # never leak the live episodes the batch had already started
            for i, future in futures.items():
                future.cancel()
                if outcomes[i] is None:
                    try:
                        outcomes[i] = future.result()
                    except BaseException:
                        outcomes[i] = None
                if outcomes[i] is not None and isinstance(getattr(outcomes[i], "info", None), dict)                         and (outcomes[i].info.get(_LIVE_KEY) or {}).get("episode") is not None:
                    self._abandon_live(outcomes[i], "reset aborted before registration")
            raise
        finally:
            pool.shutdown(wait=True)
        return episode_ids, [self._register_episode(eid, outcomes[i], contexts_list[i])
                             for i, eid in enumerate(episode_ids)]

    # ---------------------------------------------------------------- step

    def _step_single(self, trajectory, action, context=None):
        if trajectory.info.get(_REPLAY_STATE_KEY) is not None:
            return super()._step_single(trajectory, action, context)
        ls = trajectory.info.get(_LIVE_KEY)
        if ls is None:
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        return self._step_live(trajectory, ls, action, context or {})

    def _step_live(self, trajectory, ls, action, ctx):
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        if ls.get("failed") or ls.get("episode") is None:
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            ls["cut_short"] = True
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip():
            ls["cut_short"] = True
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        episode = ls["episode"]
        parsed = parse_action(action)
        if parsed is None:
            ls["history"].append(_live_history_line(ls["next_step_num"], None))
            ls["next_step_num"] += 1
            return self._live_tail(trajectory, ls, last_turn, png=ls.get("png"),
                                    note="Reply was not valid action JSON; page unchanged.")
        try:
            name = parsed.get("name")
            png, note = episode.act(parsed)
            ls["png"] = png
            ls["history"].append(_live_history_line(ls["next_step_num"], parsed))
            ls["next_step_num"] += 1
            if name == "send_msg_to_user":
                ls["answered"] = True
                return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        except Exception as e:
            note = f"live webharbor episode failed mid-way: {type(e).__name__}: {str(e)[-300:]}"
            self._abandon_live(trajectory, note)
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

        if episode.broken or episode.expired:  # no further act will do anything; grade still runs
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=True, info={})
        return self._live_tail(trajectory, ls, last_turn, png=png, note=note or "Action taken.")

    def _live_tail(self, trajectory, ls, last_turn, png, note):
        """Turn cap and the next observation, in the parent's format."""
        cap = self.live_max_turns
        if not last_turn and trajectory.num_turns >= cap:
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=True, info={})
        if not last_turn:
            hist_block = "\n".join(ls["history"][-_MAX_HISTORY:]) or "none"
            text = f"Task: {ls['task']}\nSteps so far:\n{hist_block}\n{note}\nNext step JSON:"
            trajectory.add_message(Message.user([{"type": "text", "text": text}, image_part(png or ls.get("png") or b"")]))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

    def _abandon_live(self, trajectory, note):
        """Release this episode's live resources at once (the reward path then scores 0)."""
        handle = self._live_handles.pop(trajectory.info.get("episode_id"), None)
        ls = trajectory.info.get(_LIVE_KEY)
        if handle is None and ls is not None and ls.get("episode") is not None:
            handle = dict(episode=ls["episode"], slot=ls.get("slot"))  # C5: registration never stored it
        if ls is not None:
            ls["failed"], ls["episode"], ls["note"] = True, None, note
        trajectory.info["wh_note"] = note
        if handle is not None:
            try:
                handle["episode"].close()
            except Exception:
                pass
            try:
                shared_pool().release(handle["slot"])
            except Exception:
                pass

    # ---------------------------------------------------------------- grade / release

    def _grade_episode(self, trajectory, context=None):
        if trajectory.info.get(_REPLAY_STATE_KEY) is not None:
            return super()._grade_episode(trajectory, context)
        ls = trajectory.info.pop(_LIVE_KEY, None)
        if ls is None:
            return self._invalid_grade(trajectory, "missing live state")
        if ls.get("failed") or ls.get("episode") is None:
            trajectory.info[SOLVE_RATE_KEY] = 0.0
            trajectory.info[ACTION_TYPE_MATCH_KEY] = False
            return EpisodeGrade(0.0)
        episode = ls["episode"]
        cut_short = bool(ls.get("cut_short"))  # B1: graded like a cut-short replay row
        trajectory.info["wh_cut_short"] = int(cut_short)
        try:
            g = episode.grade()
        except Exception as e:
            trajectory.info["wh_grader_error"] = redact(f"{type(e).__name__}: {str(e)[-300:]}")
            trajectory.info["wh_infra_error"] = 1  # R9: a broken grader cannot zero a task silently
            trajectory.info[SOLVE_RATE_KEY] = 0.0
            trajectory.info[ACTION_TYPE_MATCH_KEY] = False
            return EpisodeGrade(0.0)
        passed = bool(g.get("passed"))
        reward = min(1.0, float(g.get("reward") or 0.0))
        if cut_short:  # the parent zeroes a token-cut episode: ref/screen_replay.py _grade_episode
            reward = 0.0
        trajectory.info[SOLVE_RATE_KEY] = float(passed)
        trajectory.info[ACTION_TYPE_MATCH_KEY] = bool(passed or float(g.get("earned") or 0.0) > 0.0)
        trajectory.info[COMPLETED_KEY] = passed
        trajectory.info["wh_site"] = ls.get("site")
        trajectory.info["wh_task_number"] = ls.get("task_number")
        for key in ("checks", "held", "held_empty", "earned", "error", "stop"):
            if key in g:
                trajectory.info[f"wh_{key}"] = g[key]
        trajectory.info["wh_infra_error"] = 1 if g.get("error") else 0  # R9: count verifier infra failures
        return EpisodeGrade(reward)

    def _release_episode(self, episode_id):
        handle = self._live_handles.pop(episode_id, None)
        if handle is None:
            return
        try:
            handle["episode"].close()
        except Exception:
            pass
        try:
            shared_pool().release(handle["slot"])
        except Exception:
            pass

    def close(self):
        for episode_id in list(self._live_handles):
            try:
                self._release_episode(episode_id)
            except Exception:
                pass
        super().close()
