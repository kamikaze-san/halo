# Ideas this project commits to (first written 2026-12-03; later edits are dated)

Project: post-train a vision browser agent (screenshots in, one action out) on Gemma 4 26B-A4B with Halo, and make Halo's GRPO trainers able to train on screenshots.

## A. Screenshots in Halo's GRPO trainers (code in this repo)
- Offline GRPO on images (`scripts/training/grpo/offline.py`, `halo/data/collators/offline_grpo.py`, `halo/trainers/grpo/offline/`): image groups go through the processor in a collator, the scorer forwards pixel tensors to the policy and the live reference. Done on branch `work`, verified on CPU and on an H200 (3 LoRA steps, Gemma 4 26B-A4B).
- Async environmental GRPO on images: message content parts, per-turn rows that carry their screenshot, scoring with pixel tensors, packing and chunked sweeps refused for image rows. In progress (design: the notes repo's `halo_vision/DESIGN.md`).

## B. A seeded, verifiable browser environment
- A shop generated from a seed (catalog, layout, task, exact answer), a strict URL check as the reward, actions stored in a parsed form so any state is rebuilt by replay without calling the model.
- Rewind and resample: replay a failed episode's first i-1 actions, sample alternatives at state i, finish them, and grade: step-level credit assignment. Finding so far: Gemma is too peaked to produce its own positives on three-habit tasks, so round one needs a different positive source (idea C).
- A browser-free renderer so the evaluation runs on the public Halo image (no Chromium there).

## C. Training recipe
- Positives from a programmatic expert that can label ANY state (so also states after a mistake: DAgger-style recovery data), a curriculum (sort only, filter plus sort, plus brand, several criteria), reasoning text written once by the frozen model given the next action as a hint and filtered for leakage, then SFT, same-state preference pairs (SMPO/DPO with an SFT term), then outcome-reward GRPO with guard rails (ratio clip, low learning rate, passing-token likelihood tracked).
- Hinted-teacher self-distillation (OPSD, Halo's `self_distill.py` and online SDPG) is kept only as an ablation behind a measured-KL gate.

## D. White Circle as a behavior filter or secondary reward
- Policies on the agent's text (answering without verifying, leaving the site, looping) at $0.0025 per scored event, final-answer scoring about $0.005 per trajectory, about 4 parallel requests; image scoring is not enabled for our team.

## E. Browser-specific expert pruning of Gemma 4 (research thread)
- Choosing experts on browser data keeps grounding at 25% pruning on our small benchmark and collapses with generic or random choices; scope-limited, not a general rule.
