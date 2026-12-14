# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Partner tracks (entered in addition to ft-gemma): firecrawl, modal
- Team lead: @kamikaze-san
- Branch of the public fork that holds the final code: `final` (public fork kamikaze-san/halo)

## What changed and why

The new part is the reward and where the training data comes from: we used Firecrawl to capture real pages with their link bounding boxes, built a page graph per site (135 domains), and gave full reward to every move that gets closer to the goal page (not only the one click a human happened to record). Training mixes those graph rows with replayed human episodes and live WebHarbor sandboxes (on-policy GRPO, Gemma 4 26B-A4B, screenshot-only agent). Supporting work: Halo's environmental GRPO did not accept images, so we patched our copy (not merged upstream, not official Halo), and we worked around two serving problems (vLLM 0.32.0 Model Runner V2 with large Gemma 4 images; bf16 rounding of LoRA updates). We did not run an ablation isolating the partial-credit reward.

## Result

Browser-free `screen_step` eval (the command the organizers rerun; 226 held-out screens, 3 samples, strict): base 0.358, adapter 0.370, paired difference +0.012 (95% CI -0.032 to +0.058), i.e. no measurable gain on this single-step set; click screens 0.230 to 0.393, scroll 0.300 to 0.263. Live browser eval (supplementary, with Tavily search, 174 tasks, headed Chrome on Modal): tasks where no arm was blocked, base 46.4% vs 50.4% (Ember judge, n=125, not significant), base 47.1% vs 54.9% (GLM judge, n=102). The clearer effect: invalid actions per episode 2.9 to 0, and turn-cap episodes 56 to 23 of 180.

## How to reproduce

```bash
bash competition/reproduce_train.sh
bash competition/reproduce_eval.sh
```

2 GPUs (RTX PRO 6000), about 300 minutes for the last stage. Exact runs: `competition/stages/modal/grpo_modal.py`; `reproduce_train.sh` is the single-node wrapper (not rerun end to end).

## What it builds on

- allenai/MolmoWeb-HumanTrajs (ODC-BY 1.0), google/gemma-4-26B-A4B-it (Gemma License), Halo (base commit db5cca3f2f5)
- Related upstream work, not reused: whitecircle/halo PR #356 (image groups in offline GRPO)

## Limits

Small samples, LLM judges, not significant live; some trained answers are premature; training needs our Halo patch (images in environmental GRPO), which is not in official Halo.

## Acknowledgment

- Rules read and accepted by: @kamikaze-san, 2026-12-03
