# Findings so far (curated; sections 1-8: 2026-12-02; sections 9 on: added 2026-12-04)

Numbers come from `../benchmarks_2026-10-24/` (`RESULTS.md` section numbers in brackets, rows in `results.jsonl`). Samples are small; treat differences under about 8 points on 60 rows as noise. Hardware for all local numbers: Mac mini M4 Pro 48 GB.

## 1. What Halo supports (read from docs and code, nothing run on Halo yet)
- **Inkling-2-Mini** (26B total, 3.5B active, looped MoE, vision): SFT with LoRA on one GPU is supported (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`: bf16 52.8 GB, LoRA r16 on attention only, experts frozen; peak 76.8 GiB at 6.4k-token rows and 84 GiB at the shipped 8k on an H200; an 80 GB H100 needs max_length about 6k). **Online RL is refused** (also reported by other participants on Discord, 2026-12-02: hearsay, but it matches the repo) (`adapter_sync_backends=()`, no routing replay; "no engine run has served Mini's adapters"). Offline methods work.
- **Gemma 4 MoE**: supported family. **DiffusionGemma**: not supported. **Nemotron**: Lightning 30B-A3B (text-only, EP8 recipes) and Super VL 120B (8x B300). **Mistral**: Ministral 3 3B/8B/14B (dense, vision; 8B full FT, 14B LoRA, DPO/SMPO/offline GRPO for 8B) and Mistral Small 4 (119B, 8 GPUs).
- Hardware: Hopper and Blackwell (A100 single-GPU LoRA only, not validated). Credits: Modal $200, HF $150, Token Factory $100 and Baseten $200 (inference only), Firecrawl 10,000, White Circle $500 (trajectory scoring).

## 1b. Halo + Inkling-2-Mini smoke test ran [RESULTS 35]
On a Hugging Face Job (h200, Halo 1.3.0 image, $5/h) the one-GPU LoRA SFT recipe for Inkling-2-Mini completed 3 steps in 52 s (3.7 min job, about $0.31 upper bound), loss about 1.0, adapter saved (15.5 MB). Not yet known: peak memory, merge-and-serve, `mean_token_accuracy` stuck at 0.0. So offline SFT on Mini works end to end on Hopper; online RL still unsupported.

## 1c. Halo + Gemma 4 smoke test ran [RESULTS 36]
One-GPU attention-LoRA SFT of Gemma 4 26B-A4B on an HF Jobs H200: completed, 3 steps in 28 s, 2.4 min and about $0.20, peak memory about 62.5 GiB (fits 80 GB cards), adapter 23 MB. The loss was about 7 with grad norm 124 on step 1, **diagnosed (RESULTS 36.1): not a bug**. In plain transformers the base model scores 5.18 nats on ultrachat answers (61% of tokens above 5 nats, single tokens at 20 to 26 nats) while its own greedy text scores 0.14: Gemma 4 is extremely peaked and finds foreign prose very unlikely. So use low learning rates, clipping, and prefer self-generated (rejection-sampled) data over teacher or ultrachat text; do not compare its SFT loss with Inkling's (starts at 1.0).

## 1d. Halo with our own image+text rows on Gemma 4 [RESULTS 37]
Image SFT, SMPO and DPO each ran 3 steps on one H200 LoRA with a tiny dataset built from real shop screenshots (chosen = right action, rejected = our observed premature-answer failure): all exit 0, peak about 51 to 53 GiB, whole job 3.8 min and about $0.31. Data shapes that worked are in RESULTS 37. Offline GRPO is text-only (docs), so for screenshot agents the offline options are SFT, SMPO, DPO. Watch length bias in preference pairs.

## 1e. White Circle scoring of our trajectories [RESULTS 38]
Works: one event at a time (about 1.0 s each, no retries) a 16-event Gemma shop trajectory was fully checked and the inline policy flagged exactly the final answer and the `done` action (the premature answer). A 16-event batch got 11 rate-limit failures. Usage counts completed checks; `cost_micros` stays 0 in this workspace, the price turned out to be $0.0025 per checked event (user's balance $500 to $499.945 for 22 events; RESULTS 38.1): about $0.10 per 20-step trajectory scored at every step, about $0.005 if only the final answer and `done` action are scored. Region is US; keys are plain `wc-`. Concurrency: up to 4 parallel requests (about 4 events/s) is clean, 8 or more gets rate limited (RESULTS 38.2). Screenshots as image artifacts are disabled for this team until support enables media uploads; text events work.

## 1f. Halo with screenshots in offline GRPO [RESULTS 41]
Our patch makes Halo's offline GRPO accept screenshots (collator runs the processor per batch, the scorer passes pixel tensors to policy and live reference); verified on CPU (20 new tests, real Gemma 4 processor, tiny real Gemma 4) and on an H200 (3 LoRA steps on Gemma 4 26B-A4B, peak 51.9 GiB, about $0.21). Gemma's per-token log-probability of the correct next action was about 3 to 4 nats below that of its own shortcut action in the first steps. Next: async environmental GRPO with images, and a real small training run.

## 2. Gemma 4 26B-A4B: QAT vs regular [RESULTS 30, 31]
| | QAT 4-bit | Regular 4-bit |
|---|---|---|
| Grounding, standard x,y prompt (synthetic / real page) | 6/8, 1/6 (5 of 6 real-page calls ran to the 8,000-token cap) | **8/8, 5/6 in 22 tokens** |
| Grounding, Gemini box prompt | 8/8, 5/6 (5 to 26 px, 225 to 623 tokens) | 8/8, 6/6 (4 to 19 px, 43 to 46 tokens) |
| Our JSON agent harness (shop x3, Amazon x2, 16k tokens per reply) | 0/5, none finished (20 steps, ~29k tokens on the shop) | 0/5; shop answered the second-cheapest product 3 times, one run finished in 7 steps |
| OCR / counting / speed | 3/3, 2/2, 70 to 74 tok/s | not run on the suites |
Reading: the QAT build's "weak coordinates" and runaway reasoning are build behaviours; the regular build is the better base. Gemma's native coordinate convention is Gemini-style 0-1000 with y first (point [y,x], box [ymin,xmin,ymax,xmax]); pixels fail. In the agent prompt both builds sometimes answer "click" without x and y (also DiffusionGemma's failure). Adapter check (RESULTS 34): the only format gap was `"click": [x, y]` (fixed in the harness); after it, regular Gemma finishes in 4 to 5 steps (~70 s) but answers the second-cheapest item 3/3 because it never filters, sorts or paginates: a behaviour gap, not a format gap, and a clean target for post-training.

## 3. Browser-specific expert pruning on Gemma 4 [RESULTS 31; `pruning/`]
Hit rate on real-website grounding (point [y,x], target box +-6 px); calibration on 60 screenshots from 11 sites plus 9 shop pages; test = 60 rows from 11 UNSEEN sites (eval_out) and 30 new pages on calibration sites (eval_in). 128 experts per layer, top-8.
| Experts kept | QAT unseen / same sites | Regular unseen / same sites |
|---|---|---|
| 128 (unpruned) | 58.3% / 73.3% | 65.0% / 66.7% |
| 96 browser-chosen (25% pruned) | 61.7% / 66.7% | 68.3% / 76.7% |
| 64 browser-chosen (50%) | 56.7% / 70.0% | 51.7% / 56.7% |
| 48 browser-chosen (62.5%) | 23.3% / 43.3% (many unparsed) | 50.0% / 50.0% |
| 64 chosen on generic text | 1.7% / 6.7% | 3.3% / 6.7% (rambles: 216 to 463 tokens, cap hits) |
| 64 random | 13.3% / 13.3% | 10.0% / 3.3% |
**Scope of the claim (user's caution, 2026-12-02): every pruning statement here holds for our limited benchmark only** (single-step real-page grounding, one dataset family of 21 sites, n=60 and 30 rows, one calibration seed, two Gemma 4 builds). It is not a general rule that 25% (or any fraction) is safe; re-check on each new task, model, benchmark and calibration set, and keep comparing as new tests (multi-step agent runs, other sites) arrive.
Reading: removing 25% of experts chosen on browser data costs nothing measurable on either build, on this benchmark; 50% is within noise on QAT and about -13 points on regular; the two builds disagree at 48, so the cliff location is uncertain at this sample size. The control result is the robust one: the same cut chosen on generic text or at random destroys grounding on both builds (1 to 13%), so calibration data decides everything. Disk 15 GB to 9.2 GB at 64 experts. **No speed gain** (1.3 to 1.9 s per row for every variant; top-8 experts still run). Not tested: multi-step success, healing with LoRA, other sites beyond the dataset's 21, calibration seeds.
Context: the user's JP financial OCR repo found the same skew on Qwen3.6-35B-A3B (top 25% of experts cover 69% of routed tokens; 192 of 256 experts kept gave 362/369 = 98.1% exact rows on unseen pages vs 361/369 for a 4B reader, latency 104 s to 73 s because more layers fit on the GPU). Our Gemma probe: top-96 of 128 serve 96.5% of routes when chosen on browser data vs 75% when chosen on generic text.

## 4. Coordinates [`grounding/coord_convert.py`]
MolmoWeb trajectory actions are pixels on the step's own screenshot (`mouse_click(x=311.77, y=205.08)`; viewports vary), their thoughts and bboxes are percent, SyntheticGround stores pixel bboxes plus image size; Aguvis uses 0-1 fractions. All convert exactly given the screenshot size the model saw. Traps: per-step image size, MAI-UI's /999, Gemma's y-before-x, resizing or letterboxing in the preprocessor.

## 5. Inkling-2-Mini (local) [RESULTS 25 to 29; section on Inkling pending the rerun]
- LM Studio needed MLX engine 1.15.2 (1.14.0 cannot load `inkling2_loop`); thinking cannot be fully off (LM Studio maps `none` to high; oMLX `none` still emits 150 to 320 reasoning tokens). Decode: LM Studio 31 tok/s, oMLX 0.8.4 plain 50, with its bundled DSpark speculator 53 to 62, LoopCD slower. Suites at low effort: grounding 8/8, OCR 3/3, counting 2/2, text 7/9.
- **Rerun result and diagnosis (RESULTS 32):** with the strategy call fixed, oMLX 0.8.4 + speculator on the shop scored none 1/3, low 0/3, medium 0/3, default 0/1: the model scans the 36 items by hand across 3 pages, loses what it read (harness keeps only the screenshot and a small scratchpad) and loops until the step limit. Fix added: a `notes` scratchpad field and a revisit warning. Validation (RESULTS 32.1): the repeats were identical (deterministic), still answered the second-cheapest item; the warning changed behaviour (stopped re-scanning) but notes were rarely written and the model invented an unsupported sort parameter; grounding probe shows it can hit small controls (8/8 synthetic, 5/6 real in every convention). The earlier LM Studio numbers below were confounded by the strategy-call bug
- Earlier agent results were **confounded by the strategy-call bug** (leaked reasoning in the prompt; fixed, `AGENT_REFINE`) and a fixed rerun is running. Provisional: shop low 3/3 (~200 s), medium 3/3 (814 s), default 0/3; Amazon low 1/2, medium 2/2.
- mlx-vlm 0.8.2 with the community DSpark drafter: Amazon 2/2 faster, shop 0/3 (wanders, 20 steps).

## 6. Dropped or deprioritised
Ministral 3 14B Instruct (4-bit MLX): grounding 0 to 1 of 8 in every convention, shop 0/2 (battery in section 6b; the model files are on disk again, 7.9 GB, delete when done), Muse Glimmer (never benchmarked on browser tasks, Halo has no support), DiffusionGemma (not supported by Halo; not faster on this Mac), WebWorld/AgentWorld (text-only world models, useful only for synthesising text trajectories).

## 6b. Ministral 3 14B metric battery [RESULTS 33]
Decision (marker choice 78%) and page-state verification (19/20 = 95%) present; format fine; grounding bad with random error (affine residual 98 to 169 px vs 0.6 to 8 for Inkling), not a convention problem. Probability-readout metrics were invalid (LM Studio returned no logprobs). Worth post-training only if a cheap LoRA learning curve shows grounding falling fast (not run; Modal).

## 7. Lessons from the earlier Gemma 4 hackathon repo (`PostTraining_Agentic`; see PLAN.md 4d)
SFT on a stronger teacher's passing runs made a student slower and worse (13/60 to 10/59 to 6/60 solved; calls 9 to 28 to 35) because it copied the teacher's pace: select the shortest passing trajectories and evaluate under the same cost limit. GRPO on agent trajectories drifts without KL and guard rails; Rewind GRPO (restart from a prefix of the longest failed attempt) beat plain GRPO on GSM8K, 85.7 vs 83.0.

## 8. Open questions
Does pruning keep multi-step success (needs a working Gemma agent baseline)? Does a short Halo LoRA heal the K=64 loss? Is the K=48 cliff real (larger eval, several calibration seeds, K=80 and 56)? Can Mini's adapter be merged and served (smoke test)? What does White Circle scoring cost per trajectory?

# Added 2026-12-04: screenshot RL and related datapoints

Kept for a later research write-up. § numbers refer to `RESULTS_halo.md`. Unless said: Gemma 4 26B-A4B, 237 practice screens (one next-action decision per screenshot), strict grading, greedy. The 237 screens come from only **20 tasks on 4 sites** (huggingface.co 107, coursera.org 59, allrecipes.com 50, popularmechanics.com 21), so screen-level p values are likely optimistic. Each finding is marked **measured**, **after the fact** (looked at after the scores: description, not a test), **reading** (others' papers) or **untested**.

## 9. Environmental GRPO on screenshots: 250 steps (§102, §107-§109, §113-§118)
Setup: LoRA r16 alpha 32 on the 115 language self-attention projections (11.5M parameters, 0.04%); vision encoder, experts/MLPs, embeddings and head frozen; 4 screens x 8 tries per step; constant LR 1e-5 after warmup; thinking off; 1120 image tokens. Screenshot support in Halo's environmental GRPO is our addition (White Circle allows it for `ft-gemma`, §116).
| measurement | untrained | trained | only trained / only untrained right | p |
|---|---|---|---|---|
| pushed bf16 weights on the vLLM server, step 125 | 114 | 116 | 5 / 3 | .73 |
| pushed bf16 weights on the vLLM server, step 250 | 114 | 125 | 16 / 5 | .027 |
| exact (Transformers, adapted weights in fp32), step 250 | 113 | 125 | 19 / 7 | .029 |
- **Measured**, with limits: same screens looked at three times (not independent); routes differ, so compare only within a row.
- **After the fact**, per task (20): exact 11 ahead / 3 behind / 6 tied, sign test p=.057, sign-flip p=.068. **At task level the gain does not reach p<.05.**
- Training reward (lenient, sampled, training screens) by 50 steps: .501 .547 .559 .573 .615; still rising at 250. Spend $31.24 for training, $1.47 for exact scoring.
- **Untested:** 500+ steps, graded/unseen-site rows, three seeds, whole-task success.

## 10. What the gain is: choosing to click, not aiming better (§119, §120; after the fact)
- Net +12 (exact) = click +7, scroll +4, goto +1, type +1, press -1. Pushed net +11 = click +4, scroll +6, rest +1.
- Clicks within 0/10/20/40/80/150 px of the target box: untrained 17/17/17/18/24/27, trained 24/24/24/25/30/35. On the 40 screens where both click, 34 pick the same spot within 15 px.
- On 79 click screens untrained chooses click 41 times, trained 56. Untrained typed on 21; trained clicks on 15 of those (7 right; 7 of the 9 trained-only click wins): "click the search box before typing", which the system prompt already asks for. Hit rate when clicking barely moves (41% to 43%).
- Untrained **thinking** does not already have this habit: on those 21 screens it clicked 4 times (Mac 4-bit; untrained no-think 7; GPU trained no-think 15). Weak check: different engine and weights, selected screens, one greedy run.
- **The habit is specific to our action definition** (§126): `keyboard_type` takes only text and types into the focused field, one action per turn, as in MolmoWeb's human actions (typing follows a click on 18/18 practice and 118/131 training rows). A harness whose type action takes a point (our `browser_env/agent.py`, `agent_loop_V1.12.py`: click, type, Enter) would not need it. Without the 21 screens where untrained typed on a click screen, the gain is 113 to 118 of 216 (after the fact, selected on untrained replies: sizes the share, not a test).
- **Side effect (after the fact, small counts):** the trained model declares "done" on unfinished screens more often: full 4 to 7, pruned 6 to 14 of 222; on the 15 real finish screens 1 to 3. Premature finishing was already our shop-agent failure (§1e, §2), so watch it at every checkpoint.
- **Measured** (rule written before, §127, §129; Mac 4-bit, untrained, 16 click-then-type screen pairs): letting `keyboard_type` take a point, with **no training**, gets point-in-box on 11 and both point and text (20 px, F1) on 8.8, against 1.0 for the old two-step prompt and 7.0 for main1's trained model under the old prompt (other engine). No loss on 63 other click screens (19 vs 18 right). So the untrained model knew where the field was: **a large part of what RL fixed was removable by a better action definition.** Check action-format artefacts before crediting a training gain.
- **Measured** (rule written before, §130, §134; Mac 4-bit, 221 practice rows, type-with-point definition): untrained 112, main1 adapter 109 (only trained 9, only untrained 12, p=.66; tasks 4 ahead / 5 behind). The adapter was shown to be active (clicks 9 to 16 on the 21 old-prompt screens). **Under the corrected action definition the 250-step gain is gone.**
- Research angle: short RL from a verifiable per-step reward fixed an instruction-following action choice first; no sign yet that it moves pointing. Needs a test where this one habit is excluded.

## 11. bf16 rounding silently removes LoRA updates (§103, §110, §113)
- Halo's weight push folds LoRA into bf16 and rounds to nearest. Share of the update kept: **2.8%** (step 20, update/weight 3.4e-5), **15.3%** (step 50, 1.9e-4), **24.7%** (step 125, 3.2e-4). 91-99% of changed entries round away entirely.
- Unmerged bf16 PEFT forward is no better (2.5% at step 20, adapter effect on layer outputs, Gaussian inputs). fp32 weights for the adapted layers keep it (about 2.2 GB extra); stochastic rounding is unbiased but much noisier. Merge in fp32 before any quantization.
- Consequence: a 20-step "no difference" score (113 vs 113, §97) measured a server holding about 3% of the training.
- At step 250 the pushed and exact routes gave the same total (125) with different screens behind it: rounding did not visibly cost score there. Not a reason to trust pushed scores in general.
- **Untested:** how much the trainer's own forward loses (very likely similar; not confirmed on GPU).

## 12. vLLM 0.32.0 V2 runner reads large Gemma 4 images with the wrong attention mask (§93, §95)
- Image ranges longer than the 1024-token sliding window are dropped from the bidirectional mask. Trainer minus server log-prob per token: with screenshot -0.104 nats, 59% of replies outside Halo's 0.95-1.05 importance-ratio band; text only -0.0001, 0%.
- `VLLM_USE_V2_MODEL_RUNNER=0`: -0.025 nats, 16% outside; training then runs. About 0.025 stays unexplained.
- No measurable effect on untrained scores (80 vs 85 of 237, p=.42): it breaks on-policy training long before it shows in accuracy.
- Fixed upstream in vLLM 0.33.0 (vllm#56937); Halo pins 0.32.0.
- Related guard: the Transformers cached decode matches a full forward on a tiny Gemma 4 in float32 (<=2.3e-6); on the 26B in bf16 a few tokens flip (0-6% over 4 replies, mean |log-prob difference| .008-.048, §115, §118).

## 13. Browser expert pruning under the new setup (§79, §87, §88; adapter results below)
- **Measured** (MLX 4-bit, untrained, thinking off, 1120 tokens): full 116 (15 GB); 96 experts 114 (12.4 GB); 80 direct 105 / recounted-on-96 109; 64 89 (9.2 GB). Direct 80 is behind full at p=.027; ladder 80 at p=.25; the two 80 builds are not distinguishable.
- At 64 experts goto breaks: right site, wrong domain ending (coursera.com for .org), 12-13 of 14 wrong goto replies. Not visible on training sites, so pruning must be judged on unseen sites. Likely reading, untested: experts holding facts about sites absent from calibration get dropped.
- Recounting on a pruned build barely changes the pick (97.7-98.3% shared): the ladder did not help.
- **Does RL with a LoRA move expert routing?** (full bf16 model, 110 calibration prompts, prompt tokens only; job 6b12fb205f905d9800565ffa) The main1 adapter changes 6.2% of per-token expert picks, yet the top-80 lists per layer before and after share 2388/2400 (99.5%). The 4-bit MLX list used for cutting shares 97.2% with the torch untrained count. So an attention-only adapter shifts routing token by token without changing which experts a count-based pruning keeps.
- **Measured** (rules written before, §123, §128; job 6b12fb205f905d9800565ffa; Transformers, adapted weights fp32):
| build | untrained | with main1 adapter |
|---|---|---|
| full | 113 | 125 |
| pruned to 80 experts | 106 (p=.28 vs full) | 110 (p=.014 vs full trained) |
  Pruned 106 to 110: p=.585, tasks 10 ahead / 5 behind. **The adapter's gain does not survive pruning** on this test.
- After the fact: the click-before-type habit partly carries over (10 of 21 such screens switch to click, 5 right); the rest nets to about zero. Pruning mostly costs scroll screens (57 vs 66 untrained). So an adapter trained on the full model cannot simply be moved to a pruned build, although the expert lists barely change.
- Control from §3 (older setup, grounding only): the same cut chosen on generic text or at random destroys grounding.

## 14. Prompt, setup and harness effects
- Practice gain from the chosen setup (reply-shape sentence + 1120 image tokens) was 89 to 116, but on the 237 graded test rows it was 87 vs 88: no total gain, clicks 8 to 20 of 72, scroll 41 to 27 of 90 (§75, §77). A setup chosen on practice rows can move behaviour between action kinds without moving the total.
- Screenshot placed before the text (Google's card order) was worse for us: 97 vs 116, p=.004 (§106).

- Thinking on vs off, untrained, practice rows (MLX 4-bit): at 280 image tokens 101 vs 89 (p=.10); at 1120, 114 vs 96. Much of thinking's lead was reply shape: thinking-off replies often broke the JSON action format (25 unparsed at 1120 vs 2-3 with thinking). Re-read forgivingly, 115 vs 110 (p=.49). Adding one reply-shape sentence with thinking off gave 116 (2 unparsed) at 7.9 s and 62 output tokens, against thinking's 11.5 s and 306 tokens (§73, §75; after-the-fact rescore noted there).
- Image tokens (release default 280), 72 graded click rows: inside box 8 / 16 / 20 at 280 / 560 / 1120; median miss 142 / 14 / 12 px. On all 237 graded rows 1120 was not better in total (.350 vs .371): clicks 8 to 20, scroll 41 to 24 (§66, §69).

## 15. Thinking vs no-think post-training (§120, §122; reading, none of it our experiment)
- Liu and Honavar (arXiv 2609.28682, maths): 42-79% of a no-think post-training gain depends on drift toward thinking-like behaviour.
- Zhu et al. (arXiv 2610.14270, maths): no-think GRPO .17 to .43; base thinking .74 not reached.
- GUI-G1 (arXiv 2505.15810): longer reasoning hurt grounding. Grounding only.
- No direct evidence found on thinking-mode RL continued from a no-think checkpoint versus from the base model: an open question we could answer.

## 16. Process lessons (cost of mistakes)
- A rehearsal that skips a branch does not cover it: first pruned job died after a 51.6 GB download because the download branch was not rehearsed (§124, about $0.04).
- A pass/fail limit set from a tiny model (cached-decode 5%) failed a correct run on the real one; log-probability limits are the better check (§115, about $0.06).
- Delegated research needs checking: one claim in the Mistral report was unsupported by the cited paper (§122).

## 17. Other models on the same one-step decisions (untrained Gemma as yardstick)
Two row sets: **practice** (4 sites above) and **graded test** (237 rows, 22 tasks, github 113 / amazon 86 / arxiv 38).
| comparison | rows | right | note |
|---|---|---|---|
| Qwen3.6-35B-A3B vs Gemma, thinking off, MLX 4-bit (§60) | graded | .274 vs .384 strict (p=.017) | Qwen clicks far better (31 vs 8 of 72), scrolls far worse |
| Mistral Small 4 (reasoning high) vs Gemma thinking, same Qwen clicker for both (§71) | graded | 55 vs 79 (p=.003; by task 3 / 13, p=.021) | Mistral often acted on history text, not the screen |
| Muse Glimmer 30B (native tools, reasoning high, OpenRouter) vs 16-bit Gemma (§100) | practice | 106 vs 113 (p=.44) | clicks 30 vs 19 of 79 (borderline), other actions 76 vs 94 |
Reading (after the fact): models differ more in **which action they choose** than in totals; either of Glimmer or Gemma was right on 140 of 237. Limits: one greedy run, setups tuned unequally, graded against the single action one person took.

## 18. Post-processing and prompt-state checks (5 Dec)
- **Measured** (§132, saved replies): snapping model points to the nearest edge contour (`snap_to_element`, 60 px radius) breaks more hits than it fixes (17 to 11, 24 to 14, 30 to 15, 21 to 13); at 15-30 px it changes almost nothing. Near misses (<=40 px) are rare (1-7 per set), so there is little for any snapping to fix.
- **Dataset caveat** (§132): in MolmoWeb-HumanTrajs the URL stored with a `goto` step is the destination, not the page on screen (every goto we checked). Adding "current URL" to the prompt as stored would leak the answer.
- Adapter on the Mac (§130 check): added in float32 beside the 4-bit weights, main1's adapter makes the model click on 16 of the 21 screens where it otherwise clicks on 9 (GPU: 15 against 0). The behaviour transfers across engine and weight format.

## 19. What a policy that never looks scores (5 Dec; §133)
**Measured** (strict grading): "always scroll down" is right on 40% of the practice rows (89/221, merged-typing version) and 34% of graded test (76/226), 10.5% of train after the scroll cap. Scroll rows are about 40% of the evaluation and mostly downward, so report every total with this baseline and per action (or a mean over action types). 8 of 19 graded typing rows lack a target box (their click row is not in the split) and are graded on text alone.

## 20. What is left to learn under type-with-point (5 Dec; §135, §136)
- **Measured**: a "Current URL" line does not help (203 rows without goto: 94 without, 93 with, p=1.0).
- **After the fact**: untrained 112/221. Click misses: 20 of 44 chose another action, 24 clicked elsewhere; of those 24 (judged by eye, not blind) 4 were the same or an equivalent action, 2 rows look broken (target not on the screenshot) and 18 another element, several of them a defensible route; aim is not the problem. Scroll misses split into clicking (11), wrong direction (8), early "done" (5). Final messages: 0 of 15 under exact text.
- Research angle: grading against one human's single action makes route differences look like errors; a verifiable environment or several accepted actions would give RL a cleaner signal.

