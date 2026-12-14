# Screenshot-only browser agent: on-policy GRPO on Gemma 4 26B-A4B with Halo

Team lead: @kamikaze-san
Branch to judge: `final` in https://github.com/kamikaze-san/halo (our code is on the `final` branch, not `competition`; everything is under `competition/`).
Track: ft-gemma (post-training). Built with Halo (White Circle). Partner tracks we also enter: Firecrawl (the page graphs) and Modal (all GPU work).


## 1. What we did and why

Base model: google/gemma-4-26B-A4B-it. Task: act as a browser agent that sees only a screenshot and the task text, and answers with one action per turn (click, type, scroll, goto, press key, send an answer). No page text or DOM is given to the model, thinking is off.

Why it matters: most web agents lean on the DOM or an accessibility tree. A screenshot-only agent needs no per-site parsing and works on pages with canvases, odd widgets and anti-scraping markup, but small open models make many wrong first moves on a page (not clicking a search box before typing, scrolling when they should click, declaring done too early). That is a per-step, checkable behaviour, which suits GRPO.

**What is new here.** Two things, both about the reward and where the training data comes from, not about "we fine-tuned a model":

1. **Credit for every good move, from a page graph built with Firecrawl.** A human trajectory gives one correct action per screen, but on most real pages several moves are good: a different link that also leads toward the goal, or a scroll that reveals it. Matching only the recorded click would score those moves 0 and punish the model for being right. We used Firecrawl to capture live pages together with the bounding boxes of their links, linked them into a graph per site (135 domains in the released training rows), and computed for every link its graph distance to the goal page. On these "progress" rows any click on a link that lowers the distance, or a scroll that brings such a link into view, earns full reward; every other action earns 0. That gives deterministic, checkable reward for many real pages without running a browser during RL.
2. **One policy, three kinds of training source.** Beyond the graph rows, training also draws on replayed multi-step human episodes (recorded screens, partial credit for each step) and, in the last stage, on live WebHarbor sandbox sites, so the policy sees recorded pages, graph-built pages and live sites together.

Honest scope: we did not run an ablation that isolates the graph-based progress reward, so we do not claim it is what produced the live-agent gains in section 3; we claim the method and show what the resulting model does. The Halo changes that made image-based environmental GRPO possible are a supporting patch, described at the end of section 2.

## 2. Method

- **Reward: human match, or credit for any move that gets closer (the main idea).** One step = one recorded page state and the task. On a human row, reward = 1 if the action matches what the human did (click inside the target box, same scroll direction, same text). On a graph "progress" row the environment knows the link graph of the site, so reward = 1 for any action that lowers the distance to the goal page (a click on a closer link or a scroll that reveals one), 0 otherwise. This is the part that goes beyond human-action matching.
- **Page graph from Firecrawl.** We captured live pages and their link bounding boxes with Firecrawl (about 2,363 credits for the graph rows) and built deterministic progress rows from them. The live-eval Firecrawl Browser Sandbox runs (105 episodes) used about 130 more credits.
- **Training.** LoRA r=16, alpha=32 on the language self-attention projections (11.5M parameters, 0.04% of the model); vision encoder, experts, embeddings and head frozen. 4 screens x 8 tries per step, constant LR 1e-5 after warmup, 1,120 image tokens. Later runs add MLP targets and replayed plus live sandbox-site rows.
- **Two serving problems found and worked around.** (1) vLLM 0.32.0's Model Runner V2 drops Gemma 4's bidirectional image attention above 1,024 image tokens, so the server's probabilities disagree with Transformers; we serve with `VLLM_USE_V2_MODEL_RUNNER=0` (White Circle approved). (2) Pushing weights to the server in bf16 rounds away part of small LoRA deltas; we evaluate with the adapter applied cleanly (LoRA modules in vLLM) and the same serving flags for base and trained.
- **Halo changes (supporting patch, not the focus).** Stock Halo (competition branch, base commit db5cca3f2f5) rejects image columns in its environmental and online GRPO trainers. We modified our copy of Halo so the offline and async environmental GRPO trainers accept screenshots, and added a `screen_step` environment (plus a whole-task replay environment and a live sandbox environment built on top of it). This is a patch in our public fork, **not merged upstream and not part of official Halo**; we have not opened a PR. A separate upstream PR (whitecircle/halo #356, by another contributor) adds image groups to *offline* GRPO only; our work was done independently and also covers the environmental/async trainer. Without our patch the training here cannot be reproduced on stock Halo. We also added default-off speed switches (reuse of vision features, skipping rows that give no gradient, smaller scoring batches, a different attention backend per call), written with GLM 5.3 through Mistral Vibe: on the same GPUs a training step went from 73 s to 57 s wall time (trainer step time 50.8 s to 34.8 s), about 22% faster.

## 3. Results

Read these in order, because the strongest claim is the last one and the earlier numbers are the honest limits.

**3.1 Browser-free `screen_step` eval (the command the organizers rerun).** 226 held-out single-step screens (github, amazon, arxiv), strict grading (click must land in the target box, typed text must match exactly), 3 samples per screen at temperature 1.0, base and adapter served identically. Mean success: base 0.358, adapter 0.370; paired difference +0.012 (33 screens better, 31 worse, 162 tied). By action type the adapter picks where to click much better (0.230 to 0.393 on 61 click screens); scrolling goes 0.300 to 0.263 (90 screens), and the 20 "final answer" screens score 0 for both because strict text match cannot be met. The biggest differences show up in the live runs below, in how the model behaves over a whole task (3.3, 3.5).

**3.2 Held-out replay (51 recorded episodes, never trained on).** Our own set, not a public benchmark: 51 whole-task episodes (task text, start page and goal page, 1 to 6 moves needed, at most 7 turns) on 18 sites held out from training (seekingalpha 6, bestbuy 5, marketwatch 5, nbcnews 4, huffpost 4, nature 4, and 12 other sites with 1 to 3 each), replayed on Firecrawl-captured pages. Success rate, full-precision vLLM, adapters applied as LoRA:

| Model | Held-out success |
|---|---|
| Base Gemma 4 26B-A4B | 0.322 |
| LoRA at 685 steps | 0.412 |
| + 50 attention-only steps (z50) | 0.451 |
| + 125 attention+MLP steps (x125) | 0.456 |
| wzmix7 checkpoint 50 | 0.436 |

Re-scoring the same checkpoint moves these numbers by about +-0.03 to 0.05. An earlier 685-step comparison went from 0.287 to 0.409.

**3.3 Live browser, 30 turns, with Tavily search (headed Google Chrome on Modal).** 3 arms x 174 tasks (WebGym test 60, WebVoyager 54, Online-Mind2Web 60). We started from 180 tasks; the 6 that all start on dictionary.cambridge.org were removed from every arm's results, because that site showed a CAPTCHA in every single run (it blocks automated browsers), so those tasks measure nothing about the model. Success judged by Muse Ember 1.1 (3 votes, key points shared across arms) and GLM Flash (a second judge). Google search was replaced by a local Tavily-backed search page, so these numbers are **with Tavily search** and are not comparable to plain-Google runs.

Muse Ember 1.1, tasks where no arm was blocked (125): base 58 (46.4%), x125 65 (52.0%), wzmix7-ck50 63 (50.4%). All 169 judged tasks, blocked counted as failures: base 37.3%, x125 41.4%, wzmix7 40.2%. Paired against base: x125 +21/-14, wzmix7 +24/-19. Base hit the 30-turn cap in 56 of 180 episodes, the trained arms in 22-23: they finish more episodes. GLM Flash on the tasks where all three arms were judged (137 of 174; 34 GLM verdicts were unparseable): all, base 38.0%, x125 44.5% (+17/-8), wzmix7 43.1% (+17/-10); tasks where no arm was blocked (102): base 47.1%, x125 57.8% (+16/-5), wzmix7 54.9% (+14/-6). By dataset the gains are on WebGym and WebVoyager; on Online-Mind2Web (n=39) GLM scores base 28.2%, x125 23.1%, wzmix7 25.6%, while Muse Ember 1.1 scores the trained arms slightly higher.

**3.3b Live eval by benchmark, and on sites outside the training data.** Muse Ember 1.1, the 125 tasks no arm was blocked on, tasks solved (base / x125 / wzmix7-ck50):

| Benchmark | Tasks | Base | x125 | wzmix7-ck50 |
|---|---|---|---|---|
| WebGym test | 46 | 23 | 25 | 24 |
| WebVoyager | 38 | 22 | 24 | 20 |
| Online-Mind2Web | 41 | 13 | 16 | 19 |

The gain comes from Online-Mind2Web (wzmix7-ck50 +9 / -3 tasks against base); WebVoyager is slightly lower than base for wzmix7-ck50. GLM Flash agrees on WebGym and disagrees on Online-Mind2Web (no gain there). On tasks whose start site is not in our training data (106 tasks; 76 where no arm was blocked) Muse Ember 1.1 gives base 43.4%, x125 50.0%, wzmix7-ck50 50.0%; GLM Flash on 69 such tasks gives 46.4%, 55.1%, 55.1%. At 10 turns the gain was not visible (14 vs 15 of 81 tasks); at 30 turns, on tasks that hit the cap, it was 6 of 57 vs 13 of 58, because the trained model finishes more episodes.

**3.4 What the early training gain actually was.** In our first version of the task, a typing action had no click position, so the model had to remember to click the search box before typing. Most of the early gain (113 to 125 of 222 screens after 250 steps) came from learning exactly that, rather than from aiming clicks better. When we changed the task so a typing action includes the point to click, the untrained base model already did it correctly and the 250-step gain disappeared (112 vs 109). In other words, part of what RL fixed was a quirk of how we first defined the actions, and we say so. What remains is the live-browser direction in 3.3 and the held-out replay in 3.2, both small and noisy.

**Search proxy (needed for any live-browser eval from a datacenter IP).** Our first live runs lost about 42% of episodes to CAPTCHAs, and most of them (65 of 99 in one run) were Google's "unusual traffic" page: the agent opens google.com by itself to search. We did not bypass or solve anything. `live_agent.py --search-proxy` sends any page load of a search engine's home or results page to `live_env/serp.py`, a small local page backed by the Tavily search API (cached by query, call-capped, key read per call). The model still sees a screenshot of a search page and clicks results; it just never reaches Google. With it, CAPTCHA episodes on Google fell from 65 (of 240 episodes) to 1 (of 540), a 99% reduction, and CAPTCHA episodes of any kind fell from 41% to 10% of all episodes (a 76% reduction; different task sets, same kinds of tasks). All arms use identical flags and the same cached search results, and results are labelled "with Tavily search".

**Demo.** The video at the top of this page (99 s): three real episodes from the live eval driven by the published adapter (wzmix7 step 50) on headed Chrome from screenshots only. A longer 13-step hotel search on Booking opens the clip. Each step shows the real page the model saw, a cursor gliding to the point the model chose, the text it typed, its scroll, and its own one-line thought streamed beside it. They are hand-picked successes (the adapter solved them, the base model did not, both judges agreed, and I checked each final page against the answer), not a random sample; real clicks sometimes miss and the model recovers (a missed calendar click is visible in the Booking clip).

**3.5 Which checkpoint is better, and what changed.** Live eval, 174 tasks, per arm: base 16.3 turns per episode on average, 2.9 invalid actions per episode, 89 episodes ended with an answer and 56 hit the turn cap; x125 and wzmix7-ck50 average 11.7 and 11.9 turns, 0 invalid actions, 120 and 116 answered, 22 and 23 capped. The training removed malformed and looping behaviour and made the model finish. Among the episodes that ended with an answer, the share judged correct is 70% for base and 58% for the trained arms (Muse Ember 1.1). x125 and wzmix7-ck50 are close (x125-only wins 19 vs wzmix7-only 17 on Muse Ember 1.1; 16 vs 13 on GLM). None of the live-eval task texts appear in our training prompts (checked against 3,251 local training prompts; the live WebHarbor sandbox task texts were not part of that check, they come from different sites).

## 4. How to reproduce

```bash
bash competition/reproduce_train.sh   # training (run.command)
bash competition/reproduce_eval.sh    # browser-free screen_step eval
```

Training used 2x RTX PRO 6000 on Modal (one GPU serves rollouts with vLLM, one trains); the last stage (wzmix7, 50 saved steps) took about 5 hours and about $66; the earlier stages ran 685 steps on Hugging Face Jobs and 52 steps on Modal. Live eval: `live_agent.py --search-proxy http://127.0.0.1:8765 --headed --chrome --max-turns 30`, one RTX PRO 6000 on Modal, 18 parallel browsers, about 70 minutes, about $7. Code: `competition/` on the `final` branch of the public fork kamikaze-san/halo (`reproduce_train.sh`, `reproduce_eval.sh`, configs in `competition/configs/`, stage code in `competition/stages/`, per-example eval results in `competition/artifacts/`). `reproduce_train.sh` is the single-node wrapper and was not rerun end to end; the actual runs used `competition/stages/modal/grpo_modal.py`.

## 5. Third-party materials

- google/gemma-4-26B-A4B-it (Gemma License)
- allenai/MolmoWeb-HumanTrajs (ODC-BY 1.0): human trajectories and instructions
- WebGym, WebVoyager, Online-Mind2Web task lists for live evaluation (not used in training; we checked that none of their task texts appear in our 3,251 local training prompts)
- Halo, competition branch, base commit db5cca3f2f5; vLLM 0.32.0 (image halo:vllm-0.32.0-1.3.0); Playwright 1.60 with Google Chrome 159
- Judges: `muse-ember-1.1` (Meta) and `z-ai/glm-5.3-flash` through OpenRouter

## 6. Platforms used

| Platform | What we used it for |
|---|---|
| Modal | GRPO training runs (RTX PRO 6000; the last stage about 5 h, about $66); the 540-episode live eval, 70 min on one RTX PRO 6000 with 18 headed Chrome browsers |
| Firecrawl | Captured pages and link boxes for page-graph progress rows (about 2,363 credits); Browser Sandbox for a 105-episode live-eval rerun (about 130 credits) |
| HuggingFace | Training jobs for the early runs (HF Jobs), scoring of checkpoints, and hosting of the model, dataset and writeup (user kamikaze-san) |
| OpenRouter | GLM Flash as a second LLM judge, and a capped key for the answer judge during training jobs |
| Token Factory by Nebius | LLM judges (DeepSeek V4.1 Flash, GLM 5.3 Flash) on screenshots while choosing the step judge and checking it against human labels; a few cents of credit (we do not claim the Nebius track) |
| Tavily | Search page that replaced Google in live evals (about 290 of 1,000 monthly credits) |
| Mistral Vibe | GLM 5.3 (hosted by Mistral) as a coding agent: wrote the training speed switches, reviewed code, labelled data; its sessions are in the trajectories archive |

## 7. Limits

- The held-out replay and live results are small samples (one seed per arm in the live eval; replay re-scoring varies by about +-0.05). Among finished live episodes the trained arms answer correctly less often than base (58% vs 70%).
- The early training gain was partly caused by how we first defined the typing action (3.4).
- Live results use Tavily search instead of Google, a headed Chrome on a datacenter IP, and leave out the 6 tasks that start on a site that always shows a CAPTCHA; about 10% of live episodes end on CAPTCHAs or blocks on task sites. Judges are LLMs and can be wrong in both directions.
- 10-12 live episodes per arm hit the 8,192-token context limit around turn 23-29.
- The page-graph rewards cover click and scroll moves, not form filling or free text.
- The GPU spend was capped by credits; runs are short (one seed per arm in the live eval).
