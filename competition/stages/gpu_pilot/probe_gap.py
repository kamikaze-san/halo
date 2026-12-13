"""How far apart are the server's and the trainer's log-probs, and may training start with Halo's own trust region?
(RESULTS_halo.md §92-95)

Run inside the trainer job before training, beside a fresh server (base weights, nothing pushed yet). For a few training
screens it asks the server for sampled replies, with the screenshot and with the same text without it, then scores the
very same token ids with a stock transformers bf16 forward. Also scored: image attention made causal (what vLLM's V2
runner did, §93), and the MoE router computed in fp32 as vLLM does.

Rule, fixed before run 5. Train only if at most MAX_MASKED of the screenshot replies fall outside the training band
(Halo skips an update when more than 40% of a round is masked).
Exit 0 = train, 3 = do not train, anything else = the probe itself failed.

Usage: python probe_gap.py <training config> <train parquet> <server url> <model> <out json>
"""
import base64, io, json, math, os, sys, time, urllib.request

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from halo.environments.episodes.messages import image_part
from halo.environments.tasks.screen_step import SYSTEM_PROMPT
from halo.model_loading.model_preparation import apply_family_patches

SCREENS = int(os.environ.get("PROBE_SCREENS", 8))
TRIES = int(os.environ.get("PROBE_TRIES", 4))
MAX_TOKENS = int(os.environ.get("PROBE_MAX_TOKENS", 600))
BAND = (float(os.environ.get("PROBE_BAND_MIN", 0.95)), float(os.environ.get("PROBE_BAND_MAX", 1.05)))  # Halo's own trust region
MAX_MASKED = float(os.environ.get("PROBE_MAX_MASKED", 0.25))
EDGES = (-1.0, -0.1, -0.01)  # server log-prob bins: under -1, -1..-0.1, -0.1..-0.01, above -0.01

config_path, data_path, server, model_name, out_path = sys.argv[1:]
config = yaml.safe_load(open(config_path))
rows = pd.read_parquet(data_path).sample(frac=1, random_state=1).head(SCREENS)


def ask(messages, seed):
    body = dict(model=model_name, messages=messages, temperature=1.0, top_p=1.0, max_tokens=MAX_TOKENS, seed=seed,
                logprobs=True, return_token_ids=True, chat_template_kwargs=dict(enable_thinking=False))
    request = urllib.request.Request(f"{server}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(request, timeout=240))
    choice = reply["choices"][0]
    logps = [entry["logprob"] for entry in choice["logprobs"]["content"]]
    ids = choice["token_ids"]
    assert len(ids) == len(logps) and ids, (len(ids), len(logps))
    return dict(prompt=reply["prompt_token_ids"], ids=ids, server=logps)


samples, started = [], time.time()
for n, row in enumerate(rows.itertuples()):
    # The column is the task text, or a conversation ending in a text user turn (as the environment accepts both).
    turns = [{"role": "user", "content": row.prompt}] if isinstance(row.prompt, str) else [dict(turn) for turn in row.prompt]
    shot = base64.b64decode(row.screenshot_b64)
    for kind in ("image", "text"):
        last = dict(turns[-1])
        if kind == "image":
            last["content"] = [{"type": "text", "text": last["content"]}, image_part(shot)]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *turns[:-1], last]
        for k in range(TRIES):
            samples.append(dict(ask(messages, 1000 * n + k), kind=kind, screen=row.id, shot=shot if kind == "image" else None))
print(f"PROBE_SAMPLED {len(samples)} replies from the server in {time.time() - started:.0f} s", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(model_name)
if config.get("image_max_soft_tokens"):
    processor.image_processor.max_soft_tokens = config["image_max_soft_tokens"]
image_token = processor.image_token_id
from transformers import AutoConfig
model_config = AutoConfig.from_pretrained(model_name)
implementation = apply_family_patches(model_config, "sdpa") if device == "cuda" else "sdpa"
print(f"PROBE_LOADING {model_name} attention={implementation}", flush=True)
model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                    attn_implementation=implementation, device_map=device).eval()
print(f"PROBE_LOADED after {time.time() - started:.0f} s", flush=True)
routers = [m for m in model.modules() if type(m).__name__ == "Gemma4TextRouter"]


def score(sample, causal_image=False):
    ids = torch.tensor([sample["prompt"] + sample["ids"]], device=device)
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=len(sample["ids"]) + 1)
    if sample["shot"] is not None:
        image = Image.open(io.BytesIO(sample["shot"])).convert("RGB")
        encoded = processor.image_processor(images=[image], return_tensors="pt")
        found = sum(t == image_token for t in sample["prompt"])
        assert found == int(encoded["num_soft_tokens_per_image"].sum()), "image token count differs from the server's"
        inputs["pixel_values"] = encoded["pixel_values"].to(device)  # full precision, as training passes it: the model casts after scaling
        inputs["image_position_ids"] = encoded["image_position_ids"].to(device)
        marks = (ids == image_token).long()
        inputs["mm_token_type_ids"] = torch.zeros_like(marks) if causal_image else marks
    with torch.no_grad():
        logits = model(**inputs).logits[0, -len(sample["ids"]) - 1 : -1].float()
    chosen = torch.tensor(sample["ids"], device=device)
    return logits.log_softmax(-1).gather(1, chosen[:, None]).squeeze(1).tolist()


def fp32_router(on):
    for router in routers:
        if on:
            proj = router.proj
            proj.forward = lambda x, proj=proj: F.linear(x.float(), proj.weight.float())
        else:
            router.proj.__dict__.pop("forward", None)


def bin_of(logp):
    return sum(logp > edge for edge in EDGES)


def summarize(pairs):
    """``pairs``: per reply, (server log-probs, trainer log-probs)."""
    diffs = [[t - s for s, t in zip(*pair) if math.isfinite(s) and math.isfinite(t)] for pair in pairs]
    tokens = [d for reply in diffs for d in reply]
    means = [sum(reply) / len(reply) for reply in diffs if reply]
    outside = lambda low, high: sum(not low <= math.exp(m) <= high for m in means) / len(means)
    bins = [[], [], [], []]
    for server_lp, trainer_lp in pairs:
        for s, t in zip(server_lp, trainer_lp):
            if math.isfinite(s) and math.isfinite(t):
                bins[bin_of(s)].append(t - s)
    return dict(tokens=len(tokens), replies=len(means), mean_diff=sum(tokens) / len(tokens),
                mean_abs_diff=sum(map(abs, tokens)) / len(tokens), reply_mean_diffs=[round(m, 5) for m in means],
                outside_narrow=outside(*BAND), outside_wide=outside(0.6, 1.6),
                bin_tokens=[len(b) for b in bins], bin_mean_diff=[sum(b) / len(b) if b else None for b in bins])


variants = {"image": ("image", {}, False), "text": ("text", {}, False), "image_causal_attention": ("image", {"causal_image": True}, False),
            "image_fp32_router": ("image", {}, True), "text_fp32_router": ("text", {}, True)}
results, raw = {}, {}
for name, (kind, kwargs, router) in variants.items():
    fp32_router(router)
    pairs = [(s["server"], score(s, **kwargs)) for s in samples if s["kind"] == kind]
    fp32_router(False)
    raw[name] = pairs
    results[name] = summarize(pairs)
    r = results[name]
    print(f"PROBE {name:24s} gap {r['mean_diff']:+.4f} nats/token (abs {r['mean_abs_diff']:.4f}) over {r['tokens']} tokens; "
          f"replies outside {BAND[0]}-{BAND[1]}: {r['outside_narrow']:.0%}, outside 0.6-1.6: {r['outside_wide']:.0%}", flush=True)
    print(f"PROBE {name:24s} by server confidence (low to high) tokens {r['bin_tokens']} gap "
          f"{[None if v is None else round(v, 4) for v in r['bin_mean_diff']]}", flush=True)

image, text = results["image"], results["text"]
weights = [n / image["tokens"] for n in image["bin_tokens"]]
matched = sum(w * (text["bin_mean_diff"][i] if text["bin_mean_diff"][i] is not None else text["mean_diff"]) for i, w in enumerate(weights) if w)
gap, matched_gap = -image["mean_diff"], -matched
ratio = gap / matched_gap if matched_gap > 1e-4 else float("inf")
reasons = []
if image["outside_narrow"] > MAX_MASKED:
    reasons.append(f"{image['outside_narrow']:.0%} of screenshot replies fall outside {BAND[0]}-{BAND[1]} (limit {MAX_MASKED:.0%})")
verdict = "stop" if reasons else "train"
print(f"PROBE_GAP with screenshots {gap:.4f}, without (same confidence mix) {matched_gap:.4f}, ratio {ratio:.2f}", flush=True)
print(f"PROBE_VERDICT {verdict} {'; '.join(reasons)}", flush=True)
json.dump(dict(verdict=verdict, reasons=reasons, gap=gap, text_matched_gap=matched_gap, ratio=None if math.isinf(ratio) else ratio,
               band=BAND, results=results, screens=list(rows.id), raw={k: [[s, t] for s, t in v] for k, v in raw.items()}),
          open(out_path, "w"))
sys.exit(0 if verdict == "train" else 3)
