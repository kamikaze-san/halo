"""Strict practice-screen score of a LoRA checkpoint with the whole update kept (RESULTS_halo.md §111).

Halo's weight push folds the adapter into bf16 weights and loses most of a small update, so the server's "trained" score
can miss what was learned. Here Transformers runs the model in bf16 except the adapted projections, whose weights are
held in fp32: untrained = base, trained = base + scale * B A, both through that same route, greedy, thinking off.
The two arms alternate screen by screen, so a cut run still gives paired results; the same command resumes.

Checks before any result counts: the cached greedy decode agrees with a full uncached forward (token log-probabilities), and the untrained arm
names the same action as the vLLM server's saved untrained replies on the first screens.

Needs halo (with screen_step) on PYTHONPATH.
  python exact_score.py --run-dir <bucket>/runs/main1 --step 250 --data <bucket>/data/screen_steps_v6/dev.parquet
"""
import argparse, base64, io, json, math, os, sys, time

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from transformers.utils import logging as hf_logging

from halo.environments.tasks.screen_step import SYSTEM_PROMPT, load_expected, parse_action, score_action

ARMS = ("untrained", "trained")
PREFIX = "base_model.model."


def say(*parts):
    print(f"[{time.strftime('%T')}]", *parts, flush=True)


def messages_of(prompt, image):
    # The column is the task text, or a conversation ending in a text user turn (as the environment accepts both).
    turns = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else [dict(turn) for turn in prompt]
    last = dict(turns[-1])
    last["content"] = [{"type": "text", "text": last["content"]}, {"type": "image", "image": image}]
    return [{"role": "system", "content": SYSTEM_PROMPT}, *turns[:-1], last]


def encode(processor, row, device):
    image = Image.open(io.BytesIO(base64.b64decode(row.screenshot_b64))).convert("RGB")
    inputs = processor.apply_chat_template(messages_of(row.prompt, image), tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False, return_dict=True, return_tensors="pt")
    return {k: v.to(device) for k, v in inputs.items() if k != "num_soft_tokens_per_image"}


def exact_weights(model, checkpoint, expected):
    """Per adapted module: (module, base weight in fp32, base + LoRA update in fp32)."""
    config = json.load(open(f"{checkpoint}/adapter_config.json"))
    assert not config.get("use_rslora") and not config.get("use_dora") and config.get("bias", "none") == "none"
    assert not config.get("rank_pattern") and not config.get("alpha_pattern") and not config.get("modules_to_save")
    scale = config["lora_alpha"] / config["r"]
    adapter = safe_open(f"{checkpoint}/adapter_model.safetensors", "pt")
    keys = sorted(adapter.keys())
    lora_a = [k for k in keys if k.endswith(".lora_A.weight")]
    assert 2 * len(lora_a) == len(keys), "the adapter holds tensors other than lora_A / lora_B pairs"
    assert not expected or len(lora_a) == expected, f"{len(lora_a)} adapted modules, {expected} expected"
    out, update, weight = [], 0.0, 0.0
    for key in lora_a:
        assert key.startswith(PREFIX), key
        module = model.get_submodule(key[len(PREFIX) : -len(".lora_A.weight")])
        assert type(module) is torch.nn.Linear and module.bias is None, (key, type(module))
        base = module.weight.detach().float()
        delta = scale * (adapter.get_tensor(key.replace("lora_A", "lora_B")).to(base.device).float()
                         @ adapter.get_tensor(key).to(base.device).float())
        assert delta.shape == base.shape
        update += float((delta.double() ** 2).sum())
        weight += float((base.double() ** 2).sum())
        out.append((module, base, base + delta))
    assert update > 0, "the adapter is zero"
    say(f"EXACT_WEIGHTS {len(out)} modules, scale {scale}, update/weight norm {(update / weight) ** 0.5:.2e}")
    return out


def use_arm(weights, arm):
    for module, base, trained in weights:
        w = base if arm == "untrained" else trained
        module.forward = lambda x, w=w: F.linear(x.float(), w).to(x.dtype)


def generate(model, processor, inputs, max_tokens, keep_logits=False):
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, use_cache=True, return_dict_in_generate=True, output_logits=keep_logits)
    new = out.sequences[0, inputs["input_ids"].shape[1] :]
    logits = torch.cat(out.logits).float() if keep_logits else None
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    cut = len(new) >= max_tokens and int(new[-1]) not in eos
    return processor.decode(new, skip_special_tokens=True), new, cut, logits


def uncached_check(model, inputs, new, cached):
    """The cached greedy decode against a full forward without a cache: share of the generated tokens the full forward
    would not have picked, mean |difference| in their log-probability, and the most the full forward prefers another
    token at any position (both in nats). bf16 logits come in steps, so near-ties flip without anything being wrong."""
    ids = torch.cat([inputs["input_ids"], new[None]], 1)
    full = dict(inputs, input_ids=ids, attention_mask=torch.ones_like(ids))
    if "mm_token_type_ids" in inputs:
        marks = inputs["mm_token_type_ids"]
        full["mm_token_type_ids"] = torch.cat([marks, marks.new_zeros(1, len(new))], 1)
    with torch.no_grad():
        logits = model(**full, use_cache=False, logits_to_keep=len(new) + 1).logits[0, :-1].float()
    other = F.log_softmax(logits, -1)
    chosen = other.gather(1, new[:, None])[:, 0]
    mine = F.log_softmax(cached, -1).gather(1, new[:, None])[:, 0]
    return dict(differ=float((other.argmax(-1) != new).float().mean()), mean_logp=float((chosen - mine).abs().mean()),
                worst_gap=float((other.max(-1).values - chosen).max()))


def graded(row, reply, cut):
    """Strict grade, as the evaluation command does it: a cut or empty reply scores 0."""
    if cut or not (reply or "").strip():
        return 0.0
    return score_action(parse_action(reply), load_expected(row.answer), 0.0, "exact")


def action_name(reply):
    action = parse_action(reply or "")
    return action.get("name") if action else None


def load_done(path):
    return {r["id"]: r for r in map(json.loads, open(path))} if os.path.exists(path) else {}


def save(path, rows):
    with open(path + ".part", "w") as handle:
        for r in rows.values():
            handle.write(json.dumps(r) + "\n")
    os.replace(path + ".part", path)


def summarize(rows, done, total):
    ids = [i for i in done["untrained"] if i in done["trained"]]
    if not ids:
        say("EXACT_SUMMARY no screen has both arms yet")
        return None
    a, b = done["untrained"], done["trained"]
    right = lambda r: r["reward"] > 0.999
    bad = lambda r: action_name(r["reply"]) is None
    won = sum(right(b[i]) and not right(a[i]) for i in ids)
    lost = sum(right(a[i]) and not right(b[i]) for i in ids)
    p = min(1.0, 2 * sum(math.comb(won + lost, k) for k in range(min(won, lost) + 1)) / 2 ** (won + lost)) if won + lost else 1.0
    kinds = {}
    for i in ids:
        k = kinds.setdefault(rows[i], [0, 0, 0])
        k[0] += 1
        k[1] += right(a[i])
        k[2] += right(b[i])
    result = dict(screens=len(ids), of=total, untrained_right=sum(right(a[i]) for i in ids),
                  trained_right=sum(right(b[i]) for i in ids), only_trained=won, only_untrained=lost, p=p,
                  replies_changed=sum(a[i]["reply"] != b[i]["reply"] for i in ids),
                  malformed_untrained=sum(bad(a[i]) for i in ids), malformed_trained=sum(bad(b[i]) for i in ids),
                  by_action={k: dict(n=v[0], untrained=v[1], trained=v[2]) for k, v in sorted(kinds.items())})
    say(f"EXACT_SUMMARY screens {len(ids)}/{total}  untrained right {result['untrained_right']}  trained right "
        f"{result['trained_right']}  only trained {won}  only untrained {lost}  p={p:.3f}  replies changed "
        f"{result['replies_changed']}  malformed {result['malformed_untrained']} -> {result['malformed_trained']}")
    for kind, v in result["by_action"].items():
        say(f"EXACT_KIND {kind} n={v['n']} untrained {v['untrained']} trained {v['trained']}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", default="", help="suffix of the output directory, for another build of the model")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--expect-adapted", type=int, default=115, help="0: any number")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--budget-s", type=int, default=0, help="stop cleanly after this long; the same command resumes")
    ap.add_argument("--check-n", type=int, default=24)
    ap.add_argument("--min-agree", type=float, default=0.75, help="untrained action names equal to the server's")
    ap.add_argument("--max-uncached", type=float, default=0.15, help="share of tokens a full forward picks differently")
    ap.add_argument("--max-logp", type=float, default=0.05, help="mean |log-probability difference|, cached vs full, nats")
    ap.add_argument("--max-gap", type=float, default=1.0, help="most a full forward may prefer another token, nats")
    args = ap.parse_args()
    hf_logging.set_verbosity_warning()
    started = time.time()

    checkpoint = f"{args.run_dir}/train/checkpoint-{args.step}"
    assert os.path.exists(f"{checkpoint}/trainer_state.json"), f"{checkpoint} is missing or incomplete"
    out_dir = f"{args.run_dir}/exact_step{args.step}{args.tag}"
    os.makedirs(out_dir, exist_ok=True)
    data = pd.read_parquet(args.data).sample(frac=1, random_state=0)  # shuffled, so a cut run is a fair sample
    data = data.head(args.limit) if args.limit else data
    kinds = {row.id: load_expected(row.answer)["name"] for row in data.itertuples()}
    assert len(kinds) == len(data), "screen ids repeat"
    server_path = f"{args.run_dir}/untrained.replies.jsonl"
    server = load_done(server_path)
    assert not args.check_n or set(kinds) <= set(server), f"the server's untrained replies do not cover the screens: {server_path}"

    # The local grader must reproduce the evaluation command's grades of the server's own replies.
    shared = [row for row in data.itertuples() if row.id in server]
    differ = [row.id for row in shared if abs(graded(row, server[row.id]["reply"], False) - (server[row.id]["reward"] or 0.0)) > 1e-9]
    say(f"GRADER_CHECK {len(shared)} server replies, {len(differ)} graded differently")
    assert not differ, differ[:5]

    processor = AutoProcessor.from_pretrained(args.model)
    config = yaml.safe_load(open(f"{args.run_dir}/pilot.yaml"))
    if config.get("image_max_soft_tokens"):
        processor.image_processor.max_soft_tokens = config["image_max_soft_tokens"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    implementation = "sdpa"
    if device == "cuda":
        from halo.model_loading.model_preparation import apply_family_patches

        implementation = apply_family_patches(AutoConfig.from_pretrained(args.model), "sdpa")
    say(f"LOADING {args.model} attention={implementation} image budget={config.get('image_max_soft_tokens')}")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32, attn_implementation=implementation,
        device_map=device).eval()
    weights = exact_weights(model, checkpoint, args.expect_adapted)
    say(f"LOADED after {time.time() - started:.0f} s")

    done = {arm: load_done(f"{out_dir}/{arm}.jsonl") for arm in ARMS}
    say(f"RESUME untrained {len(done['untrained'])} trained {len(done['trained'])} replies already saved")
    checks, agree_checked, new_replies, cut_short = [], False, 0, False
    order = list(data.itertuples())
    for n, row in enumerate(order):
        todo = [arm for arm in ARMS if row.id not in done[arm]]
        if todo and args.budget_s and time.time() - started > args.budget_s:
            cut_short = True
            break
        if todo:
            inputs = encode(processor, row, device)
            if n == 0 or new_replies == 0:
                found = int((inputs["input_ids"] == processor.image_token_id).sum())
                say(f"PROMPT tokens {inputs['input_ids'].shape[1]} of which image {found}")
        for arm in todo:
            use_arm(weights, arm)
            t = time.time()
            check = len(checks) < 4
            reply, new, cut, logits = generate(model, processor, inputs, args.max_tokens, keep_logits=check)
            done[arm][row.id] = dict(id=row.id, reply=reply, reward=graded(row, reply, cut), cut=cut,
                                     tokens=len(new), seconds=round(time.time() - t, 2))
            new_replies += 1
            if check:
                c = uncached_check(model, inputs, new, logits)
                say(f"UNCACHED_CHECK {arm} {len(new)} tokens, {c['differ']:.1%} differ, mean |logp diff| "
                    f"{c['mean_logp']:.4f}, worst gap {c['worst_gap']:.3f}, reply {reply[:160]!r}")
                assert (c["differ"] <= args.max_uncached and c["mean_logp"] <= args.max_logp
                        and c["worst_gap"] <= args.max_gap), "cached decoding disagrees with a full forward"
                checks.append(dict(arm=arm, tokens=len(new), **c))
                del logits
        if args.check_n and not agree_checked and (n + 1 == min(args.check_n, len(order))):
            first = [r.id for r in order[: n + 1]]
            names = sum(action_name(done["untrained"][i]["reply"]) == action_name(server[i]["reply"]) for i in first)
            grades = sum((done["untrained"][i]["reward"] > 0.999) == ((server[i]["reward"] or 0) > 0.999) for i in first)
            texts = sum(done["untrained"][i]["reply"] == server[i]["reply"] for i in first)
            say(f"SERVER_AGREEMENT first {len(first)} screens: same action name {names}, same right/wrong {grades}, same text {texts}")
            if names / len(first) < args.min_agree:
                for arm in ARMS:
                    save(f"{out_dir}/{arm}.jsonl", done[arm])
                raise SystemExit("EXACT_FAILED the untrained arm does not behave like the server; check the prompt path")
            agree_checked = True
        if todo and (n % 8 == 7 or n < 2):
            for arm in ARMS:
                save(f"{out_dir}/{arm}.jsonl", done[arm])
            say(f"SCREENS {n + 1}/{len(order)} after {time.time() - started:.0f} s")
    for arm in ARMS:
        save(f"{out_dir}/{arm}.jsonl", done[arm])
    result = summarize(kinds, done, len(order))
    if result:
        result["server_agreement_checked"] = agree_checked or not args.check_n
        result["complete"] = not cut_short and result["screens"] == len(order)
        result["uncached_checks"] = checks
        if not result["server_agreement_checked"]:
            say("EXACT_UNVERIFIED cut before the server-agreement check; resume before reading these numbers")
        with open(f"{out_dir}/summary.json", "w") as handle:
            json.dump(result, handle, indent=1)
    say("EXACT_CUT time budget reached; the same command resumes" if cut_short else "EXACT_DONE")


if __name__ == "__main__":
    sys.exit(main())
