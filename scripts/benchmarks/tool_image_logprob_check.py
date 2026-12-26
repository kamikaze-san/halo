#!/usr/bin/env python
"""Tool-message image check on Gemma 4 (Halo #399): the engine's view of a conversation whose `tool` message carries
an image, against the trainer's view of the same messages. Prints lines starting TIC_ and, only when every expected
record exists, TOOL_IMAGE_CHECK_DONE.
  ids     engine prompt ids vs the ids the trainer's processor renders for the same messages, id by id
  logps   engine sampled log-probs vs the trainer's plain forward on the engine's ids with the port's pixels, on the
          turn after the image, a text-only turn and a later turn that still holds the image; bf16, then the same
          weights upcast to fp32 (`@fp32`, with its distance to the bf16 forward); every token more than 1 nat off is
          listed (TIC_BIG: position, token, engine and trainer values); signed means beside the absolute ones
  swap    the same ids with the other same-size image: only the log-probs can show it
  mask    `causal_image`: the same pixels without mm_token_type_ids, so Gemma 4 sees the image through a causal mask
  loader  a transparent PNG and an EXIF-oriented JPEG, with the port's loader and with a plain convert("RGB")
MODE=real: serves MODEL_DIR with vLLM (Halo's flags), asks, stops it, then loads the weights as the trainer; the fp32
  pass needs a GPU with about 110 GB free (an H200).
MODE=rehearse: a fake engine in this process and a tiny random Gemma 4 (TIC_DEVICE=cpu|mps), to prove the plumbing and
  that the comparison can tell right from wrong before any GPU is paid for.
"""

import base64
import contextlib
import hashlib
import http.server
import importlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

import torch
import transformers
from PIL import Image, ImageDraw, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

from halo.environments.episodes.messages import IMAGE_PART_TYPE, Message, image_part
from halo.environments.rollouts.engine_wire import capture_generation_tokens
from halo.trainers.grpo.environmental.vision_rows import ImageRowEncoder, view_images

MODE = os.environ.get("TIC_MODE", "real")
MODEL_DIR = os.environ.get("MODEL_DIR", "/tmp/model")
DEVICE = os.environ.get("TIC_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
PORT = int(os.environ.get("TIC_PORT", "8000"))
SERVED = "gemma"
SIZE = (448, 336)
MAX_TOKENS = int(os.environ.get("TIC_MAX_TOKENS", "40"))
SEEDS = [int(x) for x in os.environ.get("TIC_SEEDS", "7,8,9").split(",")]
LOG_DIR = os.environ.get("TIC_LOG_DIR", "/tmp")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "screenshot",
            "description": "Capture the screen.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
CALL = {"id": "call_1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}
TASK = "Take a screenshot, then say in one sentence which shapes you see and what colour each is."
BASE_CASES = [
    "text_only", "jpeg_A", "jpeg_B", "png_alpha", "png_flat_control", "jpeg_exif6", "jpeg_rot_control", "turn2_after_A",
]  # fmt: skip
# every case is asked once per seed: a case's name is "<case>#<seed>"
CASES = [f"{case}#{seed}" for case in BASE_CASES for seed in SEEDS]


def say(tag, **kw):
    print("TIC_" + tag + " " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


# ---------- pictures ----------------------------------------------------------------------------------------------
def shapes(kind: str) -> Image.Image:
    image = Image.new("RGB", SIZE, (235, 235, 235))
    draw = ImageDraw.Draw(image)
    if kind == "A":
        draw.rectangle([20, 20, 200, 140], fill=(220, 30, 30))
        draw.ellipse([260, 180, 420, 320], fill=(30, 60, 220))
    else:
        draw.rectangle([240, 180, 420, 310], fill=(30, 170, 60))
        draw.polygon([(40, 300), (120, 170), (200, 300)], fill=(240, 200, 20))
    return image


def jpeg_bytes(image: Image.Image, exif_orientation: int | None = None) -> bytes:
    buffer = io.BytesIO()
    extra = {}
    if exif_orientation:
        tags = Image.Exif()
        tags[0x0112] = exif_orientation
        extra["exif"] = tags.tobytes()
    image.save(buffer, "JPEG", quality=95, **extra)
    return buffer.getvalue()


def alpha_png() -> bytes:
    """Opaque red box and half-transparent blue disc on a fully transparent field whose stored colour is black: the
    old plain convert shows black, vLLM's loader white."""
    image = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle([20, 20, 200, 140], fill=(220, 30, 30, 255))
    draw.ellipse([260, 180, 420, 320], fill=(30, 60, 220, 128))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


# ---------- messages (Halo's own Message objects and content parts) --------------------------------------------------
def build_cases():
    def convo(tool_content):
        return [
            Message.user(TASK),
            Message.assistant("", tool_calls=[CALL]),
            Message.tool(tool_content, "call_1", "screenshot"),
        ]

    def shot(data, mime="image/jpeg"):
        return [{"type": "text", "text": "Screenshot captured."}, image_part(data, mime)]

    raw = {
        "A": jpeg_bytes(shapes("A")),
        "B": jpeg_bytes(shapes("B")),
        "png": alpha_png(),
        "exif6": jpeg_bytes(shapes("A"), exif_orientation=6),
    }
    # Controls: the same pictures with the loader's work done beforehand, as plain files. If the engine-vs-trainer gap of
    # a control equals its twin's, what remains is the model's own numeric noise on that content, not the loader.
    flat = vllm_like_load(raw["png"])  # transparency pasted on white
    flat_png = io.BytesIO()
    flat.save(flat_png, "PNG")
    upright = vllm_like_load(raw["exif6"])  # turned upright, no tag left
    cases = {}
    for seed in SEEDS:
        cases.update(
            {
                f"text_only#{seed}": convo("Screenshot captured (no image)."),
                f"jpeg_A#{seed}": convo(shot(raw["A"])),
                f"jpeg_B#{seed}": convo(shot(raw["B"])),
                f"png_alpha#{seed}": convo(shot(raw["png"], "image/png")),
                f"png_flat_control#{seed}": convo(shot(flat_png.getvalue(), "image/png")),
                f"jpeg_exif6#{seed}": convo(shot(raw["exif6"])),
                f"jpeg_rot_control#{seed}": convo(shot(jpeg_bytes(upright))),
            }
        )
    return cases, raw


def hf_conversation(messages):
    """The same messages in the form a chat template reads: image parts as placeholders, call arguments as objects."""
    conversation = []
    for m in messages:
        entry = {"role": m.role}
        if isinstance(m.content, str):
            entry["content"] = m.content
        else:
            entry["content"] = [
                {"type": "text", "text": p["text"]} if p["type"] == "text" else {"type": "image"} for p in m.content
            ]
        if m.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])},
                }
                for c in m.tool_calls
            ]
        if m.role == "tool":
            entry["tool_call_id"] = m.tool_call_id
            entry["name"] = m.name
        conversation.append(entry)
    return conversation


def render(processor, messages, images):
    """What the trainer's processor makes of these messages: the ids, and the processor's own tensors."""
    text = processor.apply_chat_template(
        hf_conversation(messages), tools=TOOLS, tokenize=False, add_generation_prompt=True
    )
    return processor(text=text, images=images or None, add_special_tokens=False, return_tensors="pt")


def old_loader_images(messages):
    """What the port loaded before 24 Dec: Image.open(...).convert("RGB"), no orientation, no paste on white."""
    images = []
    for m in messages:
        if isinstance(m.content, list):
            for part in m.content:
                if part.get("type") == IMAGE_PART_TYPE:
                    data = base64.b64decode(part["image_url"]["url"].split(";base64,", 1)[1])
                    images.append(Image.open(io.BytesIO(data)).convert("RGB"))
    return images


# ---------- the engine -----------------------------------------------------------------------------------------------
def engine_call(messages, seed) -> dict:
    payload = {
        "model": SERVED,
        "messages": [m.to_dict() for m in messages],
        "tools": TOOLS,
        "max_tokens": MAX_TOKENS,
        "temperature": 1.0,
        # the model's generation_config would otherwise set top_k/top_p, and the "processed" log-probs would be the
        # renormalised ones, above the trainer's plain softmax for no fault of the code under test
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "seed": seed,
        "logprobs": True,
        "top_logprobs": 0,
        "return_token_ids": True,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as reply:
            data = json.load(reply)
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": e.read().decode(errors="replace")[:600]}
    except Exception as e:  # noqa: BLE001 - recorded, the other cases still run
        return {"status": -1, "error": f"{type(e).__name__}: {e}"[:600]}
    choice = data["choices"][0]
    ids, logps, prompt_ids = capture_generation_tokens(choice, data, "vllm")
    return {
        "status": 200,
        "prompt_ids": prompt_ids,
        "ids": ids,
        "logps": logps,
        "text": (choice["message"].get("content") or ""),
    }


def run_engine_phase(cases):
    """Every case asked of the engine, once per seed; a later turn is built from its own seed's first answer."""
    results = {}
    for key in CASES:
        name, seed = key.split("#")
        if name == "turn2_after_A":
            first = results.get(f"jpeg_A#{seed}", {})
            if first.get("status") != 200:
                results[key] = {"status": -2, "error": "jpeg_A did not answer, so no later turn can be built"}
                continue
            cases[key] = [
                *cases[f"jpeg_A#{seed}"],
                Message.assistant(first["text"] or "A red box and a blue disc."),
                Message.user("Which corner of the screen is the largest shape in?"),
            ]
        t = time.time()
        results[key] = engine_call(cases[key], int(seed))
        r = results[key]
        say(
            "ENGINE",
            case=key,
            status=r["status"],
            prompt_len=len(r.get("prompt_ids") or []),
            completion_len=len(r.get("ids") or []),
            seconds=round(time.time() - t, 1),
            error=(r.get("error") or "").replace("\n", " ")[:300] or "-",
        )
    return results


def start_vllm():
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="0")
    command = [
        "vllm", "serve", MODEL_DIR, "--served-model-name", SERVED, "--port", str(PORT), "--dtype", "auto",
        "--moe-backend", "triton", "--max-model-len", "16384", "--gpu-memory-utilization", "0.85",
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--limit-mm-per-prompt", '{"image": 4}',
    ]  # fmt: skip
    say("ENGINE_START", cmd=" ".join(command[:3]) + " ...")
    with open(os.path.join(LOG_DIR, "vllm.log"), "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    deadline = time.time() + 15 * 60
    while time.time() < deadline:
        if process.poll() is not None:
            with open(os.path.join(LOG_DIR, "vllm.log")) as log_file:
                tail = log_file.read()[-1500:]
            raise RuntimeError(f"vLLM exited during startup rc={process.returncode}: {tail}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            say("ENGINE_READY", seconds=round(time.time() - (deadline - 15 * 60)))
            return process
        except Exception:  # noqa: BLE001
            time.sleep(5)
    stop_vllm(process)
    raise RuntimeError("vLLM not healthy in 15 minutes")


def stop_vllm(process):
    """Our own server only, by its process group (it was started in a new session)."""
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(30)
    say("ENGINE_STOPPED", rc=process.returncode)


# ---------- the rehearsal engine: a fake server with an independent copy of vLLM's image loading ------------------
def vllm_like_load(data: bytes) -> Image.Image:
    """vLLM's ImageMediaIO read of these bytes (open, EXIF transpose, RGB with transparency pasted on white)."""
    image = Image.open(io.BytesIO(data))
    with contextlib.suppress(Exception):
        image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.split()[3])
        return flat
    return image.convert("RGB")


def start_fake_engine(processor, model):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = [Message.from_dict(m) for m in body["messages"]]
            fault = os.environ.get("TIC_FAKE_FAULT")  # rehearsal only: what a refusing or image-dropping engine does
            has_tool_image = any(m.role == "tool" and isinstance(m.content, list) for m in messages)
            if fault == "400" and has_tool_image:
                raw = json.dumps({"error": "image in a tool message is not supported"}).encode()
                self.send_response(400)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            images = []
            for m in messages:
                if isinstance(m.content, list):
                    for part in m.content:
                        if part["type"] == "image_url" and fault != "drop":
                            data = base64.b64decode(part["image_url"]["url"].split(";base64,", 1)[1])
                            images.append(vllm_like_load(data))
            encoded = render(processor, messages, images)
            prompt = encoded["input_ids"][0].tolist()
            generator = torch.Generator().manual_seed(body["seed"])
            ids, logps = [], []
            with torch.no_grad():
                for _ in range(body["max_tokens"]):
                    full = torch.tensor([prompt + ids], device=DEVICE)
                    kw = {"input_ids": full, "attention_mask": torch.ones_like(full), "use_cache": False}
                    if "pixel_values" in encoded:
                        kw["pixel_values"] = encoded["pixel_values"].to(DEVICE)
                        kw["image_position_ids"] = encoded["image_position_ids"].to(DEVICE)
                        kw["mm_token_type_ids"] = (full == processor.image_token_id).long()
                    row = model(**kw).logits[0, -1].float().log_softmax(-1).cpu()
                    token = int(torch.multinomial(row.exp(), 1, generator=generator))
                    ids.append(token)
                    logps.append(float(row[token]))
            reply = {
                "prompt_token_ids": prompt,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a red box and a blue disc"},
                        "logprobs": {
                            "content": [
                                {"token": f"token_id:{t}", "logprob": lp} for t, lp in zip(ids, logps, strict=True)
                            ]
                        },
                    }
                ],
            }
            raw = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ---------- the trainer's side -----------------------------------------------------------------------------------------
def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


@torch.no_grad()
def trainer_logps(model, image_token_id, held, prompt_ids, completion_ids, bidirectional=True):
    """The completion's log-probs from a plain forward. ``bidirectional=False`` leaves out ``mm_token_type_ids``, which
    gives Gemma 4 a causal mask over the image instead of the both-ways one vLLM uses inside it."""
    full = torch.tensor([[*prompt_ids, *completion_ids]], device=DEVICE)
    kw = {"input_ids": full, "attention_mask": torch.ones_like(full), "use_cache": False}
    if held is not None:
        kw["pixel_values"] = held.pixel_values.to(DEVICE)
        kw[held.layout_key] = held.layout.to(DEVICE)
        if bidirectional:
            kw["mm_token_type_ids"] = (full == image_token_id).long()
    logits = model(**kw).logits[0, len(prompt_ids) - 1 : -1].float()
    chosen = torch.tensor(completion_ids, device=DEVICE)[:, None]
    return logits.log_softmax(-1).gather(1, chosen).squeeze(1).cpu()


KEPT_BF16 = {}


def big_gaps(tokenizer, mine, engine_lp, prompt_len, ids, bf16=None, threshold=1.0):
    """Every completion token whose trainer log-prob is more than ``threshold`` nats from the engine's (or, in the fp32
    pass, whose bf16 log-prob was): position, token, the engine's value and the trainer's."""
    rows = []
    for i, (m, e) in enumerate(zip(mine.tolist(), engine_lp.tolist(), strict=True)):
        if abs(m - e) > threshold or (bf16 is not None and abs(bf16[i] - e) > threshold):
            row = {
                "pos": i,
                "abs_pos": prompt_len + i,
                "token": ids[i],
                "text": tokenizer.decode([ids[i]]),
                "engine": round(e, 3),
                "trainer": round(m, 3),
            }
            if bf16 is not None:
                row["trainer_bf16"] = round(bf16[i], 3)
            rows.append(row)
    return rows


def compare(cases, engine, processor, model, report=None, precision="bf16"):
    """One dict per case of what the trainer's side makes of the engine's answer. The bf16 pass runs every variant; the
    fp32 pass (the same weights, upcast) scores the matched images again on the same ids."""
    encoder = ImageRowEncoder(processor)
    token = encoder.image_token_id
    tag = "" if precision == "bf16" else f"@{precision}"
    swap_of = {"jpeg_A": "jpeg_B", "jpeg_B": "jpeg_A"}  # base names; the twin is the same seed's
    report = {} if report is None else report
    for name in CASES:
        r = engine[name]
        entry = report.setdefault(name, {"engine_status": r["status"]})
        if r["status"] != 200 or not r.get("prompt_ids") or not r.get("ids") or r.get("logps") is None:
            if precision == "bf16":
                entry["skipped"] = r.get("error") or "the engine returned no ids or log-probs"
                say("SKIP", case=name, why=entry["skipped"].replace("\n", " ")[:200])
            continue
        messages = cases[name]
        images = view_images(messages)
        base, seed = name.split("#")
        variants = {"matched": images}
        if precision == "bf16":
            trainer_ids = render(processor, messages, images)["input_ids"][0].tolist()
            diff = first_difference(r["prompt_ids"], trainer_ids)
            entry.update(
                ids_equal=diff is None,
                first_diff=diff,
                engine_prompt_len=len(r["prompt_ids"]),
                trainer_prompt_len=len(trainer_ids),
                engine_image_tokens=sum(t == token for t in r["prompt_ids"]),
                trainer_image_tokens=sum(t == token for t in trainer_ids),
                images=len(images),
                completion_ids_sha=hashlib.sha1(json.dumps(r["ids"]).encode()).hexdigest()[:12],
            )
            say(
                "IDS",
                case=name,
                **{
                    k: entry[k]
                    for k in (
                        "ids_equal",
                        "first_diff",
                        "engine_prompt_len",
                        "trainer_prompt_len",
                        "engine_image_tokens",
                        "trainer_image_tokens",
                        "images",
                        "completion_ids_sha",
                    )
                },
            )
            if base in swap_of:
                variants["swapped"] = view_images(cases[f"{swap_of[base]}#{seed}"])
            if base in ("png_alpha", "jpeg_exif6"):
                variants["old_loader"] = old_loader_images(messages)
            if images:
                variants["causal_image"] = (
                    images  # the same pixels, no mm_token_type_ids: a causal mask over the image
                )
        logps = entry.setdefault("logps", {})
        for variant, used in variants.items():
            key = variant + tag
            try:
                held = encoder.encode(used, r["prompt_ids"]) if used else None
                mine = trainer_logps(
                    model, token, held, r["prompt_ids"], r["ids"], bidirectional=variant != "causal_image"
                )
                engine_lp = torch.tensor(r["logps"])
                gap = (mine - engine_lp).abs()
                row = {
                    "mean_abs": round(float(gap.mean()), 4),
                    "max_abs": round(float(gap.max()), 4),
                    "sum_diff": round(float((mine - engine_lp).sum()), 4),
                    "signed_mean": round(float((mine - engine_lp).mean()), 4),
                    "gaps": [round(float(g), 3) for g in gap] if variant == "matched" else None,
                    "tokens": len(gap),
                    "image_size": [list(i.size) for i in used],
                }
                if variant == "matched":
                    bf16 = None
                    if precision == "bf16":
                        KEPT_BF16[name] = mine.tolist()
                    else:
                        bf16 = KEPT_BF16[name]
                        between = (mine - torch.tensor(bf16)).abs()
                        row["vs_trainer_bf16_mean_abs"] = round(float(between.mean()), 4)
                        row["vs_trainer_bf16_max_abs"] = round(float(between.max()), 4)
                    row["over_1_nat"] = big_gaps(
                        processor.tokenizer, mine, engine_lp, len(r["prompt_ids"]), r["ids"], bf16
                    )
            except ValueError as e:
                row = {"refused": str(e)[:200]}
            logps[key] = row
            say("LOGPS", case=name, variant=key, **{k: v for k, v in row.items() if k != "over_1_nat"})
            for big in row.get("over_1_nat", []):
                say("BIG", case=name, variant=key, **big)
    return report


def aggregate(report) -> dict:
    """Per base case and variant, over its seeds: token-weighted mean gap, the largest single-token gap, tokens, and the
    share of tokens whose gap is above 0.5 nats."""
    pooled = {}
    for key, entry in report.items():
        base = key.split("#")[0]
        for variant, row in entry.get("logps", {}).items():
            if "mean_abs" not in row:
                continue
            slot = pooled.setdefault(base, {}).setdefault(
                variant, {"w": 0.0, "n": 0, "max": 0.0, "over": 0, "gaps": [], "sum": 0.0}
            )
            slot["w"] += row["mean_abs"] * row["tokens"]
            slot["sum"] += row.get("sum_diff", 0.0)
            slot["n"] += row["tokens"]
            slot["max"] = max(slot["max"], row["max_abs"])
            if row.get("gaps"):
                slot["gaps"] += row["gaps"]
    out = {}
    for base, variants in pooled.items():
        for variant, slot in variants.items():
            gaps = sorted(slot["gaps"])
            out.setdefault(base, {})[variant] = {
                "tokens": slot["n"],
                "mean_abs": round(slot["w"] / slot["n"], 4),
                "signed_mean": round(slot["sum"] / slot["n"], 4),
                "max_abs": slot["max"],
                "median_abs": round(gaps[len(gaps) // 2], 4) if gaps else None,
                "share_over_0.5": round(sum(g > 0.5 for g in gaps) / len(gaps), 3) if gaps else None,
            }
    return out


def verify_complete(report) -> list[str]:
    """What is missing for the report to count as complete: every case has an engine record, and an answered case has
    an id comparison and a matched log-prob row."""
    missing = []
    for name in CASES:
        entry = report.get(name)
        if entry is None:
            missing.append(f"{name}: no record")
        elif (
            entry["engine_status"] == 200
            and "skipped" not in entry
            and (
                "ids_equal" not in entry
                or "matched" not in entry.get("logps", {})
                or "matched@fp32" not in entry["logps"]
            )
        ):
            missing.append(f"{name}: no comparison")
    return missing


def main():
    start = time.time()
    say("ENV", mode=MODE, device=DEVICE, torch=torch.__version__, model_dir=MODEL_DIR)
    say("ENV", transformers=transformers.__version__)
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    cases, _raw = build_cases()
    server = process = None
    if MODE == "rehearse":
        tiny_models = importlib.import_module("tests.common.tiny_models")  # a dev-tree helper, rehearsal only

        torch.manual_seed(0)
        model = (
            tiny_models.tiny_family_model(tiny_models.TINY_MOE_VLM_FAMILIES["gemma4"], processor.tokenizer)
            .to(DEVICE)
            .eval()
        )
        model.config.get_text_config().use_bidirectional_attention = "vision"  # the real checkpoint's setting
        server = start_fake_engine(processor, model)
        engine = run_engine_phase(cases)
        server.shutdown()
    else:
        process = start_vllm()
        try:
            engine = run_engine_phase(cases)
        finally:
            stop_vllm(process)
        free_gb = None
        for _ in range(24):
            free_gb = torch.cuda.mem_get_info()[0] / 2**30
            if free_gb > 80:
                break
            time.sleep(5)
        say("GPU_FREE", gb=round(free_gb, 1))
        model = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map={"": 0}).eval()
        say("TRAINER_LOADED", seconds=round(time.time() - start), cls=type(model).__name__)
    say(
        "ENV",
        bidirectional_attention=str(model.config.get_text_config().use_bidirectional_attention),
        attn_implementation=str(model.config._attn_implementation),
    )
    report = compare(cases, engine, processor, model)
    model = model.float()  # the same bf16 values, held in fp32: an exact upcast, so this pass is the reference forward
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    say("SUMMARY_BF16", json=json.dumps(report))
    say("FP32", seconds=round(time.time() - start))
    try:
        report = compare(cases, engine, processor, model, report=report, precision="fp32")
    except Exception:  # noqa: BLE001 - the bf16 rows are already printed; the fp32 pass gets one more try below
        traceback.print_exc()
        say("FP32_RETRY", why="the fp32 forward failed; trying the eager experts path")
        model.set_experts_implementation("eager")
        report = compare(cases, engine, processor, model, report=report, precision="fp32")
    missing = verify_complete(report)
    for base, variants in aggregate(report).items():
        for variant, row in variants.items():
            say("AGG", case=base, variant=variant, **row)
    say("SUMMARY", json=json.dumps(report))
    if missing:
        print("TOOL_IMAGE_CHECK_INCOMPLETE: " + "; ".join(missing), flush=True)
        return 1
    compared = sum("ids_equal" in e for e in report.values())
    say("DONE", seconds=round(time.time() - start), compared=compared, skipped=len(report) - compared)
    print(f"TOOL_IMAGE_CHECK_DONE compared={compared} skipped={len(report) - compared}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("TOOL_IMAGE_CHECK_FAILED", flush=True)
        rc = 2
    sys.exit(rc)
