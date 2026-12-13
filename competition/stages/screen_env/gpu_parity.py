"""Does a real vLLM server give the trainer what image environmental GRPO relies on?
  1. prompt_token_ids of a screenshot request hold the same number of image tokens as the processor expands (and, informative,
     are the ids a local render gives);
  2. sampled ids come back as token_id:N with log-probs;
  3. a plain Transformers forward over the server's ids and the processor's pixels reproduces those log-probs (blank pixels as control).
One GPU: starts `vllm serve`, collects, stops it, then loads the model. With --base-url it uses a running server (CPU rehearsal
against cpu_e2e/fake_vllm.py). Prints PARITY_* lines; no uploads, no secrets.
"""
import argparse, base64, io, json, os, signal, statistics, subprocess, sys, time, urllib.request

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
ap.add_argument("--base-url", default=None)
ap.add_argument("--device", default="cuda")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--max-tokens", type=int, default=48)
ap.add_argument("--server-wait-min", type=float, default=15)
args = ap.parse_args()

SYSTEM = ('You are a web browsing agent. You see one screenshot of the current page. Reply with ONE JSON object only: '
          '{"action": {...}} with name click (point [y,x] 0-1000), scroll or keyboard_type.')


def screenshot(i, size):
    image = Image.new("RGB", size, (245, 245, 245)); d = ImageDraw.Draw(image)
    d.rectangle([0, 0, size[0], 60], fill=(35, 47, 62))
    for k in range(6):
        y = 100 + k * (size[1] - 160) // 6
        d.rectangle([60, y, 60 + 220 + 40 * ((i + k) % 5), y + 36], fill=(40 * ((i + k) % 6), 110, 200)); d.text((70, y + 12), f"Result {i}-{k}: add to cart", fill="white")
    buffer = io.BytesIO(); image.save(buffer, "JPEG", quality=85); return buffer.getvalue()


CASES = [("Open the first result.", s) for s in [(1280, 720), (1920, 1080), (1024, 768), (800, 1200), (1280, 720)]] + [("Say hello in JSON.", None)]
requests_ = []
for i, (task, size) in enumerate(CASES):
    jpeg = None if size is None else screenshot(i, size)
    text = f"Task: {task}\nSteps so far:\n(none)\nNext step JSON:"
    content = text if jpeg is None else [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}]
    requests_.append((text, jpeg, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]))


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


server = None
base = args.base_url
if base is None:
    base = "http://127.0.0.1:8000/v1"
    command = ["vllm", "serve", args.model, "--port", "8000", "--dtype", "auto", "--gpu-memory-utilization", "0.9", "--max-model-len", "8192",
               "--moe-backend", "triton", "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching"]
    log = open("/tmp/vllm.log", "w")
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    started = time.time(); beat = 0
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5); break
        except Exception:
            if server.poll() is not None or time.time() - started > args.server_wait_min * 60:
                print(open("/tmp/vllm.log").read()[-6000:]); print("PARITY_FAILED server did not start"); sys.exit(1)
            if time.time() - beat > 60:
                beat = time.time(); tail = open("/tmp/vllm.log").read().strip().splitlines()[-1:] or [""]
                print(f"waiting for server {int(time.time() - started)} s: {tail[0][:200]}", flush=True)
            time.sleep(5)
    print(f"PARITY_SERVER_UP after {int(time.time() - started)} s", flush=True)

captured = []
try:
    for text, jpeg, messages in requests_:
        data = post(base + "/chat/completions", {"model": args.model, "messages": messages, "temperature": 1.0, "top_p": 1.0, "max_tokens": args.max_tokens,
                                                 "logprobs": True, "top_logprobs": 0, "return_token_ids": True, "seed": 7,
                                                 "chat_template_kwargs": {"enable_thinking": False}})
        choice = data["choices"][0]; entries = (choice.get("logprobs") or {}).get("content") or []
        tokens = [e["token"] for e in entries]
        if not entries or not all(t.startswith("token_id:") for t in tokens) or not data.get("prompt_token_ids"):
            print("PARITY_FAILED response lacks token_id entries or prompt_token_ids:", json.dumps(data)[:800]); sys.exit(1)
        captured.append(dict(prompt=data["prompt_token_ids"], ids=[int(t[9:]) for t in tokens], logps=[e["logprob"] for e in entries],
                             reply=choice["message"].get("content"), finish=choice.get("finish_reason")))
        print(f"PARITY_REPLY {json.dumps(captured[-1]['reply'])[:200]} finish={captured[-1]['finish']}", flush=True)
finally:
    if server is not None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL); server.wait(60)
        time.sleep(15); print("PARITY_SERVER_STOPPED", flush=True)

processor = AutoProcessor.from_pretrained(args.model)
image_token = processor.image_token_id
local = []
for (text, jpeg, messages), got in zip(requests_, captured):
    images = [] if jpeg is None else [Image.open(io.BytesIO(jpeg)).convert("RGB")]
    conversation = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [{"type": "text", "text": text}] + [{"type": "image"} for _ in images]}]
    rendered = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    encoded = processor(text=rendered, images=images or None, add_special_tokens=False, return_tensors="pt")
    mine = encoded["input_ids"][0].tolist(); server_ids = got["prompt"]
    first = next((k for k, (a, b) in enumerate(zip(mine, server_ids)) if a != b), None if len(mine) == len(server_ids) else min(len(mine), len(server_ids)))
    row = dict(images=len(images), server_len=len(server_ids), local_len=len(mine), server_image_tokens=server_ids.count(image_token),
               local_image_tokens=mine.count(image_token), ids_equal=mine == server_ids)
    if first is not None:
        row["first_difference"] = dict(at=first, server=processor.tokenizer.decode(server_ids[max(0, first - 6):first + 6]), local=processor.tokenizer.decode(mine[max(0, first - 6):first + 6]))
    print("PARITY_IDS", json.dumps(row), flush=True)
    local.append(encoded)

model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=getattr(torch, args.dtype), attn_implementation="sdpa").to(args.device).eval()
print("PARITY_MODEL_LOADED", flush=True)
everything, blank_all = [], []
for (text, jpeg, messages), got, encoded in zip(requests_, captured, local):
    prompt, completion = torch.tensor(got["prompt"]), torch.tensor(got["ids"])
    ids = torch.cat([prompt, completion])[None].to(args.device)
    if int((prompt == image_token).sum()) != int((encoded["input_ids"][0] == image_token).sum()):
        print("PARITY_FAILED image token counts differ; log-probs not comparable"); sys.exit(1)

    def score(pixels):
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=len(completion) + 1)
        if jpeg is not None:
            inputs.update(pixel_values=pixels.to(args.device), image_position_ids=encoded["image_position_ids"].to(args.device), mm_token_type_ids=(ids == image_token).long())
        with torch.no_grad():
            logits = model(**inputs).logits[0, -(len(completion) + 1):-1]
        return logits.float().log_softmax(-1).gather(1, completion[:, None].to(args.device)).squeeze(1).cpu()

    server_logps = torch.tensor(got["logps"])
    diff = (score(encoded.get("pixel_values")) - server_logps).abs()
    everything += diff.tolist()
    row = dict(images=int(jpeg is not None), tokens=len(completion), mean_abs=round(float(diff.mean()), 5), max_abs=round(float(diff.max()), 4))
    if jpeg is not None:
        blank = (score(torch.zeros_like(encoded["pixel_values"])) - server_logps).abs()
        blank_all += blank.tolist(); row["blank_pixels_mean_abs"] = round(float(blank.mean()), 5)
    print("PARITY_LOGPS", json.dumps(row), flush=True)
print("PARITY_SUMMARY", json.dumps(dict(tokens=len(everything), mean_abs=round(statistics.fmean(everything), 5), median_abs=round(statistics.median(everything), 5),
                                        max_abs=round(max(everything), 4), over_0_05=sum(d > 0.05 for d in everything), blank_pixels_mean_abs=round(statistics.fmean(blank_all), 5))))
print("SMOKE_DONE PARITY_DONE")
