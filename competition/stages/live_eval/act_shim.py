"""act_shim: serves live_agent.py's /act and /health on 127.0.0.1 and forwards each turn to an OpenAI-compatible
chat endpoint (vLLM with LoRA adapters), so the GPU run uses the same live_agent.py, prompts, judge and summary as the
Mac run. Standard library only (merge_image is imported from model_server.py, which loads no MLX at import).

One shim per arm: --model is the name vLLM exposes (the base model name, or a LoRA module name such as x125).
Per turn it does what local_eval/score_endpoint.py does: temperature 0, max_tokens 400, thinking off
(chat_template_kwargs enable_thinking false), system text flattened, exactly one image. gain is checked, not used:
the base arm must send 0.0 and an adapter arm 1.0, so a mixed-up launch fails loudly.
/health reports the run identity live_agent copies into every record: for an adapter arm the adapter dir and the sha256
of its adapter_model.safetensors; for the base arm adapter "none (base model)".

  python act_shim.py --port 8331 --url http://localhost:8000/v1 --model x125 --adapter-dir /work/adapters/x125
  python act_shim.py --port 8330 --url http://localhost:8000/v1 --model google/gemma-4-26B-A4B-it --base
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
from model_server import merge_image  # noqa: E402  (pure function; MLX is imported only inside load_all)

MAX_TOKENS = 400
SOFT_TOKENS = 1120
STATE = {}


def identity(args):
    if args.base:
        return {"adapter": "none (base model)", "adapter_sha256": "base", "adapter_size": 0, "adapter_mtime": 0,
                "model": args.model, "soft_tokens": SOFT_TOKENS, "max_tokens": MAX_TOKENS}
    f = os.path.join(args.adapter_dir, "adapter_model.safetensors")
    sha = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
    st = os.stat(f)
    return {"adapter": os.path.abspath(args.adapter_dir), "adapter_sha256": sha.hexdigest(), "adapter_size": st.st_size,
            "adapter_mtime": int(st.st_mtime), "model": args.model, "soft_tokens": SOFT_TOKENS, "max_tokens": MAX_TOKENS}


def turn(messages, args):
    chat = []
    for m in messages:
        c = m["content"]
        if m["role"] == "system" and isinstance(c, list):
            c = "".join(p.get("text", "") for p in c)
        chat.append({"role": m["role"], "content": c})
    n_img = sum(1 for m in chat if isinstance(m["content"], list) for p in m["content"] if p.get("type") == "image_url")
    if n_img != 1:
        raise ValueError(f"expected exactly 1 image in the view, got {n_img}")
    body = json.dumps(dict(model=args.model, messages=chat, temperature=0.0, max_tokens=MAX_TOKENS,
                           chat_template_kwargs={"enable_thinking": False})).encode()
    t = time.time()
    req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        out = json.load(r)
    ch = out["choices"][0]
    raw = ch["message"].get("content") or ""
    answer = re.sub(r"<turn\|>|<eos>|<\|channel>|<channel\|>", "", raw).strip()
    toks = int(out.get("usage", {}).get("completion_tokens", len(raw.split())))
    return dict(raw=raw, answer=answer, finish_reason="length" if ch.get("finish_reason") == "length" else "stop",
                tokens=toks, seconds=round(time.time() - t, 2), peak_gb=0)


class Handler(BaseHTTPRequestHandler):
    timeout = 960

    def _reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # keep the log to our own lines
        pass

    def do_GET(self):
        if self.path != "/health":
            return self._reply(404, {"error": "not found"})
        self._reply(200, {"ok": True, "free_gb": 999.0, "generations": STATE["n"], **STATE["identity"]})

    def do_POST(self):
        if self.path != "/act":
            return self._reply(404, {"error": "not found"})
        args = STATE["args"]
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            gain = float(body["gain"])
            want = 0.0 if args.base else 1.0
            if gain != want:
                raise ValueError(f"this shim serves {'the base model' if args.base else 'an adapter'} (gain {want}); got gain {gain}")
            messages = merge_image(body["messages"], body["image_b64"])
        except Exception as e:
            return self._reply(400, {"error": f"bad request: {e}"})
        try:
            res = turn(messages, args)
            STATE["n"] += 1
            print(f"[act] {args.model} tokens {res['tokens']} finish {res['finish_reason']} {res['seconds']}s", flush=True)
            self._reply(200, res)
        except urllib.error.HTTPError as e:
            self._reply(502 if e.code >= 500 else 400, {"error": f"upstream HTTP {e.code}: {e.read().decode()[:300]}"})
        except Exception as e:
            self._reply(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--url", required=True, help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
    p.add_argument("--model", required=True, help="model or LoRA module name the endpoint exposes")
    p.add_argument("--adapter-dir", default="", help="adapter dir (for the identity); required unless --base")
    p.add_argument("--base", action="store_true", help="this arm is the base model (gain 0.0)")
    p.add_argument("--timeout", type=int, default=300)
    args = p.parse_args()
    if not args.base and not args.adapter_dir:
        sys.exit("pass --adapter-dir for an adapter arm, or --base")
    STATE.update(args=args, identity=identity(args), n=0)
    print(f"ACT_SHIM on 127.0.0.1:{args.port} -> {args.url} model {args.model} identity {STATE['identity']['adapter']} "
          f"sha {STATE['identity']['adapter_sha256'][:16]}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
