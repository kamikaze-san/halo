"""Tiny stdlib HTTP server around the local MLX 4-bit Gemma, for whole_run.py and whole_task.py
sample_clicks. Runs in the mlx_vlm venv (~/Downloads/MARCH-Orz/.venv-mlxvlm082). Loads and prompts
exactly as live_env/adapter_check.py and echo_env/run.py do: mlx_vlm load, processor.image_processor
.max_soft_tokens = 1120, render(prompt, system, thinking off), one image per call, the .text reply.

  python model_server.py --model <4-bit model dir> [--port 8123] [--max-tokens 600]
  POST /generate {"system": "...", "prompt": "...", "images": ["/abs/path.jpg", ...], "n": 1,
                  "temperature": 0.0, "max_tokens": 600}
              -> {"replies": ["...", ...]}
n = 1 with temperature 0 is the greedy decode of the saved baselines; n > 1 draws n samples at the given
temperature (sample_clicks asks for 8). Errors answer {"error": "..."} with a 5xx code. The default
--model comes from run_arms.MODEL (live_env) when it is importable; pass --model explicitly otherwise.
"""
import argparse, json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", "pruning"), os.path.join(_HERE, "..", "live_env"), _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

ARGS = None
IMG = GENERATE = RENDER = MODEL = PROC = None


def load_all():
    global IMG, GENERATE, RENDER, MODEL, PROC
    import mlx.core as mx
    from PIL import Image
    from mlx_vlm import generate, load
    from screen_render import render
    mx.set_cache_limit(2 * 1024 ** 3)
    MODEL, PROC = load(ARGS.model)
    PROC.image_processor.max_soft_tokens = 1120
    IMG, GENERATE, RENDER = Image, generate, render
    one = chat("S", [dict(role="user", text="T", image=True)])
    print("TEMPLATE", repr(one), "MATCHES_RENDER" if one == render("T", "S", True) else "DIFFERS_FROM_RENDER " + repr(render("T", "S", True)), flush=True)
    two = chat("S", [dict(role="user", text="T1"), dict(role="assistant", text="A1"), dict(role="user", text="T2", image=True)])
    print("TEMPLATE2", repr(two), flush=True)
    print(f"MODEL_SERVER_READY port={ARGS.port} model={ARGS.model}", flush=True)


def chat(system, messages):
    """Gemma 4's turn format over the env's turns, thinking off: the same tokens screen_render.render gives for one
    turn. Written out because the processor's template turns a system string into a printed list."""
    out = "<bos>" + (f"<|turn>system\n{system}<turn|>\n" if system else "")
    for m in messages:
        role = "model" if m["role"] == "assistant" else "user"
        out += f"<|turn>{role}\n{m['text']}{'<|image|>' if m.get('image') else ''}<turn|>\n"
    return out + "<|turn>model\n<|channel>thought\n<channel|>"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            prompt, system = str(body.get("prompt") or ""), str(body.get("system") or "")
            n = max(1, int(body.get("n") or 1))
            temperature = float(body.get("temperature") or 0.0)
            max_tokens = int(body.get("max_tokens") or ARGS.max_tokens)
            # one or more screenshots, oldest first (whole_run sends the last two, as the env shows)
            paths = body.get("images") or ([body["image"]] if body.get("image") else [])
            image = [IMG.open(p).convert("RGB") for p in paths] or None
            if body.get("messages"):
                rendered = chat(system, body["messages"])  # multi-turn, as training sends it
            else:
                rendered = RENDER(prompt, system, True)  # thinking off, as adapter_check / echo_env run
            replies = []
            for _ in range(n):
                replies.append(GENERATE(MODEL, PROC, rendered, image=image, max_tokens=max_tokens,
                                        temperature=temperature, verbose=False).text)
            self._send(200, {"replies": replies})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass  # one line per request would drown the useful output


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--max-tokens", type=int, default=600)
    ARGS = ap.parse_args()
    if ARGS.model is None:
        try:
            import run_arms
            ARGS.model = run_arms.MODEL
        except Exception:
            sys.exit("pass --model (the 4-bit model dir the echo/live runs use, run_arms.MODEL)")
    load_all()
    HTTPServer(("127.0.0.1", ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
