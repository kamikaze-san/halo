"""Local CPU weight-push catcher server and minimal transport bridge for rehearsing Halo weight sync on Mac.

Unlike screen_env/cpu_e2e/harness.py (which stubs _form_weight_sync_group and _sync_weights_to_engine),
this lets the real weight-sync pipeline run end-to-end:
  sync_trainer_weights -> gather_and_send_weights -> lora_folded_data (dither) -> push_changed_only filter
  -> WeightSyncPool -> VLLMWeightSyncClient (/pause, /start_weight_update, /update_weights, pack_tensors,
     /finish_weight_update, /resume) -> verify_first_push_parity (/v1/completions prompt_logprobs).

Only NCCL/CUDA transport (PyNcclCommunicator / libnccl.so.2 / CUDA streams) and slow preflight probes are replaced.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import runpy
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

REPLIES = [
    '{"action":{"name":"scroll","direction":"down"}}',
    '{"action":{"name":"scroll","direction":"up"}}',
    "no idea",
]

_DTYPE_MAP = {
    "float32": torch.float32,
    "float": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "half": torch.float16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


def _serve_catcher(model_dir: str, host: str, port: int, catch_log: str | None) -> None:
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir)
    if os.environ.get("FAKE_SOFT_TOKENS"):
        processor.image_processor.max_soft_tokens = int(os.environ["FAKE_SOFT_TOKENS"])
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa").eval()
    lock = threading.Lock()
    decl_cond = threading.Condition(lock)
    rng = random.Random(0)
    state = {
        "req_count": 0,
        "paused": False,
        "session_open": False,
        "push_index": 0,
        "pending_declared": [],
        "current_push": None,
    }

    def _resolve_sd_key(sd: dict[str, torch.Tensor], name: str) -> str | None:
        if name in sd:
            return name
        if name.startswith("model.") and name[6:] in sd:
            return name[6:]
        if ("model." + name) in sd:
            return "model." + name
        return None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, code=200):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n > 0 else b""

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                return self._send({})
            if path == "/v1/models":
                return self._send({"object": "list", "data": [{"id": model_dir, "max_model_len": 8192}]})
            if path == "/version":
                return self._send({"version": "0.32.0"})
            if path == "/get_world_size":
                return self._send({"world_size": 1})
            if path == "/is_paused":
                return self._send({"is_paused": state["paused"]})
            if path == "/server_info":
                return self._send({
                    "vllm_env": {"VLLM_HALO_PATCHES": "0.32.0|halo"},
                    "vllm_config": {
                        "instance_id": "catcher-1",
                        "model_config": {"model": model_dir, "dtype": "bfloat16", "quantization": None},
                        "parallel_config": {
                            "tensor_parallel_size": 1,
                            "data_parallel_size": 1,
                            "pipeline_parallel_size": 1,
                            "enable_expert_parallel": False,
                        },
                        "kernel_config": {"moe_backend": "triton"},
                        "structured_outputs_config": {},
                        "aux_output_config": {},
                        "scheduler_config": {},
                        "compilation_config": {},
                    },
                })
            return self._send({})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            raw = self._read_body()
            if path == "/__catch_packed":
                with decl_cond:
                    if not decl_cond.wait_for(lambda: bool(state["pending_declared"]), timeout=10.0):
                        return self._send({"error": "no declared chunk"}, code=400)
                    decl = state["pending_declared"].pop(0)
                    names = decl["names"]
                    dtypes = decl["dtype_names"]
                    shapes = decl["shapes"]
                    sd = model.state_dict()
                    offset = 0
                    matched = 0
                    for name, dt_name, shape in zip(names, dtypes, shapes, strict=True):
                        dt = _DTYPE_MAP[dt_name]
                        numel = math.prod(shape)
                        nbytes = numel * dt.itemsize
                        slice_bytes = raw[offset : offset + nbytes]
                        if len(slice_bytes) != nbytes:
                            return self._send(
                                {"error": f"truncated tensor {name}: got {len(slice_bytes)} != {nbytes}"}, code=400
                            )
                        offset += nbytes
                        tensor = torch.frombuffer(bytearray(slice_bytes), dtype=dt).reshape(shape).clone()
                        key = _resolve_sd_key(sd, name)
                        if key is not None:
                            sd[key].copy_(tensor.to(dtype=sd[key].dtype, device=sd[key].device))
                            matched += 1
                        cur = state["current_push"]
                        if cur is not None:
                            cur["tensor_names"].append(name)
                            cur["dtypes"].add(dt_name)
                            cur["total_bytes"] += nbytes
                    if offset != len(raw):
                        return self._send({"error": f"trailing packed bytes: {len(raw) - offset}"}, code=400)
                    if state["current_push"] is not None:
                        state["current_push"]["chunks"] += 1
                        state["current_push"]["matched_keys"] += matched
                return self._send({"unpacked": len(names), "matched": matched})

            request = json.loads(raw) if raw else {}
            if path == "/pause":
                with lock:
                    state["paused"] = True
                return self._send({})
            if path == "/resume":
                with lock:
                    state["paused"] = False
                return self._send({})
            if path == "/init_weight_transfer_engine":
                return self._send({})
            if path == "/shutdown_weight_transfer_engine":
                return self._send({})
            if path == "/start_weight_update":
                with lock:
                    state["session_open"] = True
                    state["pending_declared"] = []
                    state["current_push"] = {
                        "push_index": state["push_index"] + 1,
                        "chunks": 0,
                        "tensor_names": [],
                        "dtypes": set(),
                        "total_bytes": 0,
                        "matched_keys": 0,
                    }
                return self._send({})
            if path == "/update_weights":
                info = request.get("update_info") or {}
                with decl_cond:
                    state["pending_declared"].append(info)
                    decl_cond.notify_all()
                return self._send({})
            if path == "/finish_weight_update":
                with lock:
                    state["session_open"] = False
                    cur = state["current_push"]
                    state["current_push"] = None
                    if cur is not None:
                        state["push_index"] = cur["push_index"]
                        summary = {
                            "push_index": cur["push_index"],
                            "chunks": cur["chunks"],
                            "tensor_count": len(cur["tensor_names"]),
                            "matched_keys": cur["matched_keys"],
                            "total_bytes": cur["total_bytes"],
                            "dtypes": sorted(cur["dtypes"]),
                            "tensor_names": cur["tensor_names"],
                        }
                        print(
                            f"CATCHER_PUSH #{summary['push_index']} tensors={summary['tensor_count']} "
                            f"matched={summary['matched_keys']} bytes={summary['total_bytes']} dtypes={summary['dtypes']}",
                            flush=True,
                        )
                        if catch_log:
                            with open(catch_log, "a", encoding="utf-8") as cf:
                                cf.write(json.dumps(summary) + "\n")
                return self._send({})

            if path.endswith("/v1/completions"):
                prompt = request.get("prompt")
                if isinstance(prompt, str):
                    return self._send({
                        "id": "x",
                        "object": "text_completion",
                        "choices": [{"text": "ok", "index": 0, "finish_reason": "stop", "prompt_logprobs": None}],
                    })
                ids = torch.tensor([prompt], dtype=torch.long)
                with lock, torch.no_grad():
                    logps = model(input_ids=ids, use_cache=False).logits[0, :-1].float().log_softmax(-1)
                entries = [None]
                for i, tok in enumerate(prompt[1:]):
                    entries.append({str(tok): {"logprob": float(logps[i, tok])}})
                return self._send({
                    "id": "x",
                    "object": "text_completion",
                    "choices": [{"text": "", "index": 0, "finish_reason": "stop", "prompt_logprobs": entries}],
                })

            if not path.endswith("/v1/chat/completions"):
                return self._send({})

            conversation, images = [], []
            for message in request["messages"]:
                content = message["content"]
                parts = [{"type": "text", "text": content}] if isinstance(content, str) else []
                for part in content if isinstance(content, list) else []:
                    if part["type"] == "text":
                        parts.append(part)
                    else:
                        data = part["image_url"]["url"].split(",", 1)[1]
                        images.append(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))
                        parts.append({"type": "image"})
                conversation.append({"role": message["role"], "content": parts})
            with lock, torch.no_grad():
                text = processor.apply_chat_template(
                    conversation, tokenize=False, add_generation_prompt=True, **(request.get("chat_template_kwargs") or {})
                )
                encoded = processor(text=text, images=images or None, add_special_tokens=False, return_tensors="pt")
                prompt_ids = encoded["input_ids"][0]
                reply = rng.choice(REPLIES)
                completion = torch.tensor(processor.tokenizer(reply, add_special_tokens=False)["input_ids"])
                ids = torch.cat([prompt_ids, completion])[None]
                inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
                if images:
                    inputs |= {"pixel_values": encoded["pixel_values"], "image_position_ids": encoded["image_position_ids"]}
                    inputs["mm_token_type_ids"] = (ids == processor.image_token_id).long()
                logps = model(**inputs).logits[0, len(prompt_ids) - 1 : -1].float().log_softmax(-1)
                chosen = logps.gather(1, completion[:, None]).squeeze(1).tolist()
                state["req_count"] += 1
                if state["req_count"] <= 2 or state["req_count"] % 16 == 0:
                    print(
                        f"request {state['req_count']}: prompt {len(prompt_ids)} ids, {len(images)} image(s), reply {reply[:30]!r}",
                        flush=True,
                    )
            entries = [
                {"token": f"token_id:{t}", "logprob": lp, "bytes": [], "top_logprobs": []}
                for t, lp in zip(completion.tolist(), chosen)
            ]
            return self._send({
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": request.get("model"),
                "prompt_token_ids": prompt_ids.tolist(),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": reply},
                        "logprobs": {"content": entries},
                        "token_ids": completion.tolist(),
                    }
                ],
                "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(completion), "total_tokens": len(ids[0])},
            })

    ThreadingHTTPServer((host, port), Handler).serve_forever()


class _CatcherTransport:
    def __init__(self) -> None:
        self.aborted = False

    def abort(self) -> None:
        self.aborted = True


def _run_harness(script_and_args: list[str]) -> None:
    import halo.trainers.grpo.rollout.engine_preflight as preflight
    from halo.weight_sync.clients.vllm import VLLMWeightSyncClient

    for name in dir(preflight):
        if name.startswith("verify_") and name != "verify_server_chat_template":
            setattr(preflight, name, lambda *a, **k: None)

    VLLMWeightSyncClient.prepare_local_formation = (
        lambda self, master_address, listener, world_size: lambda: _CatcherTransport()
    )
    VLLMWeightSyncClient.verify_transport = lambda self: (
        None if (self._transport is not None and not self._transport.aborted) else (_ for _ in ()).throw(RuntimeError("no catcher transport"))
    )
    VLLMWeightSyncClient._release_transport = lambda self, *, at_exit=False, peer_gone=False: (
        self._transport.abort() if self._transport is not None else None
    )
    VLLMWeightSyncClient.abort_transport = lambda self: (
        self._transport.abort() if self._transport is not None else None
    )
    VLLMWeightSyncClient.prepare_chunk_send = lambda self, chunk: None

    def _send_staged_to_catcher(self, staged):
        parts = []
        for buf in staged.wire:
            c = buf.detach().cpu().contiguous()
            try:
                parts.append(c.numpy().tobytes())
            except Exception:
                parts.append(bytes(c.tolist()))
        self.request("POST", "/__catch_packed", retry=False, timeout=60.0, data=b"".join(parts))

    VLLMWeightSyncClient.send_staged = _send_staged_to_catcher

    sys.argv = script_and_args
    runpy.run_path(sys.argv[0], run_name="__main__")


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--harness":
        _run_harness(sys.argv[2:])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True, help="path to tiny Gemma 4 model directory")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--catch-log", default=None, help="JSONL path to record every caught weight push")
    args = ap.parse_args()
    _serve_catcher(args.serve, args.host, args.port, args.catch_log)


if __name__ == "__main__":
    main()
