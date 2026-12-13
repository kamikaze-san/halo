"""CPU probe (cents): pip freeze of Halo's trainer image for the packages the eval client imports, so the eval venv can use the same pins."""
import subprocess, modal
IMG = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
app = modal.App("halo-freeze-probe")

@app.function(image=IMG, cpu=2, memory=4096, timeout=600)
def freeze():
    out = subprocess.run("python3 -m pip freeze 2>/dev/null | grep -i -E '^(flash.linear|fla|liger|transformers|tokenizers|trl|peft|accelerate|datasets|ray|bitsandbytes|sentence|torch|triton|openai|pydantic|pandas|pyarrow|wandb|clearml|boto|s3fs|mcp|ddgs|faiss|ruamel|typer|click|tabulate|backoff|multiprocess|huggingface|gram|causal)'", shell=True, capture_output=True, text=True).stdout
    print(out); return out

@app.local_entrypoint()
def main():
    freeze.remote()
