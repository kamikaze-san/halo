#!/bin/bash
# CPU smoke job on the Halo vLLM image: can Playwright 1.60.0 + Chromium be installed and load a real page? No GPU, no secrets.
set -u -o pipefail
W=/work; mkdir -p $W && export HOME=$W PYTHONUNBUFFERED=1
say() { echo "[$(date -u +%T)] $*"; }
die() { say "INSTALL_FAILED $*"; exit 1; }
say "INSTALL_START $(python3 --version 2>&1) user=$(id -un) apt=$(command -v apt-get)"
python3 -m pip install -q playwright==1.60.0 pillow > $W/pip.log 2>&1 || { tail -5 $W/pip.log; die "pip install playwright"; }
say "pip ok"
python3 -m playwright install chromium > $W/pw.log 2>&1 || { tail -8 $W/pw.log; die "playwright install chromium"; }
say "chromium downloaded"
cat > $W/t.py <<'P'
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    b = pw.chromium.launch(headless=True, args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1280, "height": 720})
    pg.goto("https://example.com", timeout=30000)
    s = pg.screenshot(type="jpeg", quality=80)
    print("SCREENSHOT_BYTES", len(s), "TITLE", pg.title())
    b.close()
P
python3 $W/t.py > $W/t.log 2>&1 && { say "$(grep SCREENSHOT $W/t.log)"; say "INSTALL_OK"; } || { tail -15 $W/t.log; say "launch failed; trying playwright install-deps"; python3 -m playwright install-deps chromium > $W/deps.log 2>&1; tail -3 $W/deps.log; python3 $W/t.py > $W/t2.log 2>&1 && { say "$(grep SCREENSHOT $W/t2.log)"; say "INSTALL_OK_AFTER_DEPS"; } || { tail -15 $W/t2.log; die "chromium cannot launch even after install-deps"; }; }
