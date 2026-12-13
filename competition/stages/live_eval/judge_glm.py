"""judge.py unchanged (same prompts, shared key points, 3 votes), but the model behind it is GLM 5.3 Flash on OpenRouter instead of Muse Ember.
Only the model call is swapped (judge.load_muse is replaced by a shim). The key (~/.config/openrouter/key) is read in this process only, sent as a Bearer
header, never printed; errors have it redacted. Usage: python judge_glm.py --runs ... --out runs/gpu_w7/judged_glm.jsonl --shots-root runs/gpu_w7/shots"""
import json, os, sys, time, types, urllib.error, urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import judge  # noqa: E402

MODEL = "z-ai/glm-5.3-flash"
URL = "https://openrouter.ai/api/v1/chat/completions"


class MuseApiError(Exception):
    pass


def load_key():
    return open(os.path.expanduser("~/.config/openrouter/key")).read().strip()


def muse_call(key, messages, timeout=240):
    body = json.dumps(dict(model=MODEL, messages=messages, max_tokens=2000, temperature=0)).encode()
    req = urllib.request.Request(URL, data=body, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    err = ""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read().decode()[:200]}".replace(key, "***")
            if e.code not in (429, 500, 502, 503, 529):
                raise MuseApiError(err)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err = type(e).__name__
        if attempt < 4:
            time.sleep(5 * (attempt + 1))
    raise MuseApiError(err or "no response")


judge.load_muse = lambda: types.SimpleNamespace(load_key=load_key, muse_call=muse_call, MuseApiError=MuseApiError, MODEL=MODEL)
judge.main()
