"""Reach the 7 failed end pages (data/failed_ends.jsonl) the way the person did: for each recording ONE Firecrawl scrape
that starts at its FIRST recorded address (addrs[0][1], the person's own goto target) and replays the remaining steps
in order with Firecrawl actions, then takes a viewport screenshot to compare with the recording's final screenshot.
The step text/points/bboxes are not in failed_ends.jsonl; they are read from the full records in the local text shards
(window_fetch.scan_records, no network). Request shape = firecrawl_capture.fetch: fc.api('/v1/scrape',
formats=['markdown'], actions=[...]) with the returns under data.actions.javascriptReturns. Only wait and screenshot are
native Firecrawl actions here (both proven by fc.fetch); every find/click/type/press/scroll is one executeJavascript
whose JSON return says WHICH method found the element and whether anything was found:
  click          tiers in order: href (an a[href] whose address equals the recorded next address, then path-only),
                 text (recorded element text, if the shards carry it), point (the recorded point scaled from the
                 recorded screenshot's size to the live viewport; the scrolls are replayed first, so the viewport
                 position is roughly the person's)
  keyboard_type  the input at the recorded point, else the only visible text-like input on the page; the value is set
                 through the native setter and input/change are dispatched (React-safe)
  keyboard_press Enter (or the recorded key) dispatched on the field typed last, then form.requestSubmit()/submit()
  scroll         window.scrollBy(0, recorded delta_y)
Output under <trial>/replay/: img/<sid>.png (the replay screenshot), side/<sid>.jpg (recorded final screenshot left,
replay screenshot right, via whole_trial.side_by_side_img), steps.jsonl (per step: id, i, name, method, found, detail),
replay.jsonl (per recording: start, where the replay landed, recorded end, steps found/total, image) and ends.jsonl
(id, task, image) with the same fields as before. Resume-safe: a recording with raw/<sid>.json + img/<sid>.png is never
paid for again; --go reruns rebuild the rest from the cache. The Firecrawl key is read by fc.api only, never printed.
Not verified from here: that scrape actions continue across a navigation, that javascriptReturns keeps action order,
that the screenshot action accepts fullPage: False (fc only ever sent True), whether shards carry element text, and
traj_feasibility.norm's exact rule -- the JS address canon copies the shapes seen in picked.jsonl (host minus www.,
trailing slash dropped, always a '?' separator, no fragment). The recorded screenshot is assumed to be the viewport
the person saw, as window_fetch already treats it.
  python3 replay_end.py [--go] [--trial ~/Downloads/halo-data/whole_trial] [--max-credits 60]"""
import argparse, json, os, sys, urllib.request

from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.expanduser("~/Downloads/halo-work/halo-private"), os.path.join(_REPO, "gemini", "scratch"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import firecrawl_capture as fc
import window_fetch as wf
import whole_trial as wt
from traj_feasibility import norm as tnorm

FAILED = os.path.join(_REPO, "data", "failed_ends.jsonl")
WAIT_LOAD, WAIT_STEP = 1500, 1200

# ---- the one executeJavascript per step; no regex anywhere, so no escaping trouble
_JS_COMMON = ("const canon=u=>{try{const x=new URL(u,location.href);let h=x.host.toLowerCase();"
              "if(h.startsWith('www.'))h=h.slice(4);let p=x.pathname;while(p.length>1&&p.endsWith('/'))p=p.slice(0,-1);"
              "let s=x.search;if(s.startsWith('?'))s=s.slice(1);return h+p+'?'+s;}catch(e){return '';}};"
              "const vis=e=>{try{const r=e.getBoundingClientRect();const c=getComputedStyle(e);"
              "return r.width>=4&&r.height>=4&&c.visibility!=='hidden'&&c.display!=='none'&&+c.opacity!==0;}"
              "catch(x){return false;}};")
_JS_CLICK = ("let el=null,method='none';const clicky='a,button,input,select,textarea,[role=button],[onclick]';"
             "if(t.href_key){for(const a of document.querySelectorAll('a[href]')){if(canon(a.href)===t.href_key&&vis(a)){el=a;method='href';break;}}}"
             "if(!el&&t.href_key){const p=t.href_key.split('?')[0];"
             "for(const a of document.querySelectorAll('a[href]')){if(canon(a.href).split('?')[0]===p&&vis(a)){el=a;method='href-path';break;}}}"
             "if(!el&&t.text){const want=String(t.text).toLowerCase();const cs=[];"
             "for(const e of document.querySelectorAll(clicky)){const s=(e.innerText||e.value||e.getAttribute('aria-label')||'').trim();"
             "if(s&&s.toLowerCase().indexOf(want)>=0&&vis(e))cs.push([s.length,e]);}"
             "if(cs.length){cs.sort((x,y)=>x[0]-y[0]);el=cs[0][1];method='text';}}"
             "if(!el&&t.nx!=null&&t.ny!=null){let e=document.elementFromPoint(t.nx*innerWidth,t.ny*innerHeight);"
             "while(e&&!(e.matches&&e.matches(clicky)))e=e.parentElement;if(e&&vis(e)){el=e;method='point';}}"
             "if(!el)return JSON.stringify({found:false,method:method,detail:'no element matched'});"
             "el.click();return JSON.stringify({found:true,method:method,"
             "detail:(el.innerText||el.value||el.getAttribute('aria-label')||el.tagName||'').trim().slice(0,60)});")
_JS_TYPE = ("let el=null,method='none';"
            "if(t.nx!=null&&t.ny!=null){let e=document.elementFromPoint(t.nx*innerWidth,t.ny*innerHeight);"
            "while(e&&!(e.matches&&e.matches('input,textarea')))e=e.parentElement;if(e){el=e;method='point';}}"
            "if(!el){const ins=[];for(const e of document.querySelectorAll('input,textarea')){"
            "const ty=(e.type||'').toLowerCase();"
            "if(vis(e)&&!e.disabled&&!e.readOnly&&(ty==='text'||ty==='search'||ty===''||ty==='email'||e.tagName==='TEXTAREA'))ins.push(e);}"
            "if(ins.length===1){el=ins[0];method='only-input';}else if(ins.length>1){el=ins[0];method='first-input';}}"
            "if(!el)return JSON.stringify({found:false,method:method,detail:'no input field'});"
            "if(t.text==null)return JSON.stringify({found:false,method:method,detail:'no text to type'});"
            "el.focus();"
            "try{Object.getOwnPropertyDescriptor(el.constructor.prototype,'value').set.call(el,t.text);}catch(x){el.value=t.text;}"
            "el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}));"
            "window.__wtLast=el;"
            "return JSON.stringify({found:true,method:method,"
            "detail:String(el.name||el.id||el.placeholder||el.type||'input').slice(0,60)});")
_JS_PRESS = ("let el=(window.__wtLast&&window.__wtLast.isConnected)?window.__wtLast:null,method='last-typed';"
             "if(!el&&t.text!=null){for(const e of document.querySelectorAll('input,textarea')){"
             "if((e.value||'')===t.text){el=e;method='value';break;}}}"
             "if(!el){const a=document.activeElement;if(a&&a.matches&&a.matches('input,textarea')){el=a;method='active';}}"
             "if(!el)return JSON.stringify({found:false,method:method,detail:'no field to press in'});"
             "el.dispatchEvent(new KeyboardEvent('keydown',{key:t.key,code:t.key,keyCode:13,which:13,bubbles:true}));"
             "el.dispatchEvent(new KeyboardEvent('keyup',{key:t.key,code:t.key,keyCode:13,which:13,bubbles:true}));"
             "let did='key';"
             "if(String(t.key||'').toLowerCase()==='enter'&&el.form){"
             "try{el.form.requestSubmit();did='requestSubmit';}catch(x){el.form.submit();did='submit';}}"
             "return JSON.stringify({found:true,method:method,detail:did});")
_JS_SCROLL = ("window.scrollBy(0,t.dy);"
              "return JSON.stringify({found:true,method:'scroll',detail:String(t.dy)});")


def js(body, spec):
    return "(() => { const t=" + json.dumps(spec) + "; " + _JS_COMMON + " " + body + " })()"


# ---- recorded-step facts (the text shards carry params/bbox; failed_ends.jsonl does not)
def step_text(s):
    """Element text, IF the shards store one; probed, not verified."""
    for k in ("text", "element_text", "elementText", "label"):
        v = s.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def typed_text(s):
    p = s.get("params") or {}
    for k in ("text", "value"):  # molmo_capture's KEYS
        if isinstance(p.get(k), str) and p[k].strip():
            return p[k]
    return None


def dims_for(trial, sid, i):
    """The recorded screenshot's (w, h): the coordinate space of that step's recorded point/bbox."""
    for p in (wt.rec_shot(trial, sid, i), wt.local_shot(sid, i)):
        if os.path.exists(p):
            with Image.open(p) as im:
                return im.size
    return None


def build_plan(f, rec, trial):
    """The scrape's start url, its Firecrawl actions, and the per-step plan (in recorded order)."""
    steps = rec["steps"]
    start, n = f["addrs"][0][1], len(steps)
    acts, plan, last_typed = [{"type": "wait", "milliseconds": WAIT_LOAD}], [], None
    for k, s in enumerate(steps):
        name = s.get("name") or ""
        if name in ("goto", "browser_nav", "send_msg_to_user", "answer"):
            continue
        i = int(s.get("i", k + 1))
        p = s.get("params") or {}
        x, y, b = p.get("x"), p.get("y"), s.get("bbox")
        if (x is None or y is None) and isinstance(b, list) and len(b) == 4:
            x, y = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
        dims = dims_for(trial, f["sample_id"], i)
        nx = ny = None
        if x is not None and y is not None and dims:
            nx, ny = x / dims[0], y / dims[1]  # fractions of the recorded screen; the script scales to the viewport
        if name == "click":
            href_key = None
            if k + 1 < n:
                here, nxt = tnorm(s.get("url") or ""), tnorm(steps[k + 1].get("url") or "")
                if nxt and nxt != here:
                    href_key = nxt  # the address the person reached with this click
            text = step_text(s)
            tiers = [t for t, ok in (("href", href_key), ("text", text), ("point", nx is not None)) if ok]
            plan.append(dict(i=i, name=name, script=js(_JS_CLICK, dict(href_key=href_key, text=text, nx=nx, ny=ny)),
                             desc=f"click -> {href_key or 'same address'} [{'+'.join(tiers) or 'NO LOCATOR'}]"))
        elif name == "keyboard_type":
            text = typed_text(s)
            last_typed = text
            plan.append(dict(i=i, name=name, script=js(_JS_TYPE, dict(text=text, nx=nx, ny=ny)),
                             desc=f"type '{(text or '')[:40]}' [{nx is not None and 'point' or 'no point'}]"))
        elif name == "keyboard_press":
            key = str(p.get("key") or "Enter")
            plan.append(dict(i=i, name=name, script=js(_JS_PRESS, dict(key=key, text=last_typed)),
                             desc=f"press {key}"))
        elif name in ("scroll", "scroll_at"):
            dy = p.get("delta_y")
            dy = int(dy) if isinstance(dy, (int, float)) else 600
            plan.append(dict(i=i, name=name, script=js(_JS_SCROLL, dict(dy=dy)), desc=f"scroll {dy}"))
        else:
            plan.append(dict(i=i, name=name, script=None, desc=f"{name} (not replayable)", skipped=True))
            continue
        acts.append({"type": "executeJavascript", "script": plan[-1]["script"]})
        acts.append({"type": "wait", "milliseconds": WAIT_STEP})
    acts.append({"type": "wait", "milliseconds": WAIT_LOAD})
    acts.append({"type": "screenshot", "fullPage": False})  # the person's final view, not the whole page
    return start, acts, plan


def parse_returns(d):
    vals = []
    for v in (d.get("actions") or {}).get("javascriptReturns") or []:
        v = v.get("value") if isinstance(v, dict) and "value" in v else v
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError:
                v = dict(found=False, method="unparsed", detail=v[:60])
        vals.append(v if isinstance(v, dict) else dict(found=False, method=str(v)[:40], detail=""))
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="spend credits; without it nothing leaves the machine")
    ap.add_argument("--failed", default=FAILED)
    ap.add_argument("--trial", default=wt.OUT_DIR, help="the whole_trial dir (recorded screenshots live under rec/)")
    ap.add_argument("--out", default=None, help="default <trial>/replay")
    ap.add_argument("--max-credits", type=int, default=60)
    a = ap.parse_args()
    out = a.out or os.path.join(a.trial, "replay")
    for d in ("raw", "img", "side"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    failed = [json.loads(line) for line in open(a.failed) if line.strip()]
    recs = wf.scan_records(wf.MOLMO, {f["sample_id"] for f in failed})  # full records, local text shards only
    plans = []
    for f in failed:
        rec = recs.get(f["sample_id"])
        if rec is None:
            print(f"{f['sample_id'][:20]} {f['host']}: no record in the text shards, skipped", file=sys.stderr)
            continue
        start, acts, plan = build_plan(f, rec, a.trial)
        plans.append((f, start, acts, plan))
        print(f"{f['sample_id'][:20]} {f['host']}: start {start[:80]}")
        for st in plan:
            print(f"    {st['i']}. {st['desc']}")
        print(f"    end address {f['addrs'][-1][0][:70]}")
    if not a.go:
        print(f"dry run: {len(plans)} recordings, one scrape each (~{len(plans)} credits, cap {a.max_credits}); "
              "nothing sent without --go")
        return
    c0 = fc.credits()
    steps_rows, summ, ends = [], [], []
    for f, start, acts, plan in plans:
        sid = f["sample_id"]
        cache_p = os.path.join(out, "raw", f"{sid[:20]}.json")
        img_p = os.path.join(out, "img", f"{sid[:20]}.png")
        if os.path.exists(cache_p) and os.path.exists(img_p):
            cached = json.load(open(cache_p))
            vals, final_url = cached["returns"], cached["final_url"]
            print(f"{sid[:20]} {f['host']}: already scraped, using raw/ cache")
        else:
            if c0 - fc.credits() >= a.max_credits:
                print("credit cap reached; rerun with --go to resume from raw/")
                break
            try:
                d = fc.api("/v2/scrape", dict(url=start, maxAge=0, formats=["markdown"], actions=acts))["data"]
                png = urllib.request.urlopen(d["actions"]["screenshots"][0], timeout=120).read()
                open(img_p, "wb").write(png)
                vals, final_url = parse_returns(d), (d.get("metadata") or {}).get("url") or start
                json.dump(dict(sid=sid, start=start, final_url=final_url, returns=vals), open(cache_p, "w"))
            except Exception as e:
                print(f"{sid[:20]} {f['host']}: scrape failed {type(e).__name__} {str(e)[:120]}", flush=True)
                summ.append(dict(id=sid, host=f["host"], error=f"{type(e).__name__} {str(e)[:120]}"))
                continue
        n_exec = sum(not st.get("skipped") for st in plan)
        vals += [dict(found=False, method="missing", detail="no return")] * (n_exec - len(vals))
        found, vi = 0, 0  # vals align with the EXECUTED scripts, not with the plan's skipped entries
        for st in plan:
            if st.get("skipped"):
                steps_rows.append(dict(id=sid, i=st["i"], name=st["name"], method="skipped", found=None,
                                       detail=st["desc"]))
                print(f"    {st['i']}. {st['desc']}")
                continue
            v = vals[vi]
            vi += 1
            found += bool(v.get("found"))
            steps_rows.append(dict(id=sid, i=st["i"], name=st["name"], method=v.get("method"),
                                   found=v.get("found"), detail=str(v.get("detail"))[:80]))
            print(f"    {st['i']}. {st['name']} -> {v.get('method')} "
                  f"{'FOUND' if v.get('found') else 'NOT FOUND'}: {str(v.get('detail'))[:50]}")
        landed = tnorm(final_url) if final_url else None
        final = f["steps"][-1]["i"]
        left = next((p for p in (wt.rec_shot(a.trial, sid, final), wt.local_shot(sid, final)) if os.path.exists(p)), None)
        side_p = os.path.join(out, "side", f"{sid[:20]}.jpg")
        if left:
            wt.side_by_side_img(left, img_p, side_p)
            ends.append(dict(id=sid, task=f["instruction"], image=side_p))
            summ.append(dict(id=sid, host=f["host"], start=start, landed=landed, end=f["addrs"][-1][0],
                             on_end=landed == f["addrs"][-1][0], steps=len(plan), steps_found=found,
                             side_by_side=side_p))
            print(f"{sid[:20]} {f['host']}: landed {str(landed)[:60]} "
                  f"{'= recorded end' if landed == f['addrs'][-1][0] else '!= recorded end ' + f['addrs'][-1][0][:40]}; "
                  f"side-by-side {side_p}")
        else:
            summ.append(dict(id=sid, host=f["host"], start=start, landed=landed, end=f["addrs"][-1][0],
                             on_end=landed == f["addrs"][-1][0], steps=len(plan), steps_found=found,
                             side_by_side=None, error="recorded final screenshot missing"))
            print(f"{sid[:20]} {f['host']}: recorded final screenshot missing, no side-by-side")
    with open(os.path.join(out, "steps.jsonl"), "w") as fh:
        for row in steps_rows:
            fh.write(json.dumps(row) + "\n")
    with open(os.path.join(out, "replay.jsonl"), "w") as fh:
        for row in summ:
            fh.write(json.dumps(row) + "\n")
    with open(os.path.join(out, "ends.jsonl"), "w") as fh:
        for e in ends:
            fh.write(json.dumps(e) + "\n")
    print(f"replayed {len(summ)} of {len(plans)} recordings; steps found "
          f"{sum(r.get('steps_found', 0) for r in summ)}/{sum(r.get('steps', 0) for r in summ)}; "
          f"on the recorded end address {sum(r.get('on_end') for r in summ)}; "
          f"side-by-side JPGs {len(ends)} -> ends.jsonl; credits used {c0 - fc.credits()}")


if __name__ == "__main__":
    main()
