"""Best-effort protobuf string extractor for Antigravity CLI conversation DBs (no schema): walks length-delimited fields recursively and keeps valid UTF-8 strings."""
import sqlite3, sys, json, glob, os, re
def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7f) << s; s += 7
        if not c & 0x80: return r, i
def walk(b, depth=0, out=None, path=""):
    out = [] if out is None else out; i = 0; n = len(b)
    while i < n:
        try:
            tag, i = varint(b, i); wt = tag & 7; fn = tag >> 3
            if wt == 0: _, i = varint(b, i)
            elif wt == 1: i += 8
            elif wt == 5: i += 4
            elif wt == 2:
                ln, i = varint(b, i)
                if ln < 0 or i + ln > n: return out
                seg = b[i:i + ln]; i += ln
                sub = None
                if depth < 8 and ln > 1:
                    t = []; 
                    try: walk(seg, depth + 1, t, f"{path}/{fn}")
                    except Exception: t = []
                    if t: sub = t
                if sub: out.extend(sub)
                else:
                    try:
                        s = seg.decode("utf-8")
                        if len(s) >= 4 and sum(ch.isprintable() or ch in "\n\t" for ch in s) / len(s) > 0.97: out.append((f"{path}/{fn}", s))
                    except UnicodeDecodeError: pass
            else: return out
        except IndexError: return out
    return out
def dump(db):
    c = sqlite3.connect(db); rows = []
    for idx, st, pay, meta in c.execute("select idx, step_type, step_payload, metadata from steps order by idx"):
        texts = [s for _, s in walk(pay or b"")]
        if texts: rows.append({"idx": idx, "step_type": st, "strings": texts})
    return rows
if __name__ == "__main__":
    for db in sys.argv[1:]:
        r = dump(db); print(os.path.basename(db), len(r), sum(len(x["strings"]) for x in r))
