"""Export Claude Code session logs for the submission: copy, redact secrets, strip base64 blobs, redact the author's email, rescan with trufflehog (local, --no-verification), tar.gz.
Usage: python3 export_trajectories.py <claude-projects-dir> <work-dir> <email-to-redact> [<vibe-sessions-dir>] [<antigravity-cli-conversations-dir>]
Optional 4th argument: Mistral Vibe sessions (~/.vibe/logs/session/unified); only sessions whose origin directory is under halo-work or MARCH-Orz are copied (meta.json + journal/*.jsonl), into traj/vibe/.
Secrets redacted: every trufflehog hit's Raw string, plus every value of key files under ~/.config/*/*key* and *token* (values never printed)."""
import glob, json, os, re, subprocess, sys, shutil, tarfile
src, work, email = sys.argv[1:4]; vibe = sys.argv[4] if len(sys.argv) > 4 else None; agy = sys.argv[5] if len(sys.argv) > 5 else None
shutil.rmtree(work, ignore_errors=True); os.makedirs(f"{work}/traj")
for f in glob.glob(f"{src}/*.jsonl"): shutil.copy(f, f"{work}/traj/")
if vibe:
    for d in sorted(glob.glob(f"{vibe}/*/")):
        try: m = json.load(open(f"{d}meta.json"))
        except Exception: continue
        o = m.get("origin_directory", "")
        if not ("/Downloads/halo-work" in o or "/Downloads/MARCH-Orz" in o): continue     # skip unrelated projects
        dst = f"{work}/traj/vibe/{os.path.basename(d.rstrip('/'))}"; os.makedirs(f"{dst}/journal", exist_ok=True)
        shutil.copy(f"{d}meta.json", dst)
        for j in glob.glob(f"{d}journal/*.jsonl"): shutil.copy(j, f"{dst}/journal/")
if agy:                                              # Antigravity CLI keeps conversations as sqlite files with protobuf blobs: dump their readable strings per step (agy_dump.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import agy_dump
    os.makedirs(f"{work}/traj/agy", exist_ok=True); tmp = f"{work}/_agy_tmp"; os.makedirs(tmp, exist_ok=True)
    for db in sorted(glob.glob(f"{agy}/*.db")):
        shutil.copy(db, tmp); local = f"{tmp}/{os.path.basename(db)}"
        with open(f"{work}/traj/agy/{os.path.basename(db)[:-3]}.jsonl", "w") as o:
            for r in agy_dump.dump(local): o.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.rmtree(tmp)
def scan():
    out = subprocess.run(["trufflehog", "filesystem", f"{work}/traj", "--no-verification", "--json", "--no-update"], capture_output=True, text=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.startswith("{") and '"DetectorName"' in l]
secrets = {r["Raw"] for r in scan() if len(r.get("Raw", "")) >= 8}
for p in glob.glob(os.path.expanduser("~/.config/*/*key*")) + glob.glob(os.path.expanduser("~/.config/*/*token*")):
    try:
        v = open(p).read().strip()
        if len(v) >= 12 and "\n" not in v: secrets.add(v)
    except Exception: pass
RUN = re.compile(r"(?:\[REDACTED\]|[A-Za-z0-9+/=]){1500,}")
def walk(o):
    if isinstance(o, dict): return {k: walk(v) for k, v in o.items()}
    if isinstance(o, list): return [walk(v) for v in o]
    if isinstance(o, str):
        for s in secrets:
            if s in o: o = o.replace(s, "[REDACTED]")
        o = o.replace(email, "[EMAIL REDACTED]").replace(email.split("@")[0], "[ID REDACTED]")
        if len(o) > 1500: o = RUN.sub("[BASE64 DATA REMOVED]", o)
    return o
def redact_all():
    for f in glob.glob(f"{work}/traj/**/*.jsonl", recursive=True) + glob.glob(f"{work}/traj/**/meta.json", recursive=True):
        if f.endswith("meta.json"):
            data = json.dumps(walk(json.load(open(f, encoding="utf-8", errors="replace"))), ensure_ascii=False)   # read BEFORE opening for write (open "w" truncates)
            open(f, "w", encoding="utf-8").write(data); continue
        def one(l):
            try: return json.dumps(walk(json.loads(l)), ensure_ascii=False)
            except Exception: return json.dumps({"unparsed_line": walk(l.rstrip("\n"))}, ensure_ascii=False)   # keep the line, redacted, as a JSON string
        out = [one(l) for l in open(f, encoding="utf-8", errors="replace") if l.strip()]
        open(f, "w", encoding="utf-8").write("\n".join(out) + "\n")
redact_all()
left = scan()
for _ in range(4):                                   # hits that survive (e.g. strings inside large blobs) are redacted by their own Raw text, then rescanned
    print("trufflehog findings:", len(left))
    if not left: break
    secrets |= {r["Raw"] for r in left if len(r.get("Raw", "")) >= 8}; redact_all(); left = scan()
if left: sys.exit("still findings; do not upload")
open(f"{work}/traj/README.md", "w").write("""# Claude Code session logs for the WhiteCircle Halo competition, track ft-gemma
Raw .jsonl session logs of the Claude Code agent that built this submission (top level), and in agy/ the Antigravity (Gemini) sessions, text strings extracted from its protobuf store, and in vibe/ the Mistral Vibe sessions the author started to delegate work (the prompts given to those agents and their replies and tool calls; one folder per session, journal/*.jsonl). Before upload: trufflehog scan (local, no verification); every detected secret and every API key value from the author's key files replaced by [REDACTED]; embedded base64 blobs (screenshots) replaced by [BASE64 DATA REMOVED]; the author's email replaced by [EMAIL REDACTED]. A rescan reports 0 findings. Lines remain valid JSON.
""")
with tarfile.open(f"{work}/trajectories.tar.gz", "w:gz") as t: t.add(f"{work}/traj", arcname="traj")
print("archive MB", round(os.path.getsize(f"{work}/trajectories.tar.gz") / 1e6, 1))
