#!/usr/bin/env python3
"""Build wh_train.parquet: one row per WebHarbor train task on the seven sites we run.

Row fields: id ("site|TaskId"), prompt, answer (JSON string {site, task_number, task_text, start_url}),
kind ("webharbor"), host (site). The prompt looks like the replay rows' initial prompts
(ref/screen_replay.py format_initial_prompt): a plain task string
"Task: <instruction>\\nSteps so far:\\nnone\\nNext step JSON:".

The instruction text follows ref/task_example/amtrak0/instruction.md; the sentence naming the mirror
address (a fixed localhost port that live episodes do not have) is replaced by the site's name. The
per-task instruction.md is looked up under $WH_BASE (registry-style task folders); when it is not
found the text is rebuilt from the task's own question (run/<site>/tasks.jsonl) with the same layout.

Usage: python3 build_wh_rows.py [--base $WH_BASE] [--ids tasks_meta/train_ids.json]
                                [--out wh_train.parquet] [--sites "amtrak bestbuy ..."]
"""

import argparse
import json
import os
import re
import sys

SEVEN_SITES = "amtrak bestbuy ryanair cookpad adopt_a_pet google_shopping fedex".split()

# the instruction's mirror-address sentence, with the address replaced by the site's name
MIRROR_SENTENCE = "The local mirror of {site} is already running. Use only this local site; do not navigate to any other website."
CLOSING = ("When the task is complete, state the complete final answer with every "
           "requested fact. Do not invent values that the site did not show you.")
MIRROR_RE = re.compile(r"The local mirror of .*?navigate to any other website\.", re.S)

SKIP_DIRS = {".git", "run", "slots", "instance", "instance_seed", "node_modules", "__pycache__", "assets"}
_INSTRUCTION_INDEX = None


def instruction_index(base):
    """folder name (lowercase, e.g. "amtrak0" or "amtrak--0") -> instruction.md path; one walk of $WH_BASE."""
    global _INSTRUCTION_INDEX
    if _INSTRUCTION_INDEX is not None:
        return _INSTRUCTION_INDEX
    index = {}
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith("instance")]
        if "instruction.md" in files:
            index[os.path.basename(root).lower()] = os.path.join(root, "instruction.md")
    _INSTRUCTION_INDEX = index
    return index


def instruction_path(base, site, task_id, number):
    """The task's instruction.md under base, or None: the known layouts first, then the one-walk index."""
    name = str(task_id).lower()  # "Amtrak--0" -> "amtrak--0" (registry.json "name")
    for candidate in (
        f"{base}/repo/harbor/tasks/{name}/instruction.md",
        f"{base}/tasks/{name}/instruction.md",
        f"{base}/tasks/{site}{number}/instruction.md",  # the example folder's style (amtrak0)
    ):
        if os.path.isfile(candidate):
            return candidate
    return instruction_index(base).get(name) or instruction_index(base).get(f"{site}{number}".lower())


def instruction_text(base, site, task_id, number, ques):
    """The task text: instruction.md with the mirror sentence replaced, or the rebuilt layout."""
    path = instruction_path(base, site, task_id, number)
    if path:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        if MIRROR_RE.search(text):
            return MIRROR_RE.sub(MIRROR_SENTENCE.format(site=site), text).strip(), True
    return f"{ques}\n\n{MIRROR_SENTENCE.format(site=site)}\n\n{CLOSING}", False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=os.environ.get("WH_BASE"), help="site code root ($WH_BASE)")
    parser.add_argument("--ids", default=None, help="train ids json (default <base>/tasks_meta/train_ids.json)")
    parser.add_argument("--out", default="wh_train.parquet")
    parser.add_argument("--sites", default=" ".join(SEVEN_SITES), help="space-separated site list")
    args = parser.parse_args()

    base = args.base
    if not base:
        sys.exit("no --base and no WH_BASE in the environment; one of them is required")
    base = os.path.abspath(base)
    ids_path = args.ids or f"{base}/tasks_meta/train_ids.json"
    sites = args.sites.split()

    with open(ids_path) as f:
        train = set(json.load(f)["train"])

    rows, missing_verifier, from_file, from_template = [], 0, 0, 0
    for site in sites:
        meta_path = f"{base}/repo/harbor/sites-metadata.json"
        with open(meta_path) as f:
            port = json.load(f)[site]["port"]
        with open(f"{base}/run/{site}/tasks.jsonl") as f:
            site_tasks = [json.loads(x) for x in f if x.strip()]
        count = 0
        for number, task in enumerate(site_tasks):
            full_id = f"{site}|{task['id']}"
            if full_id not in train:
                continue
            if not os.path.exists(f"{base}/run/{site}/verify/verify_{number}.py"):
                missing_verifier += 1  # ref/webharbor.py chosen() runs only tasks with a verifier
                continue
            text, found = instruction_text(base, site, task["id"], number, task["ques"])
            from_file, from_template = (from_file + 1, from_template) if found else (from_file, from_template + 1)
            rows.append(dict(
                id=full_id,
                prompt=f"Task: {text}\nSteps so far:\nnone\nNext step JSON:",
                answer=json.dumps(dict(site=site, task_number=number, task_text=text,
                                       start_url=f"http://localhost:{port}/")),
                kind="webharbor",
                host=site,
            ))
            count += 1
        print(f"{site}: {count} rows (port {port})", flush=True)
    if not rows:
        sys.exit(f"no rows: nothing matched the train ids at {ids_path} for {sites}")

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("pyarrow is required: pip install pyarrow (run this on the training machine)")

    columns = ("id", "prompt", "answer", "kind", "host")
    table = pa.table({k: [r[k] for r in rows] for k in columns})
    pq.write_table(table, args.out)
    print(f"wrote {args.out}: {len(rows)} rows | instructions from files {from_file}, rebuilt {from_template} "
          f"| tasks skipped (no verifier) {missing_verifier}", flush=True)


if __name__ == "__main__":
    main()
