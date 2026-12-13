"""Assemble stage-3 training data (screen_steps_v9) with the same parquet schema as screen_steps_v8.

Inputs under --halo-dir (default ~/Downloads/halo-data):
  - screen_steps_v8/{train,dev,test}.parquet
  - stage3_prep/{train_ids.txt,dev_ids.txt,typing_states.jsonl,scrolldown_rows.jsonl}
  - molmo_midtask/{states.jsonl,img/}
  - graph captures under --graphs-dir (graph_env/out if present, else ~/Downloads/halo-data/graphs)

Usage (halo mac venv + PYTHONPATH=<halo-private>):
  HF_HUB_OFFLINE=1 PYTHONPATH=$HOME/Downloads/halo-work/halo-private \
      $HOME/Downloads/halo-work/halo/.venv-mac/bin/python -B graph_env/assemble_v9.py --out <out_dir>
"""
import argparse
import base64
import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

import halo
from halo.environments.tasks.screen_step import load_expected, score_action

COMP_DATA = Path(halo.__file__).resolve().parent.parent / "competition" / "data"
if str(COMP_DATA) not in sys.path:
    sys.path.insert(0, str(COMP_DATA))
import build_screen_steps as BS  # noqa: E402

GRAPH_ENV_DIR = Path(__file__).resolve().parent
if str(GRAPH_ENV_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_ENV_DIR))
import molmo_rows as MR  # noqa: E402

COLUMNS = ["id", "prompt", "screenshot_b64", "answer", "action_type", "host"]
EVAL_BRANDS = {"github", "amazon", "arxiv"}


def img_sha(b64_or_bytes):
    raw = base64.b64decode(b64_or_bytes) if isinstance(b64_or_bytes, str) else b64_or_bytes
    return hashlib.sha256(raw).hexdigest()


def norm_prompt(prompt):
    return " ".join(str(prompt).lower().split())


def pair_key(row):
    return (img_sha(row["screenshot_b64"]), norm_prompt(row["prompt"]))


def resolve_typing_image(state, graphs_dir):
    """Map img/<batch>_<file> -> <graphs_dir>/<batch>/img/<file> (with state['source'] fallback)."""
    m = re.match(r"^img/(molmo_batch[^_]+|[^_]+_[^_]+)_(.+)$", state["image"])
    if m:
        p = graphs_dir / m.group(1) / "img" / m.group(2)
        if p.is_file():
            return p
    if state.get("source"):
        p = graphs_dir / state["source"]
        if p.is_file():
            return p
    raise FileNotFoundError(f"Cannot resolve typing image {state['image']!r} under {graphs_dir}")


def oracle_action(expected):
    """Construct a reply guaranteed to earn reward 1.0 under halo's score_action."""
    name = expected["name"]
    if name == "click":
        x, y, w, h = expected["bbox"]
        return {"name": "click", "point": [(y + h / 2) / expected["height"] * 1000, (x + w / 2) / expected["width"] * 1000]}
    if name == "progress":
        p = expected["params"]
        for bx in sorted((b for b in p["boxes"] if b["distance"] < p["distance"]), key=lambda b: b["distance"]):
            x, y, w, h = bx["bbox"]
            cand = {"name": "click", "point": [(y + h / 2) / expected["height"] * 1000, (x + w / 2) / expected["width"] * 1000]}
            if score_action(cand, expected) == 1.0:
                return cand
        way = "down" if p["scroll"]["down"] < p["distance"] else "up"
        return {"name": "scroll", "direction": way}
    if name == "scroll":
        return {"name": "scroll", "direction": "down" if expected["params"]["delta_y"] > 0 else "up"}
    if name == "keyboard_type":
        act = {"name": "keyboard_type", "text": expected["params"]["text"]}
        if expected.get("bbox") is not None:
            x, y, w, h = expected["bbox"]
            act["point"] = [(y + h / 2) / expected["height"] * 1000, (x + w / 2) / expected["width"] * 1000]
        return act
    if name == "keyboard_press":
        return {"name": "keyboard_press", "key": expected["params"]["key"]}
    if name == "goto":
        return {"name": "goto", "url": expected["params"]["url"]}
    if name == "send_msg_to_user":
        return {"name": "send_msg_to_user", "text": expected["params"]["msg"]}
    raise ValueError(f"Unsupported expected action {name!r}")


def build_scrolldown_rows(scrolldown_path, graphs_dir):
    """Build progress rows from scrolldown_rows.jsonl using molmo_rows.py + build_graph_row."""
    g_cache = {}
    out = []
    for line in scrolldown_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        sr = json.loads(line)
        cap = sr["capture"]
        if cap not in g_cache:
            g_cache[cap] = MR.Graph(str(graphs_dir / cap))
        g = g_cache[cap]
        t = g.env.trajs[sr["sample_id"]]
        d = g.dist(g.env.pages[t["goal"]])
        start = f"{g.env.pages[t['start']]}:0" if t["start"] in g.env.pages else None
        on_route = dict(MR.walk(g, t, d, start)) if (start and d.get(start, 0) >= 1) else {}
        mr = MR.make_row(g, t, sr["sid"], on_route.get(sr["sid"], []), d)
        if mr is None:
            continue
        jpeg = Path(mr["image"]).read_bytes()
        if BS.is_blank(jpeg):
            continue
        out.append(BS.build_graph_row(mr, jpeg))
    return out


def verify_split_rewards(rows, split_name):
    for row in rows:
        exp = load_expected(row["answer"])
        act = oracle_action(exp)
        got = score_action(act, exp)
        assert got == 1.0, f"{split_name} row {row['id']} oracle scored {got} (act={act})"


def main():
    default_graphs = GRAPH_ENV_DIR / "out"
    if not default_graphs.is_dir():
        default_graphs = Path(os.path.expanduser("~/Downloads/halo-data/graphs"))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--halo-dir", type=Path, default=Path(os.path.expanduser("~/Downloads/halo-data")))
    ap.add_argument("--graphs-dir", type=Path, default=default_graphs)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    halo_dir = args.halo_dir
    prep_dir = halo_dir / "stage3_prep"
    v8_dir = halo_dir / "screen_steps_v8"
    mid_dir = halo_dir / "molmo_midtask"

    v8_train = pd.read_parquet(v8_dir / "train.parquet").to_dict("records")
    v8_dev = pd.read_parquet(v8_dir / "dev.parquet").to_dict("records")
    v8_test = pd.read_parquet(v8_dir / "test.parquet").to_dict("records")

    v8_train_by_id = {r["id"]: r for r in v8_train}
    v8_dev_by_id = {r["id"]: r for r in v8_dev}

    train_ids = [l.strip() for l in (prep_dir / "train_ids.txt").open(encoding="utf-8") if l.strip()]
    dev_ids = [l.strip() for l in (prep_dir / "dev_ids.txt").open(encoding="utf-8") if l.strip()]
    typing_by_id = {
        r["id"]: r
        for r in (json.loads(l) for l in (prep_dir / "typing_states.jsonl").open(encoding="utf-8") if l.strip())
    }

    dev_rows, dev_groups = [], collections.Counter()
    seen_dev_ids, seen_dev_pairs = set(), set()
    for i in dev_ids:
        if i.startswith("typing:"):
            st = typing_by_id[i]
            jpeg = resolve_typing_image(st, args.graphs_dir).read_bytes()
            assert not BS.is_blank(jpeg), f"blank typing dev image {i}"
            row = BS.build_row(st, jpeg)
            grp = "typing"
        else:
            row = dict(v8_dev_by_id[i])
            grp = "graph" if i.startswith("graph:") else "old"
        pk = pair_key(row)
        assert row["id"] not in seen_dev_ids, f"duplicate dev id {row['id']}"
        assert pk not in seen_dev_pairs, f"duplicate dev (image, prompt) {row['id']}"
        seen_dev_ids.add(row["id"])
        seen_dev_pairs.add(pk)
        dev_rows.append(row)
        dev_groups[grp] += 1

    v8_dev_sites = {MR.brand(r["host"]) for r in dev_rows if not r["id"].startswith("typing:")}
    typing_dev_sites = {MR.brand(r["host"]) for r in dev_rows if r["id"].startswith("typing:")}
    banned_new_sites = v8_dev_sites | typing_dev_sites | EVAL_BRANDS

    train_rows, new_train_rows = [], []
    train_groups = collections.Counter()
    drops = collections.Counter()
    seen_train_ids, seen_train_pairs = set(), set()

    def try_add_train(row, grp, is_new=False):
        rid = row["id"]
        site = MR.brand(row["host"])
        if site in EVAL_BRANDS:
            drops[f"{grp}:eval_site"] += 1
            return False
        if is_new and site in banned_new_sites:
            drops[f"{grp}:dev_site_overlap"] += 1
            return False
        if rid in seen_dev_ids or rid in seen_train_ids:
            drops[f"{grp}:dup_id"] += 1
            return False
        pk = pair_key(row)
        if pk in seen_dev_pairs or pk in seen_train_pairs:
            drops[f"{grp}:dup_image_prompt"] += 1
            return False
        seen_train_ids.add(rid)
        seen_train_pairs.add(pk)
        train_rows.append(row)
        if is_new:
            new_train_rows.append(row)
        train_groups[grp] += 1
        return True

    for i in train_ids:
        if i.startswith("typing:"):
            st = typing_by_id[i]
            jpeg = resolve_typing_image(st, args.graphs_dir).read_bytes()
            if BS.is_blank(jpeg):
                drops["typing:blank"] += 1
                continue
            try_add_train(BS.build_row(st, jpeg), "typing", is_new=True)
        else:
            row = dict(v8_train_by_id[i])
            grp = "graph" if i.startswith("graph:") else "old"
            try_add_train(row, grp, is_new=False)

    for row in build_scrolldown_rows(prep_dir / "scrolldown_rows.jsonl", args.graphs_dir):
        try_add_train(row, "scrolldown", is_new=True)

    mid_drop = collections.Counter()
    mid_states = BS.read_states(mid_dir, mid_drop)
    for row in mid_states.get("train", []):
        try_add_train(row, "midtask", is_new=True)

    train_df = pd.DataFrame(train_rows, columns=COLUMNS).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    dev_df = pd.DataFrame(dev_rows, columns=COLUMNS)
    test_df = pd.DataFrame(v8_test, columns=COLUMNS)

    # Strict invariants required before writing
    assert train_df.id.is_unique, "train ids repeat"
    assert dev_df.id.is_unique, "dev ids repeat"
    assert set(train_df.id).isdisjoint(set(dev_df.id)), "train and dev share an id"
    tr_pairs = {pair_key(r) for r in train_rows}
    dv_pairs = {pair_key(r) for r in dev_rows}
    assert tr_pairs.isdisjoint(dv_pairs), "train and dev share (image, prompt)"
    assert all(MR.brand(r["host"]) not in (v8_dev_sites | typing_dev_sites) for r in new_train_rows), "new train site overlaps dev"
    assert all(MR.brand(r["host"]) not in EVAL_BRANDS for r in train_rows), "github/amazon/arxiv in train"

    verify_split_rewards(train_rows, "train")
    verify_split_rewards(dev_rows, "dev")
    verify_split_rewards(v8_test, "test")

    args.out.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(args.out / "train.parquet", index=False)
    dev_df.to_parquet(args.out / "dev.parquet", index=False)
    test_df.to_parquet(args.out / "test.parquet", index=False)

    tr_blind = {k: round(v, 4) for k, v in BS.blind_scores(train_rows).items()}
    dv_blind = {k: round(v, 4) for k, v in BS.blind_scores(dev_rows).items()}
    print(f"train {len(train_df)} groups={dict(train_groups)} types={dict(train_df.action_type.value_counts())}")
    print(f"dev   {len(dev_df)} groups={dict(dev_groups)} types={dict(dev_df.action_type.value_counts())}")
    print(f"test  {len(test_df)} types={dict(test_df.action_type.value_counts())}")
    print(f"train blind={tr_blind}")
    print(f"dev   blind={dv_blind}")
    print(f"drops={dict(drops)} mid_merge={dict(mid_drop)}")


if __name__ == "__main__":
    main()
