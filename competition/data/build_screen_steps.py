#!/usr/bin/env python
"""Turn collected browsing states (``states.jsonl`` and their screenshots) or page-graph rows into a ``screen_step``
dataset: ``train`` parquet from the training sites, ``test`` from the held-out sites. Rows the environment cannot grade, and blank
screenshots (a page still loading), are dropped and counted.

A scroll is graded on its direction alone and most recorded scrolls go down, so on the raw states "always scroll down"
earns about a third of the reward. ``--max-scroll-per-direction`` caps the training scrolls of each direction; ``test``
is never resampled. The log gives, per split, what the best answers that ignore the screenshot would score.

A recorded click on a field followed by typing becomes one ``keyboard_type`` row with the click's target box, the
environment's action definition.

A page-graph row is one JSON line: ``image`` (a path), ``task``, ``history``, ``url``, ``sid``, ``distance``, ``width``,
``height``, ``boxes`` (``x``, ``y``, ``w``, ``h``, ``next_dist``) and ``scroll`` (``down``, ``up``). Rows of one site
share screenshots across targets, so a clean held-out set is another site's file.

    PYTHONPATH=. python competition/data/build_screen_steps.py --states-dir <dir> --out <dir> \
        --max-scroll-per-direction 50
    PYTHONPATH=. python competition/data/build_screen_steps.py --graph-train <a.jsonl> --graph-test <b.jsonl> --out <dir>
"""

import argparse
import base64
import collections
import hashlib
import io
import json
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from datasets import Dataset
from PIL import Image, ImageStat

from halo.environments.tasks.screen_step import (
    SCREENSHOT_KEY,
    SCROLL_DIRECTIONS,
    gaining_actions,
    load_expected,
    score_action,
)
from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

# Grey-level standard deviation of a downscaled screenshot under which it holds nothing to act on.
BLANK_STDDEV = 3.0
# Steps of history a prompt carries.
HISTORY_WINDOW = 6


def is_blank(jpeg: bytes) -> bool:
    with Image.open(io.BytesIO(jpeg)) as image:
        return ImageStat.Stat(image.convert("L").resize((128, 80))).stddev[0] < BLANK_STDDEV


def _row(row_id: str, task: str, history: str, jpeg: bytes, answer: dict[str, Any], host: str) -> dict[str, Any]:
    """Raises ``ValueError`` on an answer the environment cannot grade."""
    action_type = load_expected(answer)["name"]
    return {
        "id": row_id,
        "prompt": f"Task: {task}\nSteps so far:\n{history}\nNext step JSON:",
        SCREENSHOT_KEY: base64.b64encode(jpeg).decode("ascii"),
        "answer": json.dumps(answer),
        "action_type": action_type,
        "host": host,
    }


def build_row(state: dict[str, Any], jpeg: bytes) -> dict[str, Any]:
    """Raises ``ValueError`` on a state the environment cannot grade."""
    answer = {
        "name": state["human"],
        "params": state["params"],
        "bbox": state["bbox"],
        "width": state["width"],
        "height": state["height"],
    }
    return _row(state["id"], state["task"], state["history"], jpeg, answer, state["host"])


def build_graph_row(graph: dict[str, Any], jpeg: bytes) -> dict[str, Any]:
    """One page-graph row; the id names the target page and the screen. Raises ``ValueError`` on a row no action of
    which gets closer to the target."""
    boxes = [{"bbox": [b["x"], b["y"], b["w"], b["h"]], "distance": b["next_dist"]} for b in graph["boxes"]]
    answer = {
        "name": "progress",
        "params": {"distance": graph["distance"], "scroll": graph["scroll"], "boxes": boxes},
        "width": graph["width"],
        "height": graph["height"],
    }
    digest = hashlib.sha256(f"{graph['url']} {graph['sid']}".encode()).hexdigest()[:16]
    history = "\n".join(graph["history"][-HISTORY_WINDOW:]) or "none"
    return _row(f"graph:{digest}", graph["task"], history, jpeg, answer, urlsplit(graph["url"]).netloc)


# The start of one history entry, "<step>. <action>(".
_ENTRY_START = re.compile(r"(?m)^(?=\d+\. \w+\()")


def merge_history(prompt: str) -> str:
    """``prompt`` without the click line in front of the typing line of the next step: the two are one action."""
    head, rest = prompt.split("Steps so far:\n", 1)
    history, tail = rest.rsplit("\nNext step JSON:", 1)
    entries = [entry.rstrip("\n") for entry in _ENTRY_START.split(history) if entry.strip()]
    heads = [re.match(r"(\d+)\. (\w+)\(", entry) for entry in entries]
    kept = []
    for entry, now, after in zip(entries, heads, [*heads[1:], None], strict=True):
        if now and after and now[2] == "click" and after[2] == "keyboard_type" and int(after[1]) == int(now[1]) + 1:
            continue
        kept.append(entry)
    return "{}Steps so far:\n{}\nNext step JSON:{}".format(head, "\n".join(kept), tail)


def merge_click_then_type(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A click row and the typing row of the next step become one ``keyboard_type`` row: the click's screenshot, history
    and target box with the typed text. Row ids are ``<trajectory>:<step>``; a row whose partner is absent stays."""
    by_id = {row["id"]: row for row in rows}
    pairs = {}
    for row in rows:
        trajectory, _, step = row["id"].rpartition(":")
        if row["action_type"] != "click" or not step.isdigit():
            continue
        typed = by_id.get(f"{trajectory}:{int(step) + 1}")
        if typed is not None and typed["action_type"] == "keyboard_type":
            pairs[row["id"]] = typed
    absorbed = {typed["id"] for typed in pairs.values()}
    merged = []
    for row in rows:
        if row["id"] in absorbed:
            continue
        row = {**row, "prompt": merge_history(row["prompt"])}
        if row["id"] in pairs:
            click = json.loads(row["answer"])
            answer = {**json.loads(pairs[row["id"]]["answer"])}
            answer.update({key: click[key] for key in ("bbox", "width", "height")})
            load_expected(answer)
            row.update(answer=json.dumps(answer), action_type="keyboard_type")
        merged.append(row)
    return merged


def find_scroll_way(row: dict[str, Any]) -> str | None:
    """The direction of a row that only a scroll that way can earn, else ``None``."""
    answer = json.loads(row["answer"])
    params = answer["params"]
    if row["action_type"] == "scroll":
        return "down" if params["delta_y"] > 0 else "up"
    if answer["name"] != "progress" or gaining_actions(answer) != {"scroll"}:
        return None
    ways = [way for way in SCROLL_DIRECTIONS if params["scroll"][way] < params["distance"]]
    return ways[0] if len(ways) == 1 else None


def cap_scrolls(rows: list[dict[str, Any]], per_direction: int) -> list[dict[str, Any]]:
    """``rows`` in their order with at most ``per_direction`` rows that only a scroll down can earn and as many for up.
    The kept ones are those of the smallest id hashes, so the choice depends on neither the order of the rows nor a
    seed."""
    ways = {row["id"]: find_scroll_way(row) for row in rows}
    kept = {
        row_id
        for way in SCROLL_DIRECTIONS
        for row_id in sorted(
            (i for i, found in ways.items() if found == way), key=lambda i: hashlib.sha256(i.encode()).hexdigest()
        )[:per_direction]
    }
    return [row for row in rows if ways[row["id"]] is None or row["id"] in kept]


def blind_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean strict reward of fixed answers that never look at the row: scrolling either way, and the key and the site
    the rows ask for most often."""
    expected = [load_expected(row["answer"]) for row in rows]
    actions = {f"scroll {way}": {"name": "scroll", "direction": way} for way in ("down", "up")}
    for kind, field, answer_field in (("keyboard_press", "key", "key"), ("goto", "url", "url")):
        values = collections.Counter(str(e["params"][field]) for e in expected if e["name"] == kind)
        if values:
            value = values.most_common(1)[0][0]
            actions[f"{kind} {value}"] = {"name": kind, answer_field: value}
    return {label: sum(score_action(a, e) for e in expected) / len(expected) for label, a in actions.items()}


def read_states(states_dir: Path, dropped: collections.Counter[str]) -> dict[str, list[dict[str, Any]]]:
    """The rows of ``states.jsonl`` by split, clicks merged with the typing after them; counts what it drops."""
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    seen: set[str] = set()
    with (states_dir / "states.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            state = json.loads(line)
            if state["id"] in seen:
                continue
            seen.add(state["id"])
            jpeg = (states_dir / state["image"]).read_bytes()
            if is_blank(jpeg):
                dropped["blank screenshot"] += 1
                continue
            try:
                row = build_row(state, jpeg)
            except ValueError:
                dropped[f"ungradable {state['human']}"] += 1
                continue
            rows["test" if state["heldout"] else "train"].append(row)

    for split, split_rows in rows.items():
        rows[split] = merge_click_then_type(split_rows)
        dropped[f"{split} click and typing merged into one row"] = len(split_rows) - len(rows[split])
    return rows


def read_graph_rows(
    files: dict[str, list[Path]], dropped: collections.Counter[str]
) -> dict[str, list[dict[str, Any]]]:
    """The page-graph rows of each split's files; a target and screen seen before is skipped."""
    rows: dict[str, list[dict[str, Any]]] = {split: [] for split in files}
    seen: set[str] = set()
    for split, paths in files.items():
        for path in paths:
            with path.open(encoding="utf-8") as lines:
                for line in lines:
                    graph = json.loads(line)
                    jpeg = Path(graph["image"]).read_bytes()
                    if is_blank(jpeg):
                        dropped["blank screenshot"] += 1
                        continue
                    try:
                        row = build_graph_row(graph, jpeg)
                    except ValueError:
                        dropped["ungradable graph row"] += 1
                        continue
                    if row["id"] in seen:
                        dropped["repeated graph row"] += 1
                        continue
                    seen.add(row["id"])
                    rows[split].append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--states-dir", type=Path)
    source.add_argument("--graph-train", type=Path, nargs="+", help="page-graph row files of the training sites")
    parser.add_argument("--graph-test", type=Path, nargs="+", default=[], help="page-graph row files of other sites")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-scroll-per-direction", type=int, help="cap on training scrolls down, and on scrolls up")
    args = parser.parse_args()
    configure_cli_logging()

    dropped: collections.Counter[str] = collections.Counter()
    if args.states_dir is not None:
        rows = read_states(args.states_dir, dropped)
    else:
        rows = read_graph_rows({"train": args.graph_train, "test": args.graph_test}, dropped)

    if args.max_scroll_per_direction is not None:
        before = len(rows["train"])
        rows["train"] = cap_scrolls(rows["train"], args.max_scroll_per_direction)
        dropped["train scroll over the cap"] = before - len(rows["train"])

    args.out.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        if not split_rows:
            continue
        Dataset.from_list(split_rows).to_parquet(args.out / f"{split}.parquet")
        by_type = collections.Counter(row["action_type"] for row in split_rows)
        hosts = len({row["host"] for row in split_rows})
        logger.info("%s: %d rows, %d hosts, %s", split, len(split_rows), hosts, dict(by_type))
        logger.info("%s: blind answers score %s", split, {k: round(v, 3) for k, v in blind_scores(split_rows).items()})
    logger.info("dropped: %s", dict(dropped))


if __name__ == "__main__":
    main()
