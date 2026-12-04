#!/usr/bin/env python
"""Turn collected browsing states (``states.jsonl`` and their screenshots) into a ``screen_step`` dataset: ``train``
parquet from the training sites, ``test`` from the held-out sites. Rows the environment cannot grade, and blank
screenshots (a page still loading), are dropped and counted.

A scroll is graded on its direction alone and most recorded scrolls go down, so on the raw states "always scroll down"
earns about a third of the reward. ``--max-scroll-per-direction`` caps the training scrolls of each direction; ``test``
is never resampled. The log gives, per split, what the best answers that ignore the screenshot would score.

A recorded click on a field followed by typing becomes one ``keyboard_type`` row with the click's target box, the
environment's action definition.

    PYTHONPATH=. python competition/data/build_screen_steps.py --states-dir <dir> --out <dir> \
        --max-scroll-per-direction 50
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

from datasets import Dataset
from PIL import Image, ImageStat

from halo.environments.tasks.screen_step import SCREENSHOT_KEY, load_expected, score_action
from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

# Grey-level standard deviation of a downscaled screenshot under which it holds nothing to act on.
BLANK_STDDEV = 3.0


def is_blank(jpeg: bytes) -> bool:
    with Image.open(io.BytesIO(jpeg)) as image:
        return ImageStat.Stat(image.convert("L").resize((128, 80))).stddev[0] < BLANK_STDDEV


def build_row(state: dict[str, Any], jpeg: bytes) -> dict[str, Any]:
    """Raises ``ValueError`` on a state the environment cannot grade."""
    answer = {
        "name": state["human"],
        "params": state["params"],
        "bbox": state["bbox"],
        "width": state["width"],
        "height": state["height"],
    }
    action_type = load_expected(answer)["name"]
    return {
        "id": state["id"],
        "prompt": f"Task: {state['task']}\nSteps so far:\n{state['history']}\nNext step JSON:",
        SCREENSHOT_KEY: base64.b64encode(jpeg).decode("ascii"),
        "answer": json.dumps(answer),
        "action_type": action_type,
        "host": state["host"],
    }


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


def cap_scrolls(rows: list[dict[str, Any]], per_direction: int) -> list[dict[str, Any]]:
    """``rows`` in their order with at most ``per_direction`` scrolls down and as many up. The kept ones are those of
    the smallest id hashes, so the choice depends on neither the order of the states nor a seed."""
    scrolls: dict[bool, list[str]] = {True: [], False: []}
    for row in rows:
        if row["action_type"] == "scroll":
            scrolls[json.loads(row["answer"])["params"]["delta_y"] > 0].append(row["id"])
    kept = {
        row_id
        for ids in scrolls.values()
        for row_id in sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:per_direction]
    }
    return [row for row in rows if row["action_type"] != "scroll" or row["id"] in kept]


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-scroll-per-direction", type=int, help="cap on training scrolls down, and on scrolls up")
    args = parser.parse_args()
    configure_cli_logging()

    rows: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    dropped: collections.Counter[str] = collections.Counter()
    seen: set[str] = set()
    with (args.states_dir / "states.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            state = json.loads(line)
            if state["id"] in seen:
                continue
            seen.add(state["id"])
            jpeg = (args.states_dir / state["image"]).read_bytes()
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
