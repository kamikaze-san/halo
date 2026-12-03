#!/usr/bin/env python
"""Turn collected browsing states (``states.jsonl`` and their screenshots) into a ``screen_step`` dataset: ``train``
parquet from the training sites, ``test`` from the held-out sites. Rows the environment cannot grade, and blank
screenshots (a page still loading), are dropped and counted.

A scroll is graded on its direction alone and most recorded scrolls go down, so on the raw states "always scroll down"
earns about a third of the reward. ``--max-scroll-per-direction`` caps the training scrolls of each direction; ``test``
is never resampled. The log gives, per split, what the best answers that ignore the screenshot would score.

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
