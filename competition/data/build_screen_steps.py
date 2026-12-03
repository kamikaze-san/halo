#!/usr/bin/env python
"""Turn collected browsing states (``states.jsonl`` and their screenshots) into a ``screen_step`` dataset: ``train``
parquet from the training sites, ``test`` from the held-out sites. Rows the environment cannot grade, and blank
screenshots (a page still loading), are dropped and counted.

    PYTHONPATH=. python competition/data/build_screen_steps.py --states-dir <dir> --out <dir>
"""

import argparse
import base64
import collections
import io
import json
import logging
from pathlib import Path
from typing import Any

from datasets import Dataset
from PIL import Image, ImageStat

from halo.environments.tasks.screen_step import SCREENSHOT_KEY, load_expected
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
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

    args.out.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        if not split_rows:
            continue
        Dataset.from_list(split_rows).to_parquet(args.out / f"{split}.parquet")
        by_type = collections.Counter(row["action_type"] for row in split_rows)
        hosts = len({row["host"] for row in split_rows})
        logger.info("%s: %d rows, %d hosts, %s", split, len(split_rows), hosts, dict(by_type))
    logger.info("dropped: %s", dict(dropped))


if __name__ == "__main__":
    main()
