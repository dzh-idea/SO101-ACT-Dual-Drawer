"""A started trial remains in the denominator, including a failed or interrupted trial."""

import csv
import os
from pathlib import Path
from uuid import uuid4

from .schema import read_json

FIELDS = (
    "layout_id",
    "attempt_id",
    "started",
    "item_1_correct",
    "item_2_correct",
    "drawer_1_closed",
    "drawer_2_closed",
    "order_ok",
    "intervention",
    "failure_stage",
    "evidence",
)
FLAGS = FIELDS[3:9]


def task_description(path: Path):
    cfg = read_json(path)
    mapping, placement, closure = (cfg[k] for k in ("assignments", "placement_order", "closure_order"))
    if not (
        isinstance(mapping, dict)
        and isinstance(placement, list)
        and isinstance(closure, list)
        and len(mapping) == len(placement) == len(closure) == 2
        and all(
            isinstance(x, str) and x and x == x.strip() and x.isprintable()
            for x in (*placement, *closure, *mapping.values())
        )
        and set(placement) == set(mapping)
        and len(set(closure)) == 2
        and set(closure) == set(mapping.values())
    ):
        raise ValueError("assign two distinct objects to two distinct drawers and order both lists")
    a, b = placement
    return (
        f"Place {a} in {mapping[a]}, then {b} in {mapping[b]}. "
        f"Push {closure[0]} closed, then push {closure[1]} closed."
    )


def score(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("wrong assessment columns")
        rows = list(reader)
    seen = set()
    layouts = set()
    successes = unknown = 0
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("truncated or malformed assessment")
        row = {k: v.strip() for k, v in row.items()}
        layout, attempt = row["layout_id"], row["attempt_id"]
        if not layout or any(row[k] not in ("", "0", "1") for k in ("started", *FLAGS)):
            raise ValueError("missing layout or invalid flag")
        if row["started"] != "1":
            if any(row[k] for k in (*FLAGS, "failure_stage")):
                raise ValueError("an annotated attempt must be marked started")
            continue
        if not attempt or (layout, attempt) in seen:
            raise ValueError("missing or duplicate attempt id within layout")
        seen.add((layout, attempt))
        layouts.add(layout)
        complete = all(row[k] == "1" for k in FLAGS[:-1]) and row["intervention"] == "0"
        if complete and row["failure_stage"]:
            raise ValueError("successful attempt has a failure stage")
        successes += complete
        if (
            not complete
            and not row["failure_stage"]
            and row["intervention"] != "1"
            and not any(row[k] == "0" for k in FLAGS[:-1])
        ):
            unknown += 1
    n = len(seen)
    return dict(
        layouts=len(layouts),
        attempts=n,
        successes=successes,
        unresolved=unknown,
        success_percent=round(successes * 100 / n, 3) if n else None,
    )


def start_attempt(path: Path, layout: str, evidence: Path):
    """Durably append before control starts. Human scoring is done after shutdown."""
    if not layout.strip() or layout.strip()[0] in "=+-@":
        raise ValueError("invalid layout")
    if path.exists():
        score(path)
        with path.open("rb") as f:
            f.seek(-1, 2)
            if f.read(1) not in (b"\r", b"\n"):
                raise ValueError("ensure final line is terminated before appending")
    path.parent.mkdir(parents=True, exist_ok=True)
    attempt = uuid4().hex
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0:
            w.writeheader()
        w.writerow(dict(layout_id=layout, attempt_id=attempt, started="1", evidence=evidence.as_posix()))
        f.flush()
        os.fsync(f.fileno())
    return attempt
