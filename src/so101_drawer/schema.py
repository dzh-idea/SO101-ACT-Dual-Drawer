"""One red leader, one yellow follower, one D435 color stream."""

import json
import math
from pathlib import Path

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
UNITS = ("deg",) * 5 + ("percent",)
IMAGE_KEY = "observation.images.front"


def missing_slots(previous, current, fps):
    """Estimate skipped steps from validated frame IDs and independent clock deltas."""
    n, host, device = previous
    next_n, next_host, next_device = current
    # Round elapsed periods to the nearest slot. A single gap can show up in
    # several clocks, so count the largest discrepancy only once.
    slots = max(next_n - n, math.floor((next_host - host) * fps / 1e9 + 0.5))
    if device is not None:
        slots = max(slots, math.floor((next_device - device) * fps / 1000 + 0.5))
    return slots - 1


def capture_time(row):
    return row["frame_number"], row["image_ns"], row["device_ms"]


def unique_fields(items):
    """Reject ambiguous values instead of silently keeping the last control setting."""
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def read_json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_fields)
