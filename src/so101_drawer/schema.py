"""One red leader, one yellow follower, one D435 color stream."""

import json
from pathlib import Path

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
UNITS = ("deg",) * 5 + ("percent",)
IMAGE_KEY = "observation.images.front"


def unique_fields(items):
    """Reject ambiguous values instead of silently keeping the last control setting."""
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def read_json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_fields)
