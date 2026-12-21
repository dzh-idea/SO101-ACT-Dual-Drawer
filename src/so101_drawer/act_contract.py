"""CPU-only metadata checks shared by ACT training, replay and deployment."""

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

from .schema import IMAGE_KEY, JOINTS, UNITS, read_json

STATE, ACTION = "observation.state", "action"
VERSION = "0.5.1"


@dataclass(frozen=True)
class Plan:
    device: str
    seed: int
    validation_fraction: float
    batch_size: int
    steps: int
    save_every: int
    workers: int
    learning_rate: float
    chunk_size: int
    n_action_steps: int
    temporal_ensemble_coeff: float | None
    tiny: bool = False

    def __post_init__(self):
        if self.device not in ("cpu", "cuda") or type(self.tiny) is not bool:
            raise ValueError("Unsupported device or model preset")
        for key in (
            "batch_size",
            "steps",
            "save_every",
            "chunk_size",
            "n_action_steps",
            "seed",
            "workers",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key in ("workers", "seed") else 1):
                raise ValueError(f"Invalid {key}")
        if (
            self.seed >= 2**32
            or type(self.validation_fraction) not in (int, float)
            or not 0 < self.validation_fraction < 1
        ):
            raise ValueError("Expected a uint32 seed and validation_fraction between 0 and 1")
        if (
            type(self.learning_rate) not in (int, float)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("Invalid learning rate")
        if self.n_action_steps > self.chunk_size:
            raise ValueError("Expected 1 <= n_action_steps <= chunk_size")
        coeff = self.temporal_ensemble_coeff
        if coeff is not None and (
            type(coeff) not in (int, float) or not math.isfinite(coeff) or self.n_action_steps != 1
        ):
            raise ValueError("Temporal ensembling requires a finite coefficient and n_action_steps=1")

    def split(self, episodes: int) -> dict[str, list[int]]:
        if episodes < 2:
            raise ValueError("At least two complete episodes required for a holdout")
        ids = list(range(episodes))
        random.Random(self.seed).shuffle(ids)
        n = min(episodes - 1, max(1, round(episodes * self.validation_fraction)))
        return {"train": sorted(ids[n:]), "validation": sorted(ids[:n])}


def digest(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def data_version(root: Path) -> str:
    """Content selects the dataset revision, independent of its absolute path."""
    revision = hashlib.sha256()
    paths = [root / "recording.json"]
    for subdir in ("data", "meta", "videos"):
        paths.extend(
            sorted(
                path
                for path in (root / subdir).rglob("*")
                if path.suffix in (".json", ".parquet", ".mp4")
            )
        )
    for path in paths:
        revision.update(path.relative_to(root).as_posix().encode() + b"\0")
        revision.update(digest(path).encode())
    return revision.hexdigest()


def timing_version(root: Path) -> str:
    """Also bind host timing, frame IDs and wrist diagnostics used by the replay controller."""
    revision = hashlib.sha256()
    for path in sorted((root / "diagnostics").glob("*.json*")):
        revision.update(path.name.encode() + b"\0")
        revision.update(digest(path).encode())
    return revision.hexdigest()


def validate_contract(contract: dict, *, live=False):
    expected = {
        "joints": list(JOINTS),
        "units": list(UNITS),
        "image_key": IMAGE_KEY,
        "action_semantics": "sent_target",
        "color": "RGB",
    }
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(f"Mismatch in {key}")
    if contract.get("source") not in ({"leader"} if live else {"leader", "mock"}):
        raise ValueError("Invalid recording source. Synthetic models cannot drive a real arm")
    for key in ("width", "height", "fps"):
        if type(contract.get(key)) is not int or contract[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if not isinstance(contract.get("task"), str) or not contract["task"].strip():
        raise ValueError("Empty task")


def read_dataset(root: Path):
    recording = read_json(root / "recording.json")
    validate_contract(recording)
    info = read_json(root / "meta/info.json")
    if info["codebase_version"] != "v3.0" or info["fps"] != recording["fps"]:
        raise ValueError("Expected LeRobot v3.0 and matching control frequency")
    features = info["features"]
    for key in (STATE, ACTION):
        field = features[key]
        if (
            field["shape"] != [len(JOINTS)]
            or field["dtype"] != "float32"
            or field["names"] != [f"{joint}.pos" for joint in JOINTS]
        ):
            raise ValueError(f"Invalid shape, dtype or joint order for {key}")
    views = [name for name, field in features.items() if field["dtype"] in {"image", "video"}]
    if views != [IMAGE_KEY] or features[IMAGE_KEY]["shape"] != [
        recording["height"],
        recording["width"],
        3,
    ]:
        raise ValueError("Expected one matching D435 RGB stream")
    return recording, info["total_episodes"]
