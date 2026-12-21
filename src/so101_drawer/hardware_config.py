"""Pure checks for local LeRobot calibrations and USB bindings. No SDK imports."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

from .schema import JOINTS, IMAGE_KEY, read_json, unique_fields


def _port_key(port):
    # Include /dev/serial/by-id symlinks and Windows COM aliases.
    if re.fullmatch(r"(?:\\\\\.\\)?COM[1-9]\d*", port, re.I):
        return port.upper().split("\\")[-1]
    if not port.startswith("/dev/") or port != port.strip():
        raise ValueError("provide an absolute /dev/ path or COM port")
    return os.path.realpath(port)


def arms(config):
    """Validate distinct endpoints even before the first calibration exists."""
    read = read_json(config)
    result = {}
    for role in ("leader", "follower"):
        cfg = read[role]
        if set(cfg) != {
            "type",
            "id",
            "port",
            "match",
            "use_degrees",
            "calibration_dir",
            "calibration_sha256",
            "neutral_counts",
            "positive_counts",
            "wrist_limit_deg",
        }:
            raise ValueError(f"{role}: unexpected fields, start from hardware.example.json")
        if cfg["type"] != f"so101_{role}" or cfg["use_degrees"] is not True:
            raise ValueError(f"{role}: require so101_{role} and use_degrees=true")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cfg["id"]):
            raise ValueError(f"{role}: invalid arm id")
        _port_key(cfg["port"])
        match = cfg["match"]
        if set(match) not in ({"serial_number"}, {"location"}) or not all(
            isinstance(v, str) and v.strip() for v in match.values()
        ):
            raise ValueError(f"{role}: require one USB serial_number or location")
        cfg["calibration_dir"] = (Path(config).parent / cfg["calibration_dir"]).resolve()
        result[role] = cfg
    a, b = result.values()
    if (
        _port_key(a["port"]) == _port_key(b["port"])
        or a["match"] == b["match"]
        or a["id"].casefold() == b["id"].casefold()
        or a["calibration_dir"] == b["calibration_dir"]
    ):
        raise ValueError("require independent ports, USB identities, IDs and calibration directories")
    return result


def match_port(cfg, ports):
    candidates = [p for p in ports if all(getattr(p, k) == v for k, v in cfg["match"].items())]
    if len(candidates) != 1 or _port_key(candidates[0].device) != _port_key(cfg["port"]):
        raise ValueError("port missing, changed or USB identity ambiguous")


def calibration_path(cfg):
    return cfg["calibration_dir"] / (cfg["id"] + ".json")


def binding(follower, camera):
    """Identify the observation and action convention without storing USB IDs in datasets."""
    fields = {k: follower[k] for k in ("id", "calibration_sha256", "wrist_limit_deg")}
    payload = json.dumps([fields, camera], sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Axis:
    lo: int
    hi: int
    gripper: bool

    @property
    def zero(self):
        return self.lo if self.gripper else (self.lo + self.hi) / 2

    @property
    def tick(self):
        return 100 / (self.hi - self.lo) if self.gripper else 360 / 4095

    def decode(self, count):
        if type(count) is not int or not self.lo <= count <= self.hi:
            raise ValueError("encoder count outside calibrated range")
        if self.gripper:
            return (count - self.lo) * 100 / (self.hi - self.lo)
        return (count - self.zero) * 360 / 4095

    def encode(self, value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("non-finite or non-numeric target")
        if not self.decode(self.lo) <= value <= self.decode(self.hi):
            raise ValueError("physical target outside calibrated range")
        return round(value / self.tick + self.zero)


def axes(calibration):
    if set(calibration) != set(JOINTS):
        raise ValueError("missing or extra joint")
    result = []
    for index, name in enumerate(JOINTS, 1):
        item = calibration[name]
        if (
            set(item) != {"id", "drive_mode", "homing_offset", "range_min", "range_max"}
            or any(type(v) is not int for v in item.values())
            or item["id"] != index
            or item["drive_mode"] != 0
            or abs(item["homing_offset"]) > 2047
        ):
            raise ValueError(f"{name}: unexpected ID, direction or offset")
        lo, hi = item["range_min"], item["range_max"]
        if not 0 <= lo < hi <= 4095 or hi - lo < 100:
            raise ValueError(f"{name}: invalid single-turn span")
        if name == "wrist_roll" and (lo, hi) != (0, 4095):
            raise ValueError("wrist_roll: need verified full-scale LeRobot mapping")
        result.append(Axis(lo, hi, name == "gripper"))
    return tuple(result)


class Mapping:
    """Static binding and mechanical checks, including two hand-measured poses."""

    def __init__(self, cfg):
        blob = calibration_path(cfg).read_bytes()
        if sha256(blob).hexdigest() != cfg["calibration_sha256"]:
            raise ValueError("wrong calibration digest for arm")
        self.calibration = json.loads(blob, object_pairs_hook=unique_fields)
        self.axes = axes(self.calibration)
        limit = cfg["wrist_limit_deg"]
        if type(limit) not in (int, float) or not 0 < limit <= 160:
            raise ValueError("measure wrist clearance and set wrist_limit_deg in (0,160]")
        # Round inwards so both soft stops are exactly representable.
        edge = self.axes[4].decode(math.floor(2047.5 + limit / self.axes[4].tick))
        if edge <= 0:
            raise ValueError("wrist travel below one tick")
        self.ranges = tuple(
            (-edge, edge) if n == "wrist_roll" else (a.decode(a.lo), a.decode(a.hi))
            for n, a in zip(JOINTS, self.axes, strict=True)
        )
        for name, axis, neutral, positive in zip(
            JOINTS, self.axes, cfg["neutral_counts"], cfg["positive_counts"], strict=True
        ):
            start, end = axis.decode(neutral), axis.decode(positive)
            if abs(start) > 5 or not 1 <= end - start <= 10:
                raise ValueError(f"{name}: verify physical neutral and positive direction")
            if name == "wrist_roll" and max(abs(start), abs(end)) > edge:
                raise ValueError("wrist verification beyond stop")

    def decode(self, raw):
        if set(raw) != set(JOINTS):
            raise ValueError("incomplete bus sample")
        values = [axis.decode(raw[n]) for n, axis in zip(JOINTS, self.axes, strict=True)]
        if not self.ranges[4][0] <= values[4] <= self.ranges[4][1]:
            raise ValueError("wrist outside verified single-turn travel")
        return values

    def encode(self, values):
        raw = {n: a.encode(v) for n, a, v in zip(JOINTS, self.axes, values, strict=True)}
        if not self.ranges[4][0] <= values[4] <= self.ranges[4][1]:
            raise ValueError("wrist command beyond soft stop")
        return raw


def camera_config(cfg):
    if (
        set(cfg)
        != {
            "type",
            "image_key",
            "serial_number_or_name",
            "color_mode",
            "width",
            "height",
            "fps",
            "use_depth",
        }
        or cfg["type"] != "intelrealsense"
        or cfg["image_key"] != IMAGE_KEY
        or cfg["color_mode"] != "rgb"
        or type(cfg["use_depth"]) is not bool
        or not re.fullmatch(r"[0-9]+", cfg["serial_number_or_name"])
        or not all(type(cfg[k]) is int and cfg[k] > 0 for k in ("width", "height", "fps"))
    ):
        raise ValueError(f"require RealSense serial, RGB, {IMAGE_KEY} and positive dimensions/fps")
    return cfg
