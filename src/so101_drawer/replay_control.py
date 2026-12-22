"""Rehearse a saved policy on the recorded timeline. No bus, camera or motion APIs."""

import json
from pathlib import Path

from .bench import Bench
from .control import Limits, Session, wrist_deg
from .data import Metrics
from .data_lerobot import _diagnostics, _episode, _open
from .hardware_config import Mapping, arms, binding, camera_config
from .schema import JOINTS, UNITS, read_json


class RecordedRig:
    """Play a measured state at each frame. The simulated write cannot change future inputs."""

    units = UNITS

    def __init__(self, recording, config: Path | None):
        self.fps, self.width, self.height = (recording[k] for k in ("fps", "width", "height"))
        self.mapping = None
        if recording["source"] == "mock":
            if config is not None:
                raise ValueError("Mock recordings cannot use physical calibration")
            self.ranges, self.resolution = Bench.ranges, Bench.resolution
        else:
            if recording["source"] != "leader" or config is None:
                raise ValueError("Physical recordings require local calibration files")
            follower = arms(config)["follower"]
            camera = camera_config(read_json(config)["camera"])
            if binding(follower, camera) != recording.get("binding"):
                raise ValueError("Recording does not match the follower and camera binding")
            self.mapping = Mapping(follower)
            self.ranges = self.mapping.ranges
            self.resolution = tuple(a.tick for a in self.mapping.axes)

    def load(self, row, rgb):
        self.row, self.rgb = row, rgb
        self.now = row["image_ns"]

    def clock(self):
        return self.now

    def camera(self):
        row = self.row
        return self.rgb, row["frame_number"], row["image_ns"], row["device_ms"], row["clock_domain"]

    def state(self):
        self.now = self.row["state_ns"]
        state = self.row["state"].copy()
        if self.mapping is None:
            # Hand-built fixtures may not lie exactly on the wrist encoder grid.
            tick = round(state[4] * 4095 / 360 + 2047.5)
            state[4] = wrist_deg(tick)
        else:
            tick = self.row["measured_wrist_tick"]
        return state, tick

    def quantize(self, values):
        if self.mapping:
            return self.mapping.decode(self.mapping.encode(values))
        return Bench.quantize(values)

    def send(self, goals):
        self.now = self.row["send_ns"]
        return goals.copy()


class TimedPolicy:
    """Use the recorded pre-write interval, independent of the replay machine's CPU speed."""

    def __init__(self, runner, rig):
        self.runner, self.rig = runner, rig

    def predict(self, rgb, state):
        raw = self.runner.predict(rgb, state)
        self.rig.now = self.rig.row.get("send_start_ns", self.rig.now)
        return raw

    def reset(self):
        self.runner.reset()


def run(root, recording, validation, runner, limits, trace, hardware=None):
    """Apply the same controller as deployment, one fresh session per held-out episode."""
    import numpy as np

    ds = _open(root)
    rig = RecordedRig(recording, hardware)
    limits = Limits.load(limits)
    if trace.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep traces outside the dataset")
    trace.parent.mkdir(parents=True, exist_ok=True)
    maximum = [0.0] * len(JOINTS)
    frames = limited = gap_resets = 0
    with trace.open("x", encoding="utf-8") as out:
        for index in validation:
            rows = _diagnostics(root, recording, Metrics(), index)
            session = Session(rig, limits, clock=rig.clock, policy=TimedPolicy(runner, rig))
            try:
                for (decoded, rgb), row in zip(_episode(ds, index), rows, strict=True):
                    if decoded["task"] != runner.task or any(
                        not np.array_equal(decoded[k], np.asarray(row[k], dtype=np.float32))
                        for k in ("state", "action")
                    ):
                        raise ValueError("Replayed data and capture diagnostics disagree")
                    rig.load(row, rgb)
                    previous = session.last
                    try:
                        result = session.step()
                    except Exception as exc:
                        print(
                            json.dumps(dict(episode=index, frame=row["frame_index"], blocked=str(exc))),
                            file=out,
                        )
                        raise
                    before = previous if previous is not None else result["state"]
                    steps = [abs(x - y) for x, y in zip(before, result["action"], strict=True)]
                    maximum = [max(a, b) for a, b in zip(maximum, steps, strict=True)]
                    # Separate clipping from ordinary sub-tick rounding.
                    changed = any(
                        abs(a - b) > tick / 2 + 1e-7
                        for a, b, tick in zip(
                            result["raw"], result["action"], rig.resolution, strict=True
                        )
                    )
                    record = dict(
                        source=recording["source"],
                        episode=index,
                        frame=row["frame_index"],
                        image_ns=row["image_ns"],
                        state=result["state"],
                        prediction=result["raw"],
                        recorded_target=row["action"],
                        bounds=result["bounds"],
                        guarded_target=result["action"],
                        limited=changed,
                    )
                    if "policy_reset_after_gap" in result:
                        gap_resets += 1
                        record["policy_reset_after_gap"] = result["policy_reset_after_gap"]
                    print(json.dumps(record, allow_nan=False), file=out)
                    frames += 1
                    limited += changed
            finally:
                session.close()
    if not frames:
        raise ValueError("No control frames")
    return dict(
        source=recording["source"],
        comparison="recorded observations, simulated commands",
        clock="recorded host times",
        episodes=validation,
        frames=frames,
        limited_frames=limited,
        policy_resets_after_gap=gap_resets,
        joints=list(JOINTS),
        units=list(UNITS),
        max_command_step=maximum,
        robot_commands=0,
        task_success=None,
    )
