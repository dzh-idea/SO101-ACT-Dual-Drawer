"""One fail-closed path for joint teleoperation and ACT. No hardware imports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns

from .schema import JOINTS, UNITS, missing_slots, read_json


class Stop(RuntimeError):
    """A tripped loop may never be rearmed. Start a new, confirmed session."""


def require(ok, message):
    if not ok:
        raise Stop(message)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def vector(xs, name):
    require(len(xs) == 6 and all(finite(x) for x in xs), f"invalid {name}")
    return list(xs)


@dataclass(frozen=True)
class Limits:
    fps: int
    relative: tuple
    step: tuple
    reject: tuple
    age: float
    pair: float
    period: float
    margin: int

    @classmethod
    def load(cls, path: Path):
        c = read_json(path)
        require(tuple(c["units"]) == UNITS, "expected degrees and gripper percent")
        fps = c["fps"]
        require(type(fps) is int and 1 <= fps <= 60, "invalid fps")

        def channels(name, ceiling):
            d = c[name]
            require(set(d) == set(JOINTS), f"check {name} channel names")
            values = tuple(d[j] for j in JOINTS)
            require(all(finite(x) and 0 < x <= ceiling for x in values), f"invalid {name}")
            return values

        rel = channels("max_relative_target", 20)
        step = channels("max_sent_step", 20)
        reject = channels("reject_error", 60)
        require(all(r >= a for r, a in zip(reject, rel)), "inconsistent rejection thresholds")
        age, pair, period = (c[k] for k in ("max_age_ms", "max_pair_ms", "max_period_ms"))
        require(
            all(finite(x) and 0 < x <= 3000 / fps for x in (age, pair, period))
            and pair <= age
            and period >= 1000 / fps,
            "invalid sampling deadlines",
        )
        margin = c["wrist_margin_ticks"]
        require(type(margin) is int and 0 < margin < 2047, "invalid wrist guard band")
        return cls(fps, rel, step, reject, age * 1e6, pair * 1e6, period * 1e6, margin)


def wrist_deg(tick):
    require(type(tick) is int and 0 <= tick <= 4095, "invalid single-turn count")
    return (tick - 2047.5) * 360 / 4095


def wrist_check(angle, tick, previous, margin):
    # Linear position mode. Never interpret 4095 -> 0 as one tick.
    require(abs(wrist_deg(tick) - angle) < 1e-6, "wrist zero/direction mismatch")
    if previous is not None:
        require(abs(tick - previous) <= 228, "wrist discontinuity or wrap")
    require(margin <= tick <= 4095 - margin, "wrist boundary guard")
    return tick


class Session:
    """One run owns the last *verified send*, independently of measured positions."""

    def __init__(self, rig, limits, *, policy=None, clock=monotonic_ns, cancelled=lambda: False):
        self.rig, self.limits, self.policy = rig, limits, policy
        self.clock, self.cancelled = clock, cancelled
        self.closed = False
        self.last = self.previous_state = self.last_ns = None
        self.previous_frame = self.measured_tick = self.leader_tick = None
        self.audit = {}
        self.check_contract()
        if policy is not None:
            policy.reset()

    def check_contract(self):
        require(tuple(self.rig.units) == UNITS, "device units mismatch")
        require(self.rig.fps == self.limits.fps, "control/camera fps mismatch")
        require(
            len(self.rig.ranges) == 6
            and all(finite(a) and finite(b) and a < b for a, b in self.rig.ranges),
            "invalid calibration ranges",
        )
        require(all(x > 0 for x in vector(self.rig.resolution, "resolution")), "invalid resolution")
        lo, hi = self.rig.ranges[-1]
        require(0 <= lo < hi <= 100, "invalid gripper percent calibration")

    def close(self):
        if not self.closed:
            self.closed = True
            if self.policy is not None:
                self.policy.reset()

    def step(self, episode=None):
        require(not self.closed, "session stopped")
        self.audit = {"sent": False, "status": "blocked"}
        try:
            return self._step(episode)
        except BaseException as error:
            self.audit["reason"] = f"{type(error).__name__}: {error}"
            self.close()
            raise

    def _step(self, episode):
        c, hw, row = self.limits, self.rig, self.audit
        self.check_contract()
        require(not self.cancelled(), "emergency stop")
        if self.last_ns is not None and hasattr(hw, "set_interlock"):
            # A lost frame must not leave the powered arm waiting for the
            # camera's longer start-up timeout.
            hw.set_interlock(self.cancelled, self.last_ns + c.period)
        rgb, number, image_ns, device_ms, domain = hw.camera()
        require(isinstance(rgb, bytes) and len(rgb) == hw.width * hw.height * 3, "invalid RGB")
        require(
            type(number) is int and number >= 0 and type(image_ns) is int and image_ns >= 0,
            "invalid camera metadata",
        )
        require(device_ms is None or (finite(device_ms) and device_ms >= 0), "invalid device time")
        require(
            (device_ms is None and domain is None)
            or (device_ms is not None and isinstance(domain, str) and bool(domain.strip())),
            "invalid clock domain",
        )
        if self.previous_frame:
            n, ts, ms, dom = self.previous_frame
            require(
                number > n
                and image_ns > ts
                and dom == domain
                and (
                    (ms is None and device_ms is None)
                    or (ms is not None and device_ms is not None and device_ms > ms)
                ),
                "repeated/reversed frame or clock change",
            )
            require(
                image_ns - ts <= c.period and (ms is None or (device_ms - ms) * 1e6 <= c.period),
                "camera interval exceeds control deadline",
            )
            gap = missing_slots((n, ts, ms), (number, image_ns, device_ms), c.fps)
            if self.policy is not None and gap:
                # Both queued actions and temporal ensemble state depend on contiguous samples.
                self.policy.reset()
                row["policy_reset_after_gap"] = gap
        row.update(frame_number=number, image_ns=image_ns, device_ms=device_ms, clock_domain=domain)
        state, tick = hw.state()
        state_ns = self.clock()
        state = vector(state, "state")
        row.update(state=state, state_ns=state_ns, measured_wrist_tick=tick)
        require(0 <= state_ns - image_ns <= c.pair, "stale or mispaired RGB")
        require(self.last_ns is None or state_ns - self.last_ns <= c.period, "control timeout")
        wrist_check(state[4], tick, self.measured_tick, c.margin)
        for i, (low, high) in enumerate(hw.ranges):
            require(low - 1e-7 <= state[i] <= high + 1e-7, f"{JOINTS[i]} outside calibrated range")
            if self.previous_state is not None:
                require(
                    abs(state[i] - self.previous_state[i]) <= c.reject[i], f"{JOINTS[i]} feedback jump"
                )
        if self.policy is None:
            raw, leader_tick = hw.leader()
            raw = vector(raw, "leader")
            row.update(raw=raw, leader_wrist_tick=leader_tick)
            self.leader_tick = wrist_check(raw[4], leader_tick, self.leader_tick, c.margin)
        else:
            raw = vector(self.policy.predict(rgb, state.copy()), "ACT")
            row.update(raw=raw)
        require(0 <= raw[-1] <= 100, "invalid gripper command")
        now = self.clock()
        dt = 1e9 / c.fps if self.last_ns is None else now - self.last_ns
        require(0.25e9 / c.fps <= dt <= c.period, "control timeout or burst")
        # A short cycle reduces the step budget. A late cycle never increases it.
        scale = min(1.0, dt * c.fps / 1e9)
        desired, bounds = [], []
        for i, (low, high) in enumerate(hw.ranges):
            x, y = state[i], raw[i]
            require(
                low - 1e-7 <= y <= high + 1e-7,
                f"{JOINTS[i]} outside calibrated range",
            )
            require(abs(y - x) <= c.reject[i], f"{JOINTS[i]} excessive tracking error")
            previous = self.last[i] if self.last is not None else x
            a = max(low, x - c.relative[i], previous - c.step[i] * scale)
            b = min(high, x + c.relative[i], previous + c.step[i] * scale)
            require(a <= b, f"{JOINTS[i]} disjoint step and position limits")
            # Aim inside the interval before rounding, then check the actual lattice point.
            half = hw.resolution[i] / 2
            desired.append(min(b - half, max(a + half, y)) if b - a >= 2 * half else (a + b) / 2)
            bounds.append((a, b))
        command = vector(hw.quantize(desired), "quantized target")
        for j, value, (a, b) in zip(JOINTS, command, bounds, strict=True):
            require(a - 1e-7 <= value <= b + 1e-7, f"{j} quantization outside limits")
        out_tick = round(command[4] * 4095 / 360 + 2047.5)
        wrist_check(command[4], out_tick, tick, c.margin)
        row.update(requested=command, goal_wrist_tick=out_tick, bounds=bounds)
        before = self.clock()
        require(0 <= before - image_ns <= c.age, "image expired during inference")
        require(self.last_ns is None or before - self.last_ns <= c.period, "send timeout")
        require(not self.cancelled(), "emergency stop")
        if hasattr(hw, "set_interlock"):
            deadline = image_ns + c.age
            if self.last_ns is not None:
                deadline = min(deadline, self.last_ns + c.period)
            hw.set_interlock(self.cancelled, deadline)
        row.update(status="send_unconfirmed", send_start_ns=before)
        actual = vector(hw.send(command.copy()), "driver return")
        end = self.clock()
        row.update(action=actual, send_ns=end)
        require(all(abs(a - b) < 1e-7 for a, b in zip(actual, command)), "driver target mismatch")
        row.update(sent=True, status="verified")
        require(before <= end and end - image_ns <= c.age, "write deadline exceeded")
        require(self.last_ns is None or end - self.last_ns <= c.period, "readback exceeded period")
        require(not self.cancelled(), "emergency stop during write")
        self.last, self.previous_state, self.last_ns = actual.copy(), state.copy(), before
        self.previous_frame = (number, image_ns, device_ms, domain)
        self.measured_tick = tick
        if episode is not None:
            episode.append(rgb, row)
        return row
