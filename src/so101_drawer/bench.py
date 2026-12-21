"""Deterministic software fixtures. No serial, camera, dataset SDK or torch imports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import fmean

from .control import Limits, Session, Stop, wrist_deg
from .schema import UNITS


class Bench:
    fps, width, height = 30, 64, 64
    units = UNITS
    resolution = (360 / 4095,) * 5 + (0.1,)
    ranges = ((-180, 180),) * 5 + ((0, 100),)

    def __init__(self, tick=2048):
        self.n = 0
        self.t = 1_000_000_000
        self.measured = self.quantize([0, 0, 0, 0, wrist_deg(tick), 50])
        self.request = [0, 0, 12, 0, wrist_deg(tick), 55]
        self.commands = []

    def clock(self):
        return self.t

    def camera(self):
        self.n += 1
        self.t = 1_000_000_000 + self.n * 1_000_000_000 // self.fps
        rgb = bytes([self.n % 256, 80, 140]) * self.width * self.height
        return rgb, self.n, self.t, self.n * 1000 / self.fps, "simulated"

    def state(self):
        self.t += 1_000_000
        return self.measured.copy(), round(self.measured[4] * 4095 / 360 + 2047.5)

    def leader(self):
        self.t += 1_000_000
        return self.request.copy(), round(self.request[4] * 4095 / 360 + 2047.5)

    @staticmethod
    def quantize(values):
        return [wrist_deg(round(x * 4095 / 360 + 2047.5)) for x in values[:5]] + [round(values[-1], 1)]

    def send(self, values):
        self.t += 1_000_000
        self.commands.append(values.copy())
        self.measured = self.quantize([(x + y) / 2 for x, y in zip(self.measured, values)])
        return values.copy()


def simulate(root: Path, limits: Limits, task: str, frames: int = 12, episodes: int = 1):
    from .data import Store

    if not 1 <= frames <= 300 or not 1 <= episodes <= 32:
        raise ValueError("choose 1 to 32 mock episodes of 1 to 300 frames")
    root.mkdir(parents=True, exist_ok=False)
    store = Store(root, fps=Bench.fps, width=Bench.width, height=Bench.height, task=task, source="mock")
    for index in range(episodes):
        rig = Bench()
        if index:
            # Vary leader inputs only. The feedback and labels come from Session.
            sign = -1 if index % 2 else 1
            rig.request[0] = (index * 5) % 13 - 6
            rig.request[2] = sign * (8 + index % 11)
            rig.request[4] = wrist_deg(2048 + sign * (20 + index))
            rig.request[5] = 50 + sign * (5 + index % 7)
        session = Session(rig, limits, clock=rig.clock)
        ep = store.begin()
        try:
            for _ in range(frames):
                session.step(ep)
            ep.save()
        finally:
            session.close()
        rows = [row for row, _ in store.frames(index)]
        if not (rows[0]["raw"] != rows[0]["action"] and [r["action"] for r in rows] == rig.commands):
            raise AssertionError("saved target mismatch")
    return store.check()


def elbow():
    """30 Hz, identical elbow request in degrees. No measured trace available."""
    targets = [0.0] * 5 + [36.0] * 40 + [-12.0] * 45 + [0.0] * 30
    rows = []
    summary = {}
    for cap in (3, 15):
        observed = previous = 0.0
        states, errors, steps, clips = [], [], [], 0
        for i, want in enumerate(targets):
            sent = min(observed + cap, max(observed - cap, want))
            clips += abs(sent - want) > 1e-9
            steps.append(abs(sent - previous))
            errors.append(abs(observed - want))
            states.append(observed)
            rows.append(
                dict(
                    frame=i,
                    relative_deg=cap,
                    request_deg=want,
                    sim_state_deg=observed,
                    sent_deg=sent,
                    absolute_error_deg=errors[-1],
                )
            )
            observed += 0.5 * (sent - observed)
            previous = sent
        lag = next(k for k in range(40) if states[5 + k] >= 32.4)
        summary[str(cap)] = dict(
            clip_fraction=clips / len(targets),
            max_sent_step_deg=max(steps),
            simulated_mae_deg=fmean(errors),
            simulated_first_t90_ms=lag * 1000 / 30,
        )
    return rows, summary


def wrist(limits):
    traces = {
        "forward": [4050, 4060, 4095, 0, 1],
        "reverse": [45, 35, 0, 4095, 4094],
        "jitter": [42, 20, 4095, 0, 4094, 2],
        "half_turn": [2048, 2047, 4095],
        "half_turn_interior": [1000, 3048],
        "slow": [2010 + 2 * i for i in range(80)],
    }
    rows = []
    for name, trace in traces.items():
        rig = Bench(trace[0])
        session = Session(rig, limits, clock=rig.clock)
        for index, tick in enumerate(trace):
            rig.request[4] = wrist_deg(tick)
            try:
                row = session.step()
                sent = round(rig.commands[-1][4] * 4095 / 360 + 2047.5)
                if sent != row["goal_wrist_tick"]:
                    raise AssertionError("tick differs from driver input")
                reason = ""
            except Stop as exc:
                reason, sent = str(exc), None
            rows.append(
                dict(
                    case=name,
                    frame=index,
                    unguarded_requested_tick=tick,
                    driver_goal_tick=sent,
                    blocked_reason=reason,
                )
            )
        session.close()
    return rows


def compare(limits, output=None):
    rows, metrics = elbow()
    ticks = wrist(limits)
    report = {
        "source": "synthetic only",
        "elbow_relative_deg": metrics,
        "wrist_samples": len(ticks),
        "blocked": sum(r["driver_goal_tick"] is None for r in ticks),
    }
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        for name, series in (("elbow", rows), ("wrist", ticks)):
            with (output / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(series[0]))
                writer.writeheader()
                writer.writerows(series)
        with (output / "summary.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report
