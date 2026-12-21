"""Local episode journal, synchronization checks and offline playback. No device imports."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp

from .schema import IMAGE_KEY, JOINTS, UNITS

MANIFEST = "recording.json"
DIAGNOSTICS = "frames.jsonl"
RGB = "frames.rgb"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def _manifest(fps, width, height, task, source):
    if any(type(n) is not int or n <= 0 for n in (fps, width, height)):
        raise ValueError("positive integer fps, width and height required")
    if source not in ("leader", "mock") or not isinstance(task, str) or not task.strip():
        raise ValueError("source must be leader or mock, and task must be non-empty")
    return dict(
        format="so101-stage-v1",
        source=source,
        task=task,
        fps=fps,
        width=width,
        height=height,
        units=list(UNITS),
        joints=list(JOINTS),
        image_key=IMAGE_KEY,
        color="RGB",
        action_semantics="sent_target",
    )


def _size(meta):
    return meta["width"] * meta["height"] * 3


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _vector(values, previous=None, *, check_percent=True):
    if not isinstance(values, list) or len(values) != 6 or not all(map(_number, values)):
        raise ValueError("expected six finite joint values")
    if check_percent and not 0 <= values[5] <= 100:
        raise ValueError("gripper outside percent range")
    if previous is not None:
        for i, (a, b) in enumerate(zip(values, previous, strict=True)):
            if abs(a - b) > (50 if i == 5 else 45):
                raise ValueError(f"abrupt jump on channel {i}")


def _validate(row, prev, fps, *, live=False):
    if row["sent"] is not True or row.get("status", "verified") != "verified":
        raise ValueError("unsent actions cannot be training labels")
    if live and (
        row.get("status") != "verified"
        or "send_start_ns" not in row
        or row.get("requested") != row.get("action")
    ):
        raise ValueError("leader recording requires a verified command and matching readback")
    for key in ("raw", "state", "action"):
        _vector(row[key], prev[key] if prev and key != "raw" else None)
    for key in ("frame_number", "image_ns", "state_ns", "send_ns"):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError(f"invalid {key}")
        if prev and row[key] <= prev[key]:
            raise ValueError(f"duplicate or reversed {key}")
    age = row["send_ns"] - row["image_ns"]
    skew = abs(row["state_ns"] - row["image_ns"])
    if not row["image_ns"] <= row["state_ns"] <= row["send_ns"] or max(age, skew) * fps > 3e9:
        raise ValueError("stale or mispaired frame")
    if "send_start_ns" in row:
        start = row["send_start_ns"]
        if (
            type(start) is not int
            or not max(row["state_ns"], row["image_ns"]) <= start <= row["send_ns"]
        ):
            raise ValueError("send start outside the acquisition interval")
    domain, ts = row["clock_domain"], row["device_ms"]
    if domain is not None and (not isinstance(domain, str) or not domain):
        raise ValueError("invalid clock domain")
    if prev and (prev["clock_domain"] != domain or (prev["device_ms"] is None) != (ts is None)):
        raise ValueError("camera clock domain changed during episode")
    if ts is not None and (
        not _number(ts) or (prev and prev["device_ms"] is not None and ts <= prev["device_ms"])
    ):
        raise ValueError("invalid or reversed device time")


class Metrics:
    """Aggregate host timing per sample, resetting adjacency at episode boundaries."""

    def __init__(self):
        self.skew = []
        self.age = []
        self.missing = self.clipped = 0

    def update(self, row, prev):
        self.age.append((row["send_ns"] - row["image_ns"]) / 1e6)
        self.skew.append(abs(row["state_ns"] - row["image_ns"]) / 1e6)
        self.clipped += row["raw"] != row["action"]
        if prev:
            self.missing += row["frame_number"] - prev["frame_number"] - 1

    def summary(self):
        def stats(values):
            if not values:
                return None
            values = sorted(values)
            return {f"p{p}": values[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 100)}

        return dict(
            sync="host_monotonic",
            frame_age_ms=stats(self.age),
            pair_skew_ms=stats(self.skew),
            skipped_camera_numbers=self.missing,
            changed_targets=self.clipped,
        )


def _rows(path, meta, index, metrics):
    prev = None
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream):
            row = json.loads(line)
            if (row["episode_index"], row["frame_index"], row["task"]) != (index, n, meta["task"]):
                raise ValueError(f"wrong episode, frame or task at {index}/{n}")
            _validate(row, prev, meta["fps"], live=meta["source"] == "leader")
            metrics.update(row, prev)
            yield row
            prev = row
    if prev is None:
        raise ValueError("empty episode")


def _frames(path, meta, index, metrics, *, decode=True):
    commit = _read(path / "commit.json")
    diag = path / DIAGNOSTICS
    if commit["recording"] != meta or commit["sha256"] != hashlib.sha256(diag.read_bytes()).hexdigest():
        raise ValueError(f"recording or diagnostic mismatch: {index}")
    size = _size(meta)
    if (path / RGB).stat().st_size != commit["frames"] * size:
        raise ValueError(f"truncated or extra RGB data: {index}")
    with (path / RGB).open("rb") as f:
        for n, row in enumerate(_rows(diag, meta, index, metrics), 1):
            rgb = f.read(size) if decode else None
            if decode and hashlib.sha256(rgb).hexdigest() != row["rgb_sha256"]:
                raise ValueError(f"RGB mismatch at {index}/{n - 1}")
            yield row, rgb
    if n != commit["frames"]:
        raise ValueError(f"inconsistent frame count: {index}")


class Store:
    """A single-source, single-task journal. Only published episode directories count."""

    def __init__(self, root: Path, *, fps: int, width: int, height: int, task: str, source: str):
        self.root = Path(root)
        self.meta = _manifest(fps, width, height, task, source)
        self.root.mkdir(parents=True, exist_ok=True)
        manifest = self.root / MANIFEST
        if (self.root / "meta").exists():
            raise ValueError("cannot append to a LeRobot export")
        if manifest.exists():
            if _read(manifest) != self.meta:
                raise ValueError(
                    "incompatible recording source, task, schema, units or action semantics"
                )
        elif any(self.root.iterdir()):
            raise ValueError("refusing to initialize a non-empty directory")
        else:
            _write(manifest, self.meta)

    @classmethod
    def open(cls, root):
        meta = _read(Path(root) / MANIFEST)
        return cls(root, **{key: meta[key] for key in ("fps", "width", "height", "task", "source")})

    def _paths(self):
        paths = sorted(self.root.glob("episode-*"))
        if any(p.name != f"episode-{i:06}" or p.is_symlink() for i, p in enumerate(paths)):
            raise ValueError("invalid or missing episode directory")
        return paths

    def frames(self, index, metrics=None):
        return _frames(self.root / f"episode-{index:06}", self.meta, index, metrics or Metrics())

    def check(self, *, decode=True):
        metrics = Metrics()
        paths = self._paths()
        total = sum(
            1 for i, p in enumerate(paths) for _ in _frames(p, self.meta, i, metrics, decode=decode)
        )
        return dict(
            episodes=len(paths),
            frames=total,
            pending=len(list(self.root.glob(".pending-*"))),
            source=self.meta["source"],
            **metrics.summary(),
        )

    def count(self):
        # Verify all commit markers, labels and RGB sizes. Full byte-level scans are
        # explicit in check() and export, not repeated before every sensor session.
        return self.check(decode=False)["episodes"]

    def remaining(self, total=None, add=None):
        if (total is None) == (add is None):
            raise ValueError("specify exactly one of total or add")
        n = total if total is not None else add
        if type(n) is not int or n < 0:
            raise ValueError("non-negative episode count required")
        present = self.count()
        return max(0, total - present) if total is not None else add

    def begin(self):
        return Episode(self, len(self._paths()))


class Episode:
    """One private draft. Publishing is a same-directory rename, never an append to prior data."""

    def __init__(self, store, index):
        self.store = store
        self.index = index
        self.path = Path(mkdtemp(prefix=".pending-", dir=store.root))
        self.images = (self.path / RGB).open("xb")
        self.rows = (self.path / DIAGNOSTICS).open("x", encoding="utf-8")
        self.n = 0
        self.prev = None
        self.published = self.invalid = False

    def append(self, rgb: bytes, row: dict):
        if self.invalid or self.images.closed:
            raise ValueError("closed or failed episode")
        self.invalid = True  # Any exception below taints this draft.
        if not isinstance(rgb, bytes) or len(rgb) != _size(self.store.meta):
            raise ValueError("RGB size mismatch")
        _validate(row, self.prev, self.store.meta["fps"], live=self.store.meta["source"] == "leader")
        record = dict(
            row,
            episode_index=self.index,
            frame_index=self.n,
            task=self.store.meta["task"],
            rgb_sha256=hashlib.sha256(rgb).hexdigest(),
        )
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        self.images.write(rgb)
        self.rows.write(line + "\n")
        self.prev = json.loads(line)
        self.n += 1
        self.invalid = False

    def save(self):
        if self.invalid or self.images.closed or not self.n:
            raise ValueError("cannot save an empty, closed or failed episode")
        for stream in (self.images, self.rows):
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
        digest = hashlib.sha256((self.path / DIAGNOSTICS).read_bytes()).hexdigest()
        _write(self.path / "commit.json", dict(frames=self.n, recording=self.store.meta, sha256=digest))
        target = self.store.root / f"episode-{self.index:06}"
        if target.exists():
            raise FileExistsError(target)
        self.path.rename(target)
        self.published = True
        return target

    def discard(self):
        if self.published:
            raise ValueError("published episodes are immutable")
        self.images.close()
        self.rows.close()
        for name in (RGB, DIAGNOSTICS, "commit.json"):
            (self.path / name).unlink(missing_ok=True)
        self.path.rmdir()


def make_fixture(root: Path, episodes=3, frames=5):
    """Create a tiny marked fixture only in a new directory. No device access."""
    Path(root).mkdir(exist_ok=False, parents=True)
    store = Store(
        root, fps=30, width=64, height=64, task="Synthetic dual drawer (offline only)", source="mock"
    )
    for i in range(episodes):
        ep = store.begin()
        for j in range(frames):
            t = 1_000_000_000 + j * 1_000_000_000 // 30
            rgb = bytes((10 + (31 * i) % 240, (j * 25) % 255, 171)) * (64 * 64)
            state = [i, 0.0, j, 1.0, -2.0, 30.0]
            ep.append(
                rgb,
                dict(
                    frame_number=j + 10,
                    image_ns=t,
                    state_ns=t + 500_000,
                    send_ns=t + 2_000_000,
                    device_ms=j * 1000 / 30,
                    clock_domain="synthetic",
                    sent=True,
                    state=state,
                    raw=[i, 0, j + 18, 1, -2, 30],
                    action=[i, 0, j + 3, 1, -2, 30],
                ),
            )
        ep.save()
    return store


def export_lerobot(root: Path, output: Path, *, video=False):
    from .data_lerobot import convert

    return convert(Store.open(root), Path(output), video)


def check(root):
    if (Path(root) / "meta/info.json").is_file():
        from .data_lerobot import inspect_dataset

        return inspect_dataset(Path(root))
    return Store.open(root).check()


def replay(root, index, out=None, show=False):
    """Walk decoded frames in order. Optional PPM sequence and/or desktop playback."""
    if index < 0:
        raise ValueError("invalid episode index")
    if (root / "meta/info.json").is_file():
        from .data_lerobot import playback

        fps, width, height, frames = playback(root, index)
    else:
        store = Store.open(root)
        fps, width, height = (store.meta[k] for k in ("fps", "width", "height"))
        frames = store.frames(index)
    if out:
        out.mkdir(parents=True, exist_ok=False)
    if show:
        import tkinter as tk
        import time

        window = tk.Tk()
        label = tk.Label(window, compound="top")
        label.pack()
    header = f"P6\n{width} {height}\n255\n".encode()
    n = 0
    for row, rgb in frames:
        if out:
            with (out / f"{n:06}.ppm").open("xb") as f:
                f.write(header + rgb)
        if show:
            image = tk.PhotoImage(data=header + rgb, format="PPM")
            label.configure(
                image=image, text=f"{index}/{n}   state {row['state']}   action {row['action']}"
            )
            window.update()
            time.sleep(1 / fps)
        n += 1
    if show:
        window.destroy()
    return dict(episode=index, frames=n, fps=fps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("check", "replay", "export"):
        p = subs.add_parser(cmd)
        p.add_argument("root", type=Path)
        if cmd == "export":
            p.add_argument("output", type=Path)
            p.add_argument("--video", action="store_true")
        if cmd == "replay":
            p.add_argument("episode", type=int)
            p.add_argument("--out", type=Path)
            p.add_argument("--show", action="store_true")
    a = parser.parse_args(argv)
    if a.cmd == "export":
        result = export_lerobot(a.root, a.output, video=a.video)
    elif a.cmd == "check":
        result = check(a.root)
    else:
        result = replay(a.root, a.episode, a.out, a.show)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
