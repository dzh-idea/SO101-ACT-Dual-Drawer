"""Offline-only adapter for LeRobot 0.5.1. No writes to source datasets."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from dataclasses import dataclass
from importlib.metadata import version

from .data import DIAGNOSTICS, MANIFEST, Metrics, _manifest, _read, _rows, _vector, _write
from .schema import IMAGE_KEY, JOINTS

STATE = "observation.state"
ACTION = "action"


@dataclass(frozen=True)
class GripperScale:
    """An explicit, read-only interpretation of an external recording's last column."""

    unit: str
    closed: int | None = None
    opened: int | None = None

    def __post_init__(self):
        if self.unit == "ticks":
            if (
                not all(type(c) is int and 0 <= c <= 4095 for c in (self.closed, self.opened))
                or abs(self.opened - self.closed) < 100
            ):
                raise ValueError("ticks require two calibrated endpoints at least 100 counts apart")
        elif self.unit not in ("fraction", "percent") or (self.closed, self.opened) != (None, None):
            raise ValueError("use percent, fraction or ticks with calibrated endpoints")

    def percent(self, value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("invalid gripper value")
        if self.unit == "ticks":
            if not float(value).is_integer():
                raise ValueError("expected integer gripper ticks")
            result = 100 * (value - self.closed) / (self.opened - self.closed)
        else:
            result = value * 100 if self.unit == "fraction" else value
        if not 0 <= result <= 100:
            raise ValueError("gripper outside specified input range")
        return result


def _library():
    if version("lerobot") != "0.5.1":
        raise RuntimeError("expected lerobot==0.5.1")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # Imports may already be cached by callers. Refuse network fallback in
    # LeRobotDatasetMetadata / DatasetReader even when a local tree is damaged.
    from huggingface_hub import constants

    constants.HF_HUB_OFFLINE = True
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset


def _open(root):
    info = _read(root / "meta/info.json")
    if info["codebase_version"] != "v3.0":
        raise ValueError("need a complete v3.0 copy; do not convert the original in place")
    if not (root / "meta/tasks.parquet").is_file() or not all(
        any((root / path).glob("*/*.parquet")) for path in ("meta/episodes", "data")
    ):
        raise ValueError("incomplete local dataset")

    class LocalOnly(_library()):
        def _download(self, *args, **kwargs):
            raise ValueError("missing local episodes or video files")

    dataset = LocalOnly("local/dual_drawer", root=root, revision="offline", video_backend="pyav")
    if (
        not dataset.meta.camera_keys
        or len(dataset.meta.episodes) != dataset.meta.total_episodes
        or len(dataset.hf_dataset) != dataset.meta.total_frames
        or not len(dataset)
    ):
        raise ValueError("missing view or mismatched v3 counts")
    return dataset


def convert(store, output, video):
    import numpy as np

    episodes = store.count()
    if episodes == 0:
        raise ValueError("nothing to export")
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(store.root.resolve()):
        raise ValueError("keep exports outside the capture journal")
    meta = store.meta
    shape = (meta["height"], meta["width"], 3)
    if video and any(n % 2 for n in shape[:2]):
        raise ValueError("H.264 export requires even dimensions")
    # v0.5.1 concatenates clips with a locale-encoded ffconcat list and
    # single-quoted, unescaped absolute paths. For ambiguous paths start a
    # new shard per episode via the official writer, within this new export.
    path = str(output.resolve())
    separate_clips = video and (not path.isascii() or any(c in path for c in "'\r\n"))
    names = [f"{joint}.pos" for joint in JOINTS]
    features = {key: {"dtype": "float32", "shape": (6,), "names": names} for key in (STATE, ACTION)}
    features[IMAGE_KEY] = {
        "dtype": "video" if video else "image",
        "shape": shape,
        "names": ["height", "width", "channels"],
    }
    dataset = _library().create(
        "local/dual_drawer",
        fps=meta["fps"],
        root=output,
        robot_type="so101_follower",
        features=features,
        use_videos=video,
        vcodec="h264",
        video_backend="pyav",
    )
    diag = output / "diagnostics"
    try:
        diag.mkdir()
        for i in range(episodes):
            if i and separate_clips:
                dataset.finalize()
                dataset = _library().resume(
                    "local/dual_drawer",
                    root=output,
                    revision="offline",
                    vcodec="h264",
                    video_backend="pyav",
                )
            for row, rgb in store.frames(i):
                dataset.add_frame(
                    {
                        STATE: np.asarray(row["state"], dtype=np.float32),
                        ACTION: np.asarray(row["action"], dtype=np.float32),
                        IMAGE_KEY: np.frombuffer(rgb, dtype=np.uint8).reshape(shape),
                        "task": row["task"],
                    }
                )
            dataset.save_episode(parallel_encoding=False)
            source = store.root / f"episode-{i:06}"
            shutil.copyfile(source / DIAGNOSTICS, diag / f"{i:06}.jsonl")
            shutil.copyfile(source / "commit.json", diag / f"{i:06}.json")
    finally:
        dataset.finalize()
    # Trainable only after decoding and verifying every row. Interrupted outputs
    # have no recording.json and cannot pass the ACT data contract.
    result = inspect_dataset(output, recording=meta)
    _write(output / MANIFEST, meta)
    return result


def _shape(feature):
    shape = tuple(feature["shape"])
    if feature["names"][-1] in ("channels", "channel"):
        return (shape[2], shape[0], shape[1])
    return shape


def _decode(item, ds):
    """Force LeRobot to decode all views; return first RGB for replay or auditing."""
    import numpy as np

    rgb = None
    for key in ds.meta.camera_keys:
        arr = item[key].numpy()
        if (
            arr.shape != _shape(ds.features[key])
            or arr.shape[0] != 3
            or not np.isfinite(arr).all()
            or arr.min() < 0
            or arr.max() > 1
        ):
            raise ValueError(f"invalid image {key} at {item['index']}")
        if rgb is None:
            rgb = np.rint(arr.transpose(1, 2, 0) * 255).astype(np.uint8).tobytes()
    return rgb


def _episode(ds, i):
    ep = ds.meta.episodes[i]
    start, stop = ep["dataset_from_index"], ep["dataset_to_index"]
    if ep["episode_index"] != i or stop - start != ep["length"] or not 0 <= start < stop <= len(ds):
        raise ValueError(f"bad episode interval {i}")
    for j, index in enumerate(range(start, stop)):
        item = ds[index]
        if (item["index"].item(), item["episode_index"].item(), item["frame_index"].item()) != (
            index,
            i,
            j,
        ):
            raise ValueError(f"frame index mismatch at {i}/{j}")
        if not math.isclose(item["timestamp"].item(), j / ds.meta.fps, abs_tol=1e-4):
            raise ValueError(f"bad nominal timestamp at {i}/{j}")
        if not item["task"].strip() or item["task"] not in ep["tasks"]:
            raise ValueError(f"bad task at {i}/{j}")
        yield (
            dict(state=item[STATE].tolist(), action=item[ACTION].tolist(), task=item["task"]),
            _decode(item, ds),
        )


def _diagnostics(root, recording, metrics, i):
    path = root / "diagnostics" / f"{i:06}.jsonl"
    commit = _read(path.with_suffix(".json"))
    if (
        commit["recording"] != recording
        or hashlib.sha256(path.read_bytes()).hexdigest() != commit["sha256"]
    ):
        raise ValueError(f"bad diagnostic digest at episode {i}")
    count = 0
    for row in _rows(path, recording, i, metrics):
        count += 1
        yield row
    if type(commit.get("frames")) is not int or count != commit["frames"]:
        raise ValueError(f"diagnostic frame count mismatch at episode {i}")


def _video_index(ds):
    """Detect swapped clips even when the replacement has identical shape, timing and length."""
    files, intervals = {}, []
    for index, ep in enumerate(ds.meta.episodes):
        for key in ds.meta.video_keys:
            path = ds.meta.get_video_file_path(index, key)
            if path.as_posix() not in files:
                with (ds.root / path).open("rb") as stream:
                    files[path.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
            intervals.append(
                [
                    index,
                    key,
                    path.as_posix(),
                    ep[f"videos/{key}/from_timestamp"],
                    ep[f"videos/{key}/to_timestamp"],
                ]
            )
    return dict(files=files, intervals=intervals)


def inspect_dataset(root, *, recording=None, gripper=None):
    import numpy as np

    ds = _open(root)
    converting = recording is not None
    if recording is None and (root / MANIFEST).exists():
        recording = _read(root / MANIFEST)
    if recording is None and (root / "diagnostics").exists():
        raise ValueError("incomplete export; recording.json not committed")
    if gripper and recording:
        raise ValueError("cannot override gripper units in a project recording")
    named = all(ds.features[k].get("names") == [j + ".pos" for j in JOINTS] for k in (STATE, ACTION))
    if gripper and not named:
        raise ValueError("confirm SO-101 joint order and gripper.pos in both features")
    if recording is not None:
        meta = _manifest(
            binding=recording.get("binding"),
            **{k: recording[k] for k in ("fps", "width", "height", "task", "source")},
        )
        if (
            recording != meta
            or ds.meta.fps != meta["fps"]
            or list(ds.meta.camera_keys) != [IMAGE_KEY]
            or _shape(ds.features[IMAGE_KEY]) != (3, meta["height"], meta["width"])
            or not named
        ):
            raise ValueError("inconsistent dataset contract")
        if ds.meta.video_keys:
            index_file = root / "diagnostics" / "video_index.json"
            video_index = _video_index(ds)
            if converting:
                _write(index_file, video_index)
            elif _read(index_file) != video_index:
                raise ValueError("video file content or episode interval mismatch")
    metrics = Metrics()
    ranges = {}
    count = 0
    video_end = {}
    for i in range(ds.meta.total_episodes):
        ep = ds.meta.episodes[i]
        if ep["dataset_from_index"] != count:
            raise ValueError(f"non-contiguous episodes at {i}")
        for key in ds.meta.video_keys:
            path = ds.meta.get_video_file_path(i, key)
            start = ep[f"videos/{key}/from_timestamp"]
            stop = ep[f"videos/{key}/to_timestamp"]
            if not math.isclose(
                start, video_end.get(path, 0), abs_tol=0.25 / ds.meta.fps
            ) or not math.isclose(stop - start, ep["length"] / ds.meta.fps, abs_tol=0.25 / ds.meta.fps):
                raise ValueError(f"misaligned video interval at {i} for {key}")
            video_end[path] = stop
        prev = None
        rows = _diagnostics(root, recording, metrics, i) if recording else [None] * ep["length"]
        for j, ((actual, rgb), diag) in enumerate(zip(_episode(ds, i), rows, strict=True)):
            for k in ("state", "action"):
                # Unknown source units cannot support degree or percentage-point jump tests.
                _vector(
                    actual[k], prev[k] if recording and prev else None, check_percent=bool(recording)
                )
                if gripper:
                    pct = gripper.percent(actual[k][-1])
                    low, high = ranges.get(k, (pct, pct))
                    ranges[k] = [min(low, pct), max(high, pct)]
                if diag and not np.array_equal(actual[k], np.asarray(diag[k], dtype=np.float32)):
                    raise ValueError(f"{k} disagrees with diagnostics at {i}/{j}")
            if diag and diag["task"] != actual["task"]:
                raise ValueError(f"task mismatch at {i}/{j}")
            if diag and not ds.meta.video_keys and hashlib.sha256(rgb).hexdigest() != diag["rgb_sha256"]:
                raise ValueError(f"image mismatch at {i}/{j}")
            prev = actual
            count += 1
    return dict(
        episodes=ds.meta.total_episodes,
        frames=count,
        video_keys=list(ds.meta.video_keys),
        action_semantics=recording["action_semantics"] if recording else "unknown",
        source=recording["source"] if recording else "unverified",
        **(dict(gripper_input=gripper.unit, gripper_percent_range=ranges) if gripper else {}),
        **(metrics.summary() if recording else dict(sync="unassessable_without_host_timestamps")),
    )


def playback(root, index):
    ds = _open(root)
    if not 0 <= index < ds.meta.total_episodes:
        raise IndexError(index)
    _, h, w = _shape(ds.features[ds.meta.camera_keys[0]])
    return ds.meta.fps, w, h, _episode(ds, index)
