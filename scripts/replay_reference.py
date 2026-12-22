"""Evaluate a public two-view ACT checkpoint on its own single-drawer recording.

This deliberately separate program understands one pinned LeRobot v2.1 sample.
It neither builds a project deployment manifest nor imports any robot adapters.
"""

import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
from urllib.request import urlopen

MODEL = "aiden-li/so101-act-close-upper-drawer"
DATA = "aiden-li/so101-close-upper-drawer"
MODEL_REV = "10b4ce7256e3aa473d6051316bdf92fa4d65c493"
DATA_REV = "1e26613e218060ea87bd0a0639ca01d23fe3d818"
VIEWS = ("observation.images.top", "observation.images.ego")
VIDEO = "videos/chunk-000/{}/episode_000000.mp4"
TABLE = "data/chunk-000/episode_000000.parquet"
STATE = "observation.state"
# SHA-256 values for the original bytes at the two public revisions.
FILES = {
    "config.json": (1715, "0f05edcac5c60aa83497a962850fdafb2457547ac9e595e9143dac4af09c6b0f"),
    "meta/info.json": (3351, "68e10334a534e8a92c23335324776c4d8aa617a9c0839976c9879c888fec5f81"),
    TABLE: (17282, "15ca6757ac9394989992e4c9789d89a6540e52993cca34dc502d0aca4aa44500"),
    VIDEO.format(VIEWS[0]): (
        7905766,
        "3cf81882d24874effede88274bbde7ecb974ca0c5cc9c54162508df355457c4d",
    ),
    VIDEO.format(VIEWS[1]): (
        1293164,
        "77876b9916588e09546ecf2043a8a7e1ad793da582d7de97d7c24a62e8e12b55",
    ),
    "model.safetensors": (206701064, "3245499af1c8535ca817d0869b59cc1ef8565d81d4575c1b7cd5ceda214117e3"),
}


def verify(root, *, fetch=False):
    for name, (size, digest) in FILES.items():
        path = root / name
        if fetch and not path.exists():
            source, rev = (MODEL, MODEL_REV) if "/" not in name else ("datasets/" + DATA, DATA_REV)
            url = f"https://huggingface.co/{source}/resolve/{rev}/{name}"
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Fetching {name}", file=sys.stderr)
            with urlopen(url, timeout=300) as response, path.open("xb") as out:
                remaining = size
                while block := response.read(1024 * 1024):
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError(f"Unexpected download size for {name}")
                    out.write(block)
        with path.open("rb") as stream:
            if (
                path.stat().st_size != size
                or hashlib.file_digest(stream, "sha256").hexdigest() != digest
            ):
                raise ValueError(f"Size or SHA-256 mismatch for {name}. Use a clean download directory.")


def load_policy(root):
    """Move only the old normalization buffers out of a strictly checked ACT state dict."""
    import draccus
    import torch
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from safetensors.torch import load_file

    raw = json.loads((root / "config.json").read_bytes())
    if raw.pop("type") != "act" or set(raw["normalization_mapping"].values()) != {"MEAN_STD"}:
        raise ValueError("Unexpected ACT configuration")
    raw.update(device="cpu", pretrained_backbone_weights=None, push_to_hub=False)
    cfg = draccus.decode(ACTConfig, raw)
    if tuple(cfg.image_features) != VIEWS:
        raise ValueError("Unexpected view order")
    params = load_file(root / "model.safetensors", device="cpu")
    stats = {}
    for feature in (STATE, *VIEWS, "action"):
        prefix = "normalize_targets" if feature == "action" else "normalize_inputs"
        for key in ("mean", "std"):
            value = params.pop(f"{prefix}.buffer_{feature.replace('.', '_')}.{key}")
            expected = (3, 1, 1) if feature in VIEWS else (6,)
            if (
                value.shape != expected
                or not value.isfinite().all()
                or (key == "std" and (value <= 0).any())
            ):
                raise ValueError(f"Invalid normalization statistics for {feature}")
            if feature == "action" and not torch.equal(
                value, params.pop("unnormalize_outputs.buffer_action." + key)
            ):
                raise ValueError("Action normalization mismatch")
            stats[feature, key] = value
    policy = ACTPolicy(cfg)
    policy.load_state_dict(params, strict=True)
    policy.eval()
    policy.reset()
    return policy, stats


def predict(root):
    import av
    import pyarrow.parquet as pq
    import torch

    policy, stats = load_policy(root)
    info = json.loads((root / "meta/info.json").read_bytes())
    fps = info["fps"]
    records = pq.read_table(root / TABLE).to_pylist()
    if not records or info["codebase_version"] != "v2.1":
        raise ValueError("Expected a v2.1 recording")
    if any(info["features"][key]["names"][-1] != "gripper.pos" for key in (STATE, "action")):
        raise ValueError("Unexpected source gripper channel")
    with ExitStack() as stack, torch.inference_mode():
        sources = [stack.enter_context(av.open(str(root / VIDEO.format(view)))) for view in VIEWS]
        streams = [source.decode(video=0) for source in sources]
        for i, (row, *images) in enumerate(zip(records, *streams, strict=True)):
            if (row["episode_index"], row["frame_index"]) != (0, i) or abs(
                row["timestamp"] - i / fps
            ) > 1e-5:
                raise ValueError("Bad frame index or timestamp")
            batch = {STATE: torch.tensor(row[STATE], dtype=torch.float32)}
            for key, frame in zip(VIEWS, images, strict=True):
                if frame.pts is None or abs(float(frame.pts * frame.time_base) - i / fps) > 1e-5:
                    raise ValueError("Frame timestamps disagree")
                batch[key] = (
                    torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1).float() / 255
                )
            for key, value in batch.items():
                if (
                    tuple(value.shape) != policy.config.input_features[key].shape
                    or not value.isfinite().all()
                ):
                    raise ValueError(f"Invalid {key}")
                scaled = (value - stats[key, "mean"]) / (stats[key, "std"] + 1e-8)
                batch[key] = scaled.unsqueeze(0)
            action = policy.select_action(batch) * stats["action", "std"] + stats["action", "mean"]
            if action.shape != (1, 6) or not action.isfinite().all():
                raise ValueError("Invalid ACT action")
            yield dict(frame=i, seconds=i / fps, prediction=action[0].tolist(), recorded=row["action"])


def replay(root, trace):
    if version("lerobot") != "0.5.1":
        raise RuntimeError("Use LeRobot 0.5.1")
    import torch

    torch.set_num_threads(min(2, torch.get_num_threads()))
    errors = [0.0] * 6
    gripper, labels = [], []
    trace.parent.mkdir(parents=True, exist_ok=True)
    with trace.open("x", encoding="utf-8") as out:
        for count, row in enumerate(predict(root), 1):
            if len(row["recorded"]) != 6 or not all(map(math.isfinite, row["recorded"])):
                raise ValueError("Invalid source action label")
            gripper.append(row["prediction"][-1])
            labels.append(row["recorded"][-1])
            print(json.dumps(row, allow_nan=False), file=out)
            for j, (a, b) in enumerate(zip(row["prediction"], row["recorded"], strict=True)):
                errors[j] += (a - b) ** 2
    return dict(
        model=MODEL,
        model_revision=MODEL_REV,
        dataset=DATA,
        dataset_revision=DATA_REV,
        episode=0,
        frames=count,
        views=list(VIEWS),
        comparison="third-party single-drawer training data replay",
        units="source action coordinates",
        rmse=[math.sqrt(e / count) for e in errors],
        gripper_diagnostic=dict(
            recorded_range=[min(labels), max(labels)],
            predicted_range=[min(gripper), max(gripper)],
            outside_numeric_interval_0_100=sum(not 0 <= value <= 100 for value in gripper),
            units_verified=False,
        ),
        robot_commands=0,
        task_success=None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local directory for the two public resources")
    parser.add_argument("--fetch", action="store_true", help="Download missing files once, then exit")
    parser.add_argument("--trace", type=Path, help="New output file for offline predictions")
    args = parser.parse_args()
    if args.fetch == (args.trace is not None):
        parser.error("Choose --fetch or --trace PATH")
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled"
    )
    verify(args.root, fetch=args.fetch)
    if args.fetch:
        print("Verified all public reference files.")
    else:
        print(json.dumps(replay(args.root, args.trace), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
