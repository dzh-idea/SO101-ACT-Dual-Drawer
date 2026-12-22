"""Local LeRobot ACT training, checkpoint loading and observation-only inference."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from .act_contract import (
    ACTION,
    STATE,
    VERSION,
    Plan,
    data_version,
    digest,
    read_dataset,
    read_json,
    timing_version,
    validate_contract,
)
from .schema import IMAGE_KEY, JOINTS, UNITS, capture_time, missing_slots


def _runtime(device):
    # Before importing Hugging Face, including via LeRobot.
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled"
    )
    if version("lerobot") != VERSION:
        raise RuntimeError(f"Expected lerobot=={VERSION}")
    from huggingface_hub import constants
    import torch

    constants.HF_HUB_OFFLINE = True
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError(f"Requested device unavailable: {device}")
    return torch


def _dataset(root, episodes, chunk_size, fps):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(
        repo_id="local/dual_drawer",
        root=root,
        episodes=episodes,
        revision="offline",
        delta_timestamps={ACTION: [i / fps for i in range(chunk_size)]},
        video_backend="pyav",
    )


def _fit_stats(loader, split, task):
    """Count each decoded training frame once, ignoring the rest of its action window."""
    import torch

    sums, squares, count, seen = {}, {}, 0, set()
    for batch in loader:
        seen.update(batch["episode_index"].tolist())
        if not seen.issubset(split) or set(batch["task"]) != {task}:
            raise ValueError("Unexpected episode or task in training loader")
        count += batch[STATE].shape[0]
        for key in (STATE, ACTION, IMAGE_KEY):
            x = batch[key]
            if key == ACTION:
                x = x[:, 0, :]
            if not torch.isfinite(x).all():
                raise ValueError(f"Non-finite training data: {key}")
            if key == IMAGE_KEY:
                if x.min() < 0 or x.max() > 1:
                    raise ValueError("Expected RGB values in [0,1]")
                # Reduce each frame before accumulating in float64.
                values = x.mean((2, 3), keepdim=True)
                sq_values = x.square().mean((2, 3), keepdim=True)
            else:
                values = x.double()
                sq_values = values.square()
            sums[key] = sums.get(key, 0) + values.double().sum(0)
            squares[key] = squares.get(key, 0) + sq_values.double().sum(0)

    if not count or seen != set(split):
        raise ValueError("Incomplete training split")
    stats = {}
    for key, total in sums.items():
        mean = total / count
        std = (squares[key] / count - mean.square()).clamp_min(0).sqrt()
        stats[key] = {"mean": mean.float(), "std": std.clamp_min(1e-6).float()}
    return stats


def _features(recording):
    from lerobot.configs.types import FeatureType, PolicyFeature

    inputs = {
        STATE: PolicyFeature(FeatureType.STATE, (len(JOINTS),)),
        IMAGE_KEY: PolicyFeature(FeatureType.VISUAL, (3, recording["height"], recording["width"])),
    }
    return inputs, {ACTION: PolicyFeature(FeatureType.ACTION, (len(JOINTS),))}


def _configuration(plan, recording, device):
    from lerobot.policies.act.configuration_act import ACTConfig

    inputs, outputs = _features(recording)
    small = (
        dict(
            dim_model=32,
            n_heads=4,
            dim_feedforward=64,
            n_encoder_layers=1,
            n_vae_encoder_layers=1,
            latent_dim=8,
        )
        if plan.tiny
        else {}
    )
    return ACTConfig(
        device=device,
        push_to_hub=False,
        pretrained_backbone_weights=None,
        input_features=inputs,
        output_features=outputs,
        chunk_size=plan.chunk_size,
        n_action_steps=plan.n_action_steps,
        temporal_ensemble_coeff=plan.temporal_ensemble_coeff,
        optimizer_lr=plan.learning_rate,
        optimizer_lr_backbone=plan.learning_rate,
        **small,
    )


def _create(plan, recording, stats):
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors

    cfg = _configuration(plan, recording, plan.device)
    policy = ACTPolicy(cfg).to(plan.device)
    return policy, *make_act_pre_post_processors(cfg, dataset_stats=stats)


def _processors(directory, cfg):
    """Accept only the pair of local ACT pipelines used by this project."""
    import torch
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.converters import (
        batch_to_transition,
        policy_action_to_transition,
        transition_to_batch,
        transition_to_policy_action,
    )

    def load(name, expected, converters, device):
        filename = f"policy_{name}.json"
        steps = read_json(directory / filename)["steps"]
        if [s.get("registry_name") for s in steps] != expected:
            raise ValueError(f"Unexpected {name} pipeline")
        for entry in steps:
            if "state_file" in entry:
                f = entry["state_file"]
                if Path(f).name != f or not (directory / f).is_file():
                    raise ValueError("Missing or non-local processor state")
        return PolicyProcessorPipeline.from_pretrained(
            directory,
            config_filename=filename,
            local_files_only=True,
            overrides={"device_processor": {"device": device}},
            to_transition=converters[0],
            to_output=converters[1],
        )

    pre = load(
        "preprocessor",
        [
            "rename_observations_processor",
            "to_batch_processor",
            "device_processor",
            "normalizer_processor",
        ],
        (batch_to_transition, transition_to_batch),
        cfg.device,
    )
    post = load(
        "postprocessor",
        ["unnormalizer_processor", "device_processor"],
        (policy_action_to_transition, transition_to_policy_action),
        "cpu",
    )
    normalize, unnormalize = pre.steps[-1], post.steps[0]
    if (
        normalize.features != {**cfg.input_features, **cfg.output_features}
        or unnormalize.features != cfg.output_features
        or normalize.norm_map != cfg.normalization_mapping
        or unnormalize.norm_map != cfg.normalization_mapping
    ):
        raise ValueError("Processor features or normalization differ from ACT config")
    for key in (IMAGE_KEY, STATE, ACTION):
        for name in ("mean", "std"):
            value = torch.as_tensor(normalize.stats[key][name])
            if (
                tuple(value.shape) != ((3, 1, 1) if key == IMAGE_KEY else (len(JOINTS),))
                or not value.isfinite().all()
                or (name == "std" and (value <= 0).any())
            ):
                raise ValueError(f"Invalid {key} {name}")
            if key == ACTION and not torch.equal(value, torch.as_tensor(unnormalize.stats[key][name])):
                raise ValueError("Inconsistent action normalization")
    return pre, post


def _hashes(folder):
    return {p.name: digest(p) for p in folder.iterdir() if p.is_file()}


def _load(checkpoint, manifest, device):
    torch = _runtime(device)
    import draccus
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    directory = checkpoint / "pretrained_model"
    if manifest["lerobot"] != VERSION or _hashes(directory) != manifest["model_files"]:
        raise ValueError("Changed checkpoint files or incompatible LeRobot version")
    raw = read_json(directory / "config.json")
    if raw.pop("type") != "act":
        raise ValueError("Expected ACT")
    if raw.get("normalization_mapping") != dict.fromkeys(("VISUAL", "STATE", "ACTION"), "MEAN_STD"):
        raise ValueError("Expected ACT mean and standard deviation normalization")
    raw.update(device=device, pretrained_backbone_weights=None, push_to_hub=False)
    cfg = draccus.decode(ACTConfig, raw)
    plan = Plan(**manifest["plan"])
    if type(manifest.get("step")) is not int or not 1 <= manifest["step"] <= plan.steps:
        raise ValueError("Invalid ACT checkpoint step")
    if cfg != _configuration(plan, manifest["recording"], device):
        raise ValueError("ACT architecture, features or training plan mismatch")
    pre, post = _processors(directory, cfg)
    policy = ACTPolicy.from_pretrained(directory, config=cfg, local_files_only=True, strict=True)
    if any(not torch.isfinite(t).all() for t in policy.state_dict().values() if t.is_floating_point()):
        raise ValueError("Non-finite ACT parameters or buffers")
    return policy, pre, post


def _save(run, step, manifest, components, optimizer):
    from lerobot.utils.train_utils import save_training_state

    path = run / "checkpoints" / f"{step:06d}"
    tmp = path.with_name(f".{step:06d}.incomplete")
    tmp.mkdir(parents=True, exist_ok=False)
    model = tmp / "pretrained_model"
    for component in components:
        component.save_pretrained(model)
    save_training_state(tmp, step, optimizer)
    details = dict(
        manifest, step=step, model_files=_hashes(model), training_files=_hashes(tmp / "training_state")
    )
    (tmp / "manifest.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    tmp.rename(path)
    return path


def _check_training_state(checkpoint, manifest):
    folder = checkpoint / "training_state"
    required = {
        "training_step.json",
        "optimizer_param_groups.json",
        "optimizer_state.safetensors",
        "rng_state.safetensors",
    }
    files = _hashes(folder)
    if not required.issubset(files) or manifest["training_files"] != files:
        raise ValueError("Check training state integrity")
    step = read_json(folder / "training_step.json")["step"]
    if type(step) is not int or step != manifest["step"]:
        raise ValueError("Mismatched optimizer step")


def train(root: Path, run: Path, plan: Plan, *, resume: Path | None = None) -> Path:
    recording, episodes = read_dataset(root)
    if plan.tiny and recording["source"] != "mock":
        raise ValueError("Tiny model preset is reserved for synthetic data")
    if run.exists() or run.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a new run directory outside the dataset")
    # Reusing a valid recording.json is insufficient if transferred Parquet
    # rows, camera clips or verified command journals were truncated/swapped.
    from .data_lerobot import inspect_dataset

    report = inspect_dataset(root)
    if report["episodes_with_gaps"]:
        raise ValueError(
            f"Camera gap in episodes {report['episodes_with_gaps']}. "
            "Curate complete episodes before training action chunks."
        )
    torch = _runtime(plan.device)
    from lerobot.utils.random_utils import set_seed
    from lerobot.utils.train_utils import load_training_state

    set_seed(plan.seed)
    split = plan.split(episodes)
    manifest = dict(
        lerobot=VERSION,
        recording=recording,
        data_sha256=data_version(root),
        timing_sha256=timing_version(root),
        split=split,
        plan=asdict(plan),
    )
    start = 0
    if resume is not None:
        old = read_json(resume / "manifest.json")
        for key, value in manifest.items():
            if key == "timing_sha256" and key not in old:
                # Older models predate the timing digest. The entire journal was revalidated above.
                continue
            if key == "plan":
                value = dict(value, steps=old[key]["steps"])
            if old[key] != value:
                raise ValueError(f"Cannot resume: {key} changed")
        if old["step"] >= plan.steps:
            raise ValueError("Check target step")
        _check_training_state(resume, old)
        components = _load(resume, old, plan.device)
        manifest["resumed_from_step"] = old["step"]

    ds = _dataset(root, split["train"], plan.chunk_size, recording["fps"])
    loader = torch.utils.data.DataLoader
    if resume is None:
        stats = _fit_stats(
            loader(ds, batch_size=plan.batch_size, num_workers=plan.workers),
            split["train"],
            recording["task"],
        )
        components = _create(plan, recording, stats)
    policy, pre, _ = components
    opt_cfg = policy.config.get_optimizer_preset()
    optimizer = opt_cfg.build(policy.get_optim_params())
    if resume is not None:
        start, optimizer, _ = load_training_state(resume, optimizer, None)
        if start != old["step"]:
            raise ValueError("Mismatched optimizer step")

    def batches():
        # Reproducible sampling with replacement even if workers prefetch across checkpoints.
        rng = torch.Generator()
        for i in range(start, plan.steps):
            rng.manual_seed((plan.seed * 0x9E3779B1 + i) % 2**64)
            yield torch.randint(len(ds), (plan.batch_size,), generator=rng).tolist()

    run.mkdir(parents=True, exist_ok=False)
    policy.train()
    iterator = loader(
        ds,
        batch_sampler=batches(),
        num_workers=plan.workers,
        generator=torch.Generator().manual_seed(plan.seed),
    )
    with (run / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for step, batch in enumerate(iterator, start + 1):
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = policy(pre(batch))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                policy.parameters(), opt_cfg.grad_clip_norm, error_if_nonfinite=True
            )
            optimizer.step()
            line = json.dumps(dict(step=step, loss=loss.item(), **metrics), allow_nan=False)
            print(line, file=log, flush=True)
            if step == 1 or step % 100 == 0:
                print(line, flush=True)
            if step == plan.steps or step % plan.save_every == 0:
                checkpoint = _save(run, step, manifest, components, optimizer)
    return checkpoint


class Runner:
    """Stateful ACT. The public constructor is the hardware path and rejects mock models."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        fps: int,
        width: int,
        height: int,
        device: str,
        binding=None,
        _offline=False,
    ):
        manifest = read_json(checkpoint / "manifest.json")
        recording = manifest["recording"]
        validate_contract(recording, live=not _offline)
        if not _offline and manifest["plan"]["tiny"]:
            raise ValueError("Synthetic smoke models are not deployable")
        if (fps, width, height) != (recording["fps"], recording["width"], recording["height"]):
            raise ValueError("Camera geometry or control frequency mismatch")
        if not _offline and (not binding or binding != recording.get("binding")):
            raise ValueError("Checkpoint lacks a matching follower calibration and camera binding")
        self.task = recording["task"]
        self.height, self.width = height, width
        self.policy, self.pre, self.post = _load(checkpoint, manifest, device)
        self.reset()

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def predict(self, rgb: bytes, state: list[float]) -> list[float]:
        import torch

        from .data import _vector

        try:
            with torch.inference_mode():
                _vector(state)
                joints = torch.tensor(state, dtype=torch.float32)
                if not isinstance(rgb, bytes) or len(rgb) != self.height * self.width * 3:
                    raise ValueError("Expected packed RGB8 bytes")
                frame = torch.frombuffer(bytearray(rgb), dtype=torch.uint8)
                frame = frame.view(self.height, self.width, 3).permute(2, 0, 1).float() / 255
                batch = self.pre({IMAGE_KEY: frame, STATE: joints})
                # LeRobot 0.5.1 stores normalized actions. Inspect new entries
                # together in physical units before releasing even the first one.
                refill = not getattr(self.policy, "_action_queue", None)
                first = self.policy.select_action(batch)
                pending = ()
                if hasattr(self.policy, "temporal_ensembler"):
                    pending = self.policy.temporal_ensembler.ensembled_actions.unbind(dim=1)
                elif refill:
                    pending = tuple(self.policy._action_queue)
                selected = (first, *pending)
                if any(
                    item.shape != (1, len(JOINTS)) or not item.is_floating_point() for item in selected
                ):
                    raise ValueError("Invalid ACT action shape or dtype")
                actions = self.post(torch.cat(selected, dim=0))
                if actions.shape != (len(selected), len(JOINTS)) or not actions.is_floating_point():
                    raise ValueError("Invalid ACT postprocessor output")
                values = actions.tolist()
                for action in values:
                    _vector(action)
                return values[0]
        except BaseException:
            self.reset()
            raise


def _offline_runner(checkpoint, recording, device):
    return Runner(
        checkpoint,
        fps=recording["fps"],
        width=recording["width"],
        height=recording["height"],
        device=device,
        _offline=True,
    )


def _predictions(root, runner, recording, episode, last=None):
    """Chronological, reset at each episode. Share the deployment action queue."""
    import torch

    from .data import Metrics, _vector
    from .data_lerobot import _diagnostics

    runner.reset()
    ds = _dataset(root, [episode], 1, recording["fps"])
    if not len(ds) or (last is not None and not 0 <= last < len(ds)):
        raise IndexError("Empty episode or unknown frame")
    rows = _diagnostics(root, recording, Metrics(), episode)
    previous = None
    for i in range(len(ds) if last is None else last + 1):
        sample = ds[i]
        if (sample["episode_index"].item(), sample["frame_index"].item()) != (episode, i) or sample[
            "task"
        ] != runner.task:
            raise ValueError("Episode/frame/task mismatch")
        # Validate before byte conversion, which would hide NaNs and wrap bad pixels.
        image = sample[IMAGE_KEY]
        if (
            tuple(image.shape) != (3, runner.height, runner.width)
            or not torch.isfinite(image).all()
            or image.min() < 0
            or image.max() > 1
        ):
            raise ValueError("Expected a finite RGB observation with values in [0,1]")
        state, target = sample[STATE].tolist(), sample[ACTION][0].tolist()
        _vector(state)
        _vector(target)
        rgb = (image.permute(1, 2, 0) * 255).round().byte().numpy().tobytes()
        row = next(rows, None)
        if row is None or any(
            torch.tensor(row[k], dtype=torch.float32).tolist() != values
            for k, values in (("state", state), ("action", target))
        ):
            raise ValueError("Replayed data and capture diagnostics disagree")
        if not ds.meta.video_keys and hashlib.sha256(rgb).hexdigest() != row["rgb_sha256"]:
            raise ValueError("Replayed RGB and capture diagnostics disagree")
        current = capture_time(row)
        if previous and missing_slots(previous, current, recording["fps"]):
            runner.reset()
        previous = current
        if i == len(ds) - 1 and next(rows, None) is not None:
            raise ValueError("Extra capture diagnostics")
        yield runner.predict(rgb, state), target


def infer(root: Path, checkpoint: Path, episode: int, frame: int, device="cpu"):
    """Replay observations in sequence so queues/ensembling match the chosen frame."""
    recording, episodes = read_dataset(root)
    if recording != read_json(checkpoint / "manifest.json")["recording"]:
        raise ValueError("Recording contract differs from the model")
    if not 0 <= episode < episodes:
        raise IndexError("Unknown episode")
    runner = _offline_runner(checkpoint, recording, device)
    for prediction in _predictions(root, runner, recording, episode, frame):
        action, target = prediction
    return {
        "source": recording["source"],
        "comparison": "offline_prediction_vs_sent_target",
        "joints": list(JOINTS),
        "units": list(UNITS),
        "episode": episode,
        "frame": frame,
        "prediction": action,
        "recorded_target": target,
    }


def holdout(root: Path, checkpoint: Path, *, require_timing=False):
    """Check the exact recording and split before reading any holdout observations."""
    recording, episodes = read_dataset(root)
    manifest = read_json(checkpoint / "manifest.json")
    split = Plan(**manifest["plan"]).split(episodes)
    if manifest["split"] != split or manifest["recording"] != recording:
        raise ValueError("Validation split or recording contract mismatch")
    if data_version(root) != manifest["data_sha256"]:
        raise ValueError("Holdout data_sha256 differs from training")
    if (require_timing or "timing_sha256" in manifest) and manifest.get(
        "timing_sha256"
    ) != timing_version(root):
        raise ValueError("No matching timing digest for a clocked replay")
    return recording, split["validation"]


def inspect_checkpoint(root: Path, checkpoint: Path):
    """Validate a transferred project pair on CPU without starting or resuming training."""
    from .data_lerobot import inspect_dataset

    recording, validation = holdout(root, checkpoint)
    report = inspect_dataset(root)
    manifest = read_json(checkpoint / "manifest.json")
    _offline_runner(checkpoint, recording, "cpu")
    training = (checkpoint / "training_state").exists()
    if training:
        _check_training_state(checkpoint, manifest)
    return dict(
        source=recording["source"],
        episodes=report["episodes"],
        frames=report["frames"],
        episodes_with_gaps=report["episodes_with_gaps"],
        validation_episodes=validation,
        step=manifest["step"],
        timing_digest_verified="timing_sha256" in manifest,
        training_files_verified=training,
        model_sha256=manifest["model_files"]["model.safetensors"],
        robot_commands=0,
    )


def evaluate(root: Path, checkpoint: Path, device="cpu"):
    """Score the saved holdout only. Errors are in physical joint units."""
    import numpy as np

    recording, validation = holdout(root, checkpoint)
    runner = _offline_runner(checkpoint, recording, device)
    total = np.zeros((2, len(JOINTS)), dtype=np.float64)
    frames = 0
    for episode in validation:
        for predicted, target in _predictions(root, runner, recording, episode):
            # Wrist uses single-turn absolute degrees; never fold a wrap into a small error.
            error = np.asarray(predicted, dtype=np.float64) - target
            if error.shape != (len(JOINTS),) or not np.isfinite(error).all():
                raise ValueError("Malformed prediction or recorded target")
            total[0] += np.abs(error)
            total[1] += error**2
            frames += 1
    if not frames:
        raise ValueError("No validation frames")
    return {
        "source": recording["source"],
        "comparison": "offline_prediction_vs_sent_target",
        "episodes": validation,
        "frames": frames,
        "joints": {
            joint: dict(
                unit=UNITS[i], mae=float(total[0, i] / frames), rmse=float(np.sqrt(total[1, i] / frames))
            )
            for i, joint in enumerate(JOINTS)
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for command in ("train", "resume", "infer", "evaluate", "dry-run", "inspect"):
        p = commands.add_parser(command)
        p.add_argument("dataset", type=Path)
        if command != "train":
            p.add_argument("checkpoint", type=Path)
        if command in ("train", "resume"):
            p.add_argument("run", type=Path)
        if command == "train":
            p.add_argument("--config", type=Path, required=True)
        elif command == "resume":
            p.add_argument("--steps", type=int, required=True, help="Total optimizer steps")
        elif command != "inspect":
            p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
            if command == "infer":
                p.add_argument("--episode", type=int, default=0)
                p.add_argument("--frame", type=int, default=0)
            if command == "dry-run":
                p.add_argument("--limits", type=Path, required=True)
                p.add_argument(
                    "--trace", type=Path, required=True, help="New private JSONL command trace"
                )
                p.add_argument(
                    "--hardware", type=Path, help="Local calibration files only for physical recordings"
                )
    args = parser.parse_args(argv)
    if args.operation in ("evaluate", "infer", "dry-run", "inspect"):
        # LeRobot prints a checkpoint banner. Keep stdout a single JSON value.
        with redirect_stdout(sys.stderr):
            if args.operation == "inspect":
                result = inspect_checkpoint(args.dataset, args.checkpoint)
            elif args.operation == "dry-run":
                from .replay_control import run

                recording, validation = holdout(args.dataset, args.checkpoint, require_timing=True)
                runner = _offline_runner(args.checkpoint, recording, args.device)
                result = run(
                    args.dataset, recording, validation, runner, args.limits, args.trace, args.hardware
                )
            elif args.operation == "evaluate":
                result = evaluate(args.dataset, args.checkpoint, args.device)
            else:
                result = infer(args.dataset, args.checkpoint, args.episode, args.frame, args.device)
        print(json.dumps(result, allow_nan=False))
    elif args.operation == "train":
        print(train(args.dataset, args.run, Plan(**read_json(args.config))))
    else:
        old = Plan(**read_json(args.checkpoint / "manifest.json")["plan"])
        print(train(args.dataset, args.run, replace(old, steps=args.steps), resume=args.checkpoint))


if __name__ == "__main__":
    main()
