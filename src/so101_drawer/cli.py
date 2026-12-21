"""SO-101 dual drawer control and offline experiments."""

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform

from .control import Limits
from .evaluation import score, task_description


def doctor(gpu=False):
    result = {"python": platform.python_version()}
    for package in (
        "lerobot",
        "torch",
        "torchvision",
        "datasets",
        "av",
        "pyrealsense2",
        "feetech-servo-sdk",
        "pytest",
    ):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result[package] = None
    if gpu:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.cuda.get_device_properties(0)
        value = (torch.ones((2, 2), device="cuda") @ torch.eye(2, device="cuda")).sum().item()
        if value != 4:
            raise RuntimeError("CUDA tensor check failed")
        result.update(
            cuda=torch.version.cuda,
            gpu=device.name,
            memory_bytes=device.total_memory,
            rtx4090="RTX 4090" in device.name,
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="More commands via python -m so101_drawer.{hardware,data,act} --help"
    )
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("doctor", help="list versions without connecting").add_argument(
        "--gpu", action="store_true"
    )
    commands.add_parser("score", help="score a manual CSV").add_argument("table", type=Path)
    for mode in ("compare", "simulate", "teleop", "record", "deploy"):
        p = commands.add_parser(mode)
        live = mode in ("teleop", "record", "deploy")
        p.add_argument(
            "--limits", type=Path, required=live, default=Path("configs/control.example.json")
        )
        if mode == "compare":
            p.add_argument("--output", type=Path)
            continue
        p.add_argument("--task", type=Path, required=live, default=Path("configs/task.example.json"))
        if mode in ("record", "simulate"):
            p.add_argument("root", type=Path)
        if mode == "simulate":
            p.add_argument("--frames", type=int, default=12)
            p.add_argument(
                "--episodes", type=int, default=1, help="Independent synthetic command traces"
            )
            continue
        p.add_argument("--live", action="store_true", help="requires additional on-site confirmation")
        p.add_argument("--hardware", type=Path, required=True)
        p.add_argument("--seconds", type=float, required=True)
        p.add_argument("--stop-file", type=Path, default=Path("private/STOP"))
        p.add_argument("--logs", type=Path, default=Path("private/logs"))
        if mode == "record":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--add", type=int)
            group.add_argument("--total", type=int)
        if mode == "deploy":
            p.add_argument("--checkpoint", type=Path, required=True)
            p.add_argument("--layout", required=True)
            p.add_argument("--table", type=Path, default=Path("private/attempts.csv"))
            p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if args.mode == "doctor":
        result = doctor(args.gpu)
    elif args.mode == "score":
        result = score(args.table)
    else:
        from . import bench

        limits = Limits.load(args.limits)
        if args.mode == "compare":
            result = bench.compare(limits, args.output)
        elif args.mode == "simulate":
            result = bench.simulate(
                args.root, limits, task_description(args.task), args.frames, args.episodes
            )
        else:
            from .live import run

            run(args, limits, task_description(args.task))
            return
    print(json.dumps(result, indent=2, ensure_ascii=False))
