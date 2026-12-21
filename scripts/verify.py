"""Repeatable offline acceptance. Run from a source checkout, no installation required."""

import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def run(*args, capture=False):
    print("+ python", *args, flush=True)
    result = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=True,
        timeout=900,
        stdout=subprocess.PIPE if capture else None,
        encoding="utf-8",
    )
    if capture:
        print(result.stdout.strip())
        return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="require installed LeRobot, ACT and SDK bindings"
    )
    full = parser.parse_args().full
    if sys.version_info < (3, 12):
        raise SystemExit("Use Python 3.12+")
    os.environ.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONUTF8="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    cache = Path(os.environ.get("SO101_TEST_CACHE", ROOT / ".cache")).resolve()
    cache.mkdir(exist_ok=True, parents=True)
    os.environ["SO101_TEST_CACHE"] = str(cache)
    with tempfile.TemporaryDirectory(dir=cache, ignore_cleanup_errors=True) as d:
        work = Path(d)
        os.environ.update(
            HF_HOME=d, HF_DATASETS_CACHE=d + "/data", HF_HUB_CACHE=d + "/hub", TORCH_HOME=d + "/torch"
        )
        if full:
            run("-m", "pip", "check")
        versions = run("-m", "so101_drawer", "doctor", capture=True)
        if full:
            for name, want in {
                "lerobot": "0.5.1",
                "torch": "2.9.1",
                "torchvision": "0.24.1",
                "datasets": "4.8.4",
                "av": "15.1.0",
                "feetech-servo-sdk": "1.0.0",
                "pyrealsense2": "2.56.5.9235",
            }.items():
                if (versions[name] or "").split("+")[0] != want:
                    raise SystemExit(f"Expected {name}=={want}")
            run("-c", "import lerobot, torch, torchvision, datasets, av, scservo_sdk, pyrealsense2")
        run("-c", "from so101_drawer import hardware, data, control, act, evaluation, cli, live")
        for m in ("so101_drawer", "so101_drawer.hardware", "so101_drawer.data", "so101_drawer.act"):
            run("-m", m, "--help")
        pytest = find_spec("pytest")
        if pytest:
            run("-m", "pytest", "-q", "-m", "not integration", "-p", "no:cacheprovider")
        elif full:
            raise SystemExit("Install pytest for full acceptance")
        else:
            print("pytest absent. Only CLI smoke checks will run.")
        capture = str(work / "capture")
        result = run("-m", "so101_drawer", "simulate", capture, capture=True)
        if result["frames"] != 12 or result["changed_targets"] == 0 or result["source"] != "mock":
            raise RuntimeError("unexpected mock report")
        if run("-m", "so101_drawer.data", "check", capture, capture=True) != result:
            raise RuntimeError("recording changed")
        replay = run("-m", "so101_drawer.data", "replay", capture, "0", capture=True)
        if replay["source"] != "mock" or replay["frames"] != result["frames"]:
            raise RuntimeError("replay changed recording source or frame count")
        traces = run("-m", "so101_drawer", "compare", "--output", str(work / "comparison"), capture=True)
        if traces["source"] != "synthetic only" or not 0 < traces["blocked"] < traces["wrist_samples"]:
            raise RuntimeError("wrist test must include accepted and blocked samples")
        if run("-m", "so101_drawer", "score", "configs/evaluation.example.csv", capture=True)[
            "attempts"
        ]:
            raise RuntimeError("assessment template must remain blank")
        if full:
            report = work / "integration.xml"
            run(
                "-m",
                "pytest",
                "-q",
                "-m",
                "integration",
                "-rs",
                "-p",
                "no:cacheprovider",
                "--junitxml",
                str(report),
            )
            tests = ElementTree.parse(report)
            if tests.findall(".//skipped") or not tests.findall(".//testcase"):
                raise RuntimeError("Full acceptance requires all integration tests")
            print("PASS | offline integration, CPU and synthetic inputs only")
        else:
            print(
                "PASS | offline smoke only. Integration not run. Use --full with the locked environment."
            )


if __name__ == "__main__":
    main()
