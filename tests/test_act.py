import json
import math
import os
from dataclasses import replace
from pathlib import Path

import pytest

from so101_drawer.act import Runner, evaluate, infer, train
from so101_drawer.act_contract import Plan, read_json, validate_contract
from so101_drawer.schema import IMAGE_KEY, JOINTS, UNITS


EXAMPLE = Path(__file__).parents[1] / "configs" / "act.example.json"
BASE = Plan(**read_json(EXAMPLE))
RECORDING = dict(
    fps=30,
    height=64,
    width=64,
    task="test",
    source="leader",
    joints=list(JOINTS),
    units=list(UNITS),
    image_key=IMAGE_KEY,
    action_semantics="sent_target",
    color="RGB",
)


def test_split_is_repeatable_and_exhaustive():
    split = BASE.split(120)
    assert BASE.split(120) == split
    assert sorted(split["train"] + split["validation"]) == list(range(120))
    assert len(split["validation"]) == 12
    assert BASE.split(2)["validation"]
    with pytest.raises(ValueError):
        BASE.split(1)


@pytest.mark.parametrize(
    "args",
    [
        dict(chunk_size=0),
        dict(n_action_steps=0),
        dict(n_action_steps=51),
        dict(temporal_ensemble_coeff=0.0),
        dict(temporal_ensemble_coeff=math.nan, n_action_steps=1),
        dict(batch_size=True),
        dict(validation_fraction=0),
        dict(learning_rate=-1),
        dict(learning_rate=True),
        dict(n_action_steps=1, temporal_ensemble_coeff=False),
    ],
)
def test_reject_invalid_plans(args):
    with pytest.raises(ValueError):
        replace(BASE, **args)
    replace(BASE, n_action_steps=1, temporal_ensemble_coeff=0.01)


@pytest.mark.parametrize(
    "change",
    [
        dict(joints=list(reversed(JOINTS))),
        dict(units=["ticks"] * 6),
        dict(color="BGR"),
        dict(source="mock"),
        dict(image_key="observation.images.wrist"),
        dict(action_semantics="leader_target"),
    ],
)
def test_live_contract(change):
    validate_contract(RECORDING, live=True)
    with pytest.raises(ValueError):
        validate_contract({**RECORDING, **change}, live=True)


def test_reject_camera_or_frequency_before_model_load(tmp_path):
    manifest = dict(recording=RECORDING, plan={"tiny": False})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for fps, width in [(30, 32), (15, 64)]:
        with pytest.raises(ValueError, match="frequency"):
            Runner(tmp_path, fps=fps, width=width, height=64, device="cpu")


@pytest.mark.parametrize("trusted", [None, "a" * 64])
def test_reject_unbound_or_mismatched_model(tmp_path, trusted):
    manifest = dict(recording=dict(RECORDING, binding=trusted), plan={"tiny": False})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="binding"):
        Runner(tmp_path, fps=30, width=64, height=64, device="cpu", binding="b" * 64)


@pytest.mark.integration
def test_corrupt_observation_rejected_before_policy(monkeypatch):
    torch = pytest.importorskip("torch")
    from so101_drawer import act
    from types import SimpleNamespace

    sample = {
        "episode_index": torch.tensor(0),
        "frame_index": torch.tensor(0),
        "task": "test",
        IMAGE_KEY: torch.zeros((3, 64, 64)),
        "observation.state": torch.zeros(6),
        "action": torch.zeros((1, 6)),
    }
    monkeypatch.setattr(act, "_dataset", lambda *args: [sample])
    runner = SimpleNamespace(
        reset=lambda: None,
        task="test",
        width=64,
        height=64,
        predict=lambda *args: pytest.fail("must not infer on invalid inputs"),
    )
    sample[IMAGE_KEY][1, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite RGB"):
        next(act._predictions(None, runner, RECORDING, 0))
    sample[IMAGE_KEY].zero_()
    sample["observation.state"][5] = 101
    with pytest.raises(ValueError, match="gripper"):
        next(act._predictions(None, runner, RECORDING, 0))


@pytest.mark.integration
def test_real_act_cpu_smoke(monkeypatch):
    """One update and one resumed update on generated images, never a deployment."""
    # Keep LeRobot processor filenames below Windows MAX_PATH in the test cache.
    tmp_path = Path(os.environ["HF_HOME"]) / "act"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    pytest.importorskip("lerobot")
    torch = pytest.importorskip("torch")
    from so101_drawer.act import _dataset
    from so101_drawer.data import export_lerobot, make_fixture

    def no_download(*args, **kwargs):
        pytest.fail("No pretrained weights or Hub files are allowed in the CPU smoke test")

    monkeypatch.setattr(torch.hub, "download_url_to_file", no_download)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        stage, data = tmp_path / "stage", tmp_path / "dataset"
        store = make_fixture(stage, episodes=3, frames=5)
        export_lerobot(stage, data)
        tail = _dataset(data, [0, 2], 3, 30)[4]
        assert tail["action_is_pad"].tolist() == [False, True, True]
        assert tail["action"][:, 0].tolist() == [0, 0, 0]  # never includes the next episode
        plan = Plan(**read_json(EXAMPLE.with_name("act.cpu.example.json")))
        assert plan.device == "cpu" and plan.tiny and plan.steps == 1
        checkpoint = train(data, tmp_path / "train", plan)
        manifest = read_json(checkpoint / "manifest.json")
        assert manifest["step"] == 1 and manifest["split"] == plan.split(3)
        from so101_drawer.act import _load

        for invalid in (0, -1, True, 2):
            with pytest.raises(ValueError, match="checkpoint step"):
                _load(checkpoint, dict(manifest, step=invalid), "cpu")
        with pytest.raises(ValueError, match="architecture"):
            _load(checkpoint, dict(manifest, plan=dict(manifest["plan"], tiny=False)), "cpu")
        assert math.isfinite(read_json(tmp_path / "train" / "metrics.jsonl")["loss"])
        kwargs = dict(fps=30, width=64, height=64, device="cpu")
        with pytest.raises(ValueError, match="Synthetic"):
            Runner(checkpoint, **kwargs)

        runner = Runner(checkpoint, _offline=True, **kwargs)
        train_ids = manifest["split"]["train"]
        stats = runner.pre.steps[-1].stats
        assert float(stats["observation.state"]["mean"][0]) == pytest.approx(sum(train_ids) / 2)
        assert float(stats["action"]["mean"][2]) == pytest.approx(5.0)  # j+3, unpadded
        assert float(stats[IMAGE_KEY]["mean"][0, 0, 0]) == pytest.approx(
            (10 + 31 * sum(train_ids) / 2) / 255, abs=1e-6
        )
        row, rgb = next(iter(store.frames(0)))
        first = runner.predict(rgb, row["state"])
        assert len(first) == 6 and all(math.isfinite(v) for v in first)
        assert len(runner.policy._action_queue) == 1
        with pytest.raises(ValueError, match="packed"):
            runner.predict(b"", row["state"])
        assert not runner.policy._action_queue
        assert runner.predict(rgb, row["state"]) == pytest.approx(first)
        result = infer(data, checkpoint, 0, 0)
        assert result["prediction"] == pytest.approx(first)
        assert result["source"] == "mock"
        assert result["joints"] == list(JOINTS) and result["units"] == list(UNITS)
        runner.reset()
        assert not runner.policy._action_queue

        second = train(data, tmp_path / "resume", replace(plan, steps=2), resume=checkpoint)
        from so101_drawer.act import inspect_checkpoint

        report = inspect_checkpoint(data, second)
        assert report["step"] == 2 and report["source"] == "mock"
        assert report["training_files_verified"] and report["timing_digest_verified"]
        assert report["robot_commands"] == 0 and report["episodes_with_gaps"] == []
        cursor = checkpoint / "training_state/training_step.json"
        cursor.write_text('{"step": 8}')
        with pytest.raises(ValueError, match="training state integrity"):
            inspect_checkpoint(data, checkpoint)
        assert read_json(second / "manifest.json")["step"] == 2
        assert math.isfinite(read_json(tmp_path / "resume" / "metrics.jsonl")["loss"])
        assert infer(data, second, 1, 2)["recorded_target"][2] == pytest.approx(5)
        report = evaluate(data, second)
        assert report["source"] == "mock" and report["frames"] == 5
        assert report["episodes"] == manifest["split"]["validation"]
        assert set(report["joints"]) == set(JOINTS)
        for name, unit in zip(JOINTS, UNITS, strict=True):
            metric = report["joints"][name]
            assert metric["unit"] == unit
            assert math.isfinite(metric["rmse"]) and 0 <= metric["mae"] <= metric["rmse"] + 1e-7
        diag = data / "diagnostics" / "000000.json"
        original = diag.read_bytes()
        diag.write_text(json.dumps(dict(read_json(diag), frames=999)))
        with pytest.raises(ValueError, match="diagnostic frame count"):
            train(data, tmp_path / "bad-journal", plan)
        assert not (tmp_path / "bad-journal").exists()
        diag.write_bytes(original)
        with (data / "meta" / "info.json").open("a", encoding="utf-8") as f:
            f.write("\n")
        with pytest.raises(ValueError, match="data_sha256"):
            evaluate(data, second)
        with pytest.raises(ValueError, match="data_sha256"):
            train(data, tmp_path / "changed", replace(plan, steps=2), resume=checkpoint)
        (second / "pretrained_model" / "policy_preprocessor.json").write_text("{}")
        with pytest.raises(ValueError, match="Changed checkpoint"):
            Runner(second, _offline=True, **kwargs)
    finally:
        torch.set_num_threads(threads)
