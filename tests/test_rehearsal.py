"""Controller and action queue tests with recorded timing and simulated writes only."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from so101_drawer import act
from so101_drawer.act_contract import Plan
from so101_drawer.bench import Bench, simulate
from so101_drawer.control import Limits, Session, Stop
from so101_drawer.data import Store, check, curate
from so101_drawer.evaluation import task_description
from so101_drawer.replay_control import RecordedRig, TimedPolicy
from so101_drawer.schema import read_json

CONFIG = Path(__file__).resolve().parents[1] / "configs"
LIMITS = CONFIG / "control.example.json"
TASK = task_description(CONFIG / "task.example.json")


def test_episode_selection(tmp_path):
    stage, output = tmp_path / "stage", tmp_path / "new/clean"
    simulate(stage, Limits.load(LIMITS), TASK, frames=5, episodes=4)
    source = Store.open(stage)
    initial = source.check()
    result = curate(stage, output, [1, 3])
    assert result["selected"] == [1, 3] and result["frames"] == 10
    assert check(stage) == initial
    selected = read_json(output / "selection.json")["selected"]
    for i, original in enumerate([1, 3]):
        assert selected[i]["source_episode"] == original
        assert selected[i]["output_episode"] == i
        for (before, pixels), (after, rgb) in zip(
            source.frames(original), Store.open(output).frames(i), strict=True
        ):
            assert after == dict(before, episode_index=i)
            assert rgb == pixels
    with pytest.raises(ValueError, match="outside"):
        curate(stage, output, [0])
    with pytest.raises(ValueError, match="outside"):
        curate(stage, stage / "inside", [0])


@pytest.mark.parametrize("indices", [[], [1, 1], [-1], [2], [1, 0], [False]])
def test_bad_selection(tmp_path, indices):
    stage = tmp_path / "stage"
    simulate(stage, Limits.load(LIMITS), TASK, frames=2, episodes=2)
    with pytest.raises(ValueError, match="indices"):
        curate(stage, tmp_path / "other", indices)


def test_gap_rejected_before_curating(tmp_path):
    stage = tmp_path / "stage"
    store = Store(stage, fps=30, width=64, height=64, task=TASK, source="mock")
    rig = Bench()
    session = Session(rig, Limits.load(LIMITS), clock=rig.clock)
    ep = store.begin()
    session.step(ep)
    rig.n += 1
    session.step(ep)
    session.close()
    ep.save()
    assert store.check()["skipped_camera_numbers"] == 1
    with pytest.raises(ValueError, match="gap"):
        curate(stage, tmp_path / "other", [0])
    assert not (tmp_path / "other").exists()


def test_frame_gap_discards_queued_action():
    class Predictor:
        def reset(self):
            self.queued = False

        def predict(self, rgb, state):
            out = state.copy()
            out[1] = 1 if self.queued else -1
            self.queued = True
            return out

    rig = Bench()
    session = Session(rig, Limits.load(LIMITS), clock=rig.clock, policy=Predictor())
    assert session.step()["raw"][1] == -1
    assert session.step()["raw"][1] == 1
    rig.n += 1
    row = session.step()
    assert row["raw"][1] == -1 and row["policy_reset_after_gap"] == 1


def test_replay_latches_on_expired_inference(tmp_path):
    stage = tmp_path / "stage"
    simulate(stage, Limits.load(LIMITS), TASK, frames=1)
    source = Store.open(stage)
    row, rgb = next(source.frames(0))
    rig = RecordedRig(source.meta, None)
    with pytest.raises(ValueError, match="Mock"):
        RecordedRig(source.meta, tmp_path / "unread")
    with pytest.raises(ValueError, match="Physical"):
        RecordedRig(dict(source.meta, source="leader"), None)

    class Predictor:
        def reset(self):
            pass

        def predict(self, rgb, state):
            return state

    row["send_start_ns"] = row["image_ns"] + 90_000_000
    rig.load(row, rgb)
    s = Session(rig, Limits.load(LIMITS), clock=rig.clock, policy=TimedPolicy(Predictor(), rig))
    with pytest.raises(Stop, match="expired"):
        s.step()
    assert s.closed and not s.audit["sent"]


@pytest.mark.integration
@pytest.mark.parametrize("temporal", [False, True], ids=["queue", "temporal-ensemble"])
def test_guarded_act_cli(temporal, capsys):
    pytest.importorskip("lerobot")
    from so101_drawer.data import export_lerobot

    root = Path(os.environ["HF_HOME"]) / ("ens" if temporal else "queue")
    stage, data, trace = root / "stage", root / "data", root / "trace.jsonl"
    simulate(stage, Limits.load(LIMITS), TASK, frames=7, episodes=4)
    exported = export_lerobot(stage, data, video=temporal)
    assert exported["frames"] == 28
    plan = Plan(**read_json(CONFIG / "act.cpu.example.json"))
    if temporal:
        plan = replace(plan, n_action_steps=1, temporal_ensemble_coeff=0.01)
    cp = act.train(data, root / "run", plan)
    argv = ["dry-run", str(data), str(cp), "--limits", str(LIMITS), "--trace", str(trace)]
    capsys.readouterr()
    act.main(argv)
    summary = json.loads(capsys.readouterr().out)
    assert summary["frames"] == 7 and summary["episodes"] == plan.split(4)["validation"]
    assert summary["source"] == "mock" and summary["task_success"] is None
    assert summary["robot_commands"] == 0
    assert summary["limited_frames"] > 0
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    limits = Limits.load(LIMITS)
    previous = rows[0]["state"]
    for i, row in enumerate(rows):
        assert row["frame"] == i
        for k, value in enumerate(row["guarded_target"]):
            low, high = row["bounds"][k]
            assert low - 1e-7 <= value <= high + 1e-7
            assert abs(row["state"][k] - value) <= limits.relative[k] + 1e-7
            assert abs(previous[k] - value) <= limits.step[k] + 1e-7
        previous = row["guarded_target"]
    independent = act.infer(data, cp, rows[4]["episode"], 4)
    assert rows[4]["prediction"] == pytest.approx(independent["prediction"], abs=1e-5)
    with pytest.raises(FileExistsError):
        act.main(argv)
    changed = data / "diagnostics/000000.jsonl"
    with changed.open("ab") as out:
        out.write(b"\n")
    with pytest.raises(ValueError, match="timing digest"):
        act.main(argv)
    with pytest.raises(ValueError, match="timing digest"):
        act.evaluate(data, cp)
