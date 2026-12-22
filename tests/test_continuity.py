"""Offline fault injection at the capture, ACT and encoder boundaries."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from so101_drawer import act
from so101_drawer.bench import Bench, simulate
from so101_drawer.control import Limits, Session, Stop
from so101_drawer.data import Store, curate
from so101_drawer.data_lerobot import GripperScale
from so101_drawer.hardware_config import Axis
from so101_drawer.schema import read_json

CONFIG = Path(__file__).resolve().parents[1] / "configs"
LIMITS = Limits.load(CONFIG / "control.example.json")


@pytest.mark.parametrize(
    "scale,closed,mid,opened",
    [
        (GripperScale("fraction"), 0, 0.5, 1),
        (GripperScale("percent"), 0, 50, 100),
        (GripperScale("ticks", 850, 2850), 850, 1850, 2850),
        (GripperScale("ticks", 2850, 850), 2850, 1850, 850),
    ],
)
def test_external_gripper_requires_explicit_units(scale, closed, mid, opened):
    assert [scale.percent(value) for value in (closed, mid, opened)] == [0, 50, 100]
    for invalid in (True, float("nan"), float("inf"), min(closed, opened) - 1, max(closed, opened) + 1):
        with pytest.raises(ValueError):
            scale.percent(invalid)
    if scale.unit == "ticks":
        with pytest.raises(ValueError, match="integer"):
            scale.percent(mid + 0.5)


@pytest.mark.parametrize(
    "args",
    [
        ("auto",),
        ("percent", 0, 100),
        ("ticks",),
        ("ticks", 0, 4096),
        ("ticks", 700, 710),
        ("ticks", False, 1000),
        ("ticks", 500, 500),
    ],
)
def test_ambiguous_gripper_units(args):
    with pytest.raises(ValueError):
        GripperScale(*args)


def test_gripper_encoder_round_trip_and_percent_scale():
    axis = Axis(813, 3072, True)
    scale = GripperScale("ticks", axis.lo, axis.hi)
    for count in range(axis.lo, axis.hi + 1):
        pct = axis.decode(count)
        assert scale.percent(count) == pct
        assert axis.encode(pct) == count
    for invalid in (-0.1, 100.01, "50", False, float("nan")):
        with pytest.raises(ValueError):
            axis.encode(invalid)


def shift_camera(monkeypatch, channel, delay):
    camera = Bench.camera

    def read(self):
        rgb, n, host, stamp, domain = camera(self)
        if n >= 2:
            if channel == "device":
                stamp += delay / 1e6
            elif channel == "host":
                host += delay
                self.t = host
            else:
                n += 1
        return rgb, n, host, stamp, domain

    monkeypatch.setattr(Bench, "camera", read)


@pytest.mark.parametrize("channel", ["device", "host", "number"])
def test_gap_resets_once_and_starts_a_new_chunk(monkeypatch, tmp_path, channel):
    shift_camera(monkeypatch, channel, 33_333_333)
    rig = Bench()
    calls = []
    policy = SimpleNamespace(
        reset=lambda: calls.append("reset"),
        predict=lambda rgb, state: calls.append("step") or state,
    )
    session = Session(rig, LIMITS, clock=rig.clock, policy=policy)
    assert [session.step().get("policy_reset_after_gap") for _ in range(3)] == [None, 1, None]
    assert calls == ["reset", "step", "reset", "step", "step"]
    stage = tmp_path / "capture"
    simulate(stage, LIMITS, "test", frames=4, episodes=2)
    qc = Store.open(stage).check()
    assert qc["skipped_camera_numbers"] == (2 if channel == "number" else 0)
    assert qc["episodes_with_gaps"] == [0, 1] and qc["estimated_missing_slots"] == 2
    with pytest.raises(ValueError, match="gap"):
        curate(stage, tmp_path / "selected", [1])


@pytest.mark.parametrize("delay,expected", [(16_000_000, 0), (17_000_000, 1)])
def test_half_period_jitter_boundary(monkeypatch, delay, expected):
    shift_camera(monkeypatch, "device", delay)
    rig = Bench()
    policy = SimpleNamespace(reset=lambda: None, predict=lambda rgb, state: state)
    session = Session(rig, LIMITS, clock=rig.clock, policy=policy)
    session.step()
    assert session.step().get("policy_reset_after_gap", 0) == expected


@pytest.mark.parametrize("clock", ["host", "device"])
def test_elapsed_camera_deadline_cannot_rearm_policy(monkeypatch, clock):
    shift_camera(monkeypatch, clock, 100_000_000)
    rig = Bench()
    calls = []
    policy = SimpleNamespace(
        reset=lambda: calls.append("reset"),
        predict=lambda rgb, state: calls.append("step") or state,
    )
    session = Session(rig, LIMITS, clock=rig.clock, policy=policy)
    session.step()
    with pytest.raises(Stop, match="camera interval"):
        session.step()
    with pytest.raises(Stop, match="session stopped"):
        session.step()
    assert calls == ["reset", "step", "reset"]
    assert len(rig.commands) == 1


@pytest.mark.parametrize("stamp,domain", [(-1.0, "hardware"), (0.0, None), (None, "device"), (0.0, " ")])
def test_bad_clock_latches_before_first_write(stamp, domain):
    rig = Bench()
    rig.camera = lambda: (bytes(64 * 64 * 3), 0, rig.clock(), stamp, domain)
    session = Session(rig, LIMITS, clock=rig.clock)
    with pytest.raises(Stop):
        session.step()
    assert not rig.commands and session.closed


@pytest.mark.integration
def test_gap_never_becomes_an_act_training_window(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    from so101_drawer.data import export_lerobot

    shift_camera(monkeypatch, "device", 33_333_333)
    stage, root = tmp_path / "stage", tmp_path / "data"
    simulate(stage, LIMITS, "task", frames=4, episodes=2)
    export_lerobot(stage, root)
    with pytest.raises(ValueError, match="Camera gap"):
        act.train(root, tmp_path / "run", act.Plan(**read_json(CONFIG / "act.cpu.example.json")))
    assert not (tmp_path / "run").exists()

    class Marker:
        task = "task"
        width = height = 64

        def reset(self):
            self.index = 0

        def predict(self, rgb, state):
            self.index += 1
            return self.index

    rows = act._predictions(root, Marker(), Store.open(stage).meta, 0)
    assert [prediction for prediction, _ in rows] == [1, 1, 2, 3]


@pytest.mark.integration
@pytest.mark.parametrize("ensemble", [False, True], ids=["queue", "ensemble"])
def test_corrupt_pending_target_clears_lerobot_buffers(ensemble):
    pytest.importorskip("lerobot")
    torch = pytest.importorskip("torch")
    from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler

    # Real LeRobot selection and reset code with a fault injected at the network output.
    class Selection:
        config = SimpleNamespace(temporal_ensemble_coeff=0.01 if ensemble else None, n_action_steps=2)
        select_action = ACTPolicy.select_action
        reset = ACTPolicy.reset
        output = torch.zeros(1, 2, 6)

        def eval(self):
            return self

        def predict_action_chunk(self, batch):
            return self.output

    class Identity:
        def __call__(self, data):
            return data

        def reset(self):
            return None

    runner = act.Runner.__new__(act.Runner)
    runner.pre = runner.post = Identity()
    runner.policy = Selection()
    if ensemble:
        runner.policy.temporal_ensembler = ACTTemporalEnsembler(0.01, 2)
    runner.width = runner.height = 1
    runner.reset()
    rgb, state = b"RGB", [0.0] * 6
    for invalid in (-0.001, 100.01, torch.nan, torch.inf):
        runner.policy.output[0, 1, 5] = invalid
        with pytest.raises(ValueError):
            runner.predict(rgb, state)
        if ensemble:
            assert runner.policy.temporal_ensembler.ensembled_actions is None
        else:
            assert not runner.policy._action_queue
    runner.policy.output.zero_()
    assert runner.predict(rgb, state) == state
    for bad in (True, 100.01, -1, float("nan")):
        with pytest.raises(ValueError):
            runner.predict(rgb, [0.0] * 5 + [bad])
    assert runner.predict(rgb, state) == state


@pytest.mark.integration
def test_reference_keeps_source_units_and_residuals(tmp_path, monkeypatch):
    import importlib.util
    import json

    pytest.importorskip("lerobot")
    path = CONFIG.parent / "scripts/replay_reference.py"
    spec = importlib.util.spec_from_file_location("reference_replay", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    rows = [dict(prediction=[1.0] * 5 + [g], recorded=[0.0] * 6) for g in (-0.002, 0.0, 0.01)]
    monkeypatch.setattr(reference, "predict", lambda root: iter(rows))
    trace = tmp_path / "sample.jsonl"
    report = reference.replay(tmp_path, trace)
    assert report["gripper_diagnostic"] == dict(
        recorded_range=[0, 0],
        predicted_range=[-0.002, 0.01],
        outside_numeric_interval_0_100=1,
        units_verified=False,
    )
    assert report["robot_commands"] == 0 and report["task_success"] is None
    assert json.loads(trace.read_text().splitlines()[0])["prediction"][-1] == -0.002
