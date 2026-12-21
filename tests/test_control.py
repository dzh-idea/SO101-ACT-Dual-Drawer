import json
from pathlib import Path

import pytest
from so101_drawer.bench import Bench, compare, simulate, wrist
from so101_drawer.control import Limits, Session, Stop, wrist_deg, wrist_check
from so101_drawer.data import Store
from so101_drawer.evaluation import task_description

ROOT = Path(__file__).resolve().parents[1]
LIMITS = ROOT / "configs/control.example.json"
TASK = ROOT / "configs/task.example.json"


def loop(rig, **kw):
    return Session(rig, Limits.load(LIMITS), clock=rig.clock, **kw)


def test_clamped_write_read(tmp_path):
    root = tmp_path / "capture"
    result = simulate(root, Limits.load(LIMITS), task_description(TASK))
    assert result["frames"] == 12 and result["episodes"] == 1 and result["changed_targets"] > 0
    assert result["pair_skew_ms"]["p95"] == 1
    rows = list(Store.open(root).frames(0))
    assert rows[0][0]["raw"][2] == 12
    previous = rows[0][0]["state"]
    for row, rgb in rows:
        assert row["sent"] and rgb[0] == row["frame_number"]
        assert abs(row["state"][2] - row["action"][2]) <= 3
        assert abs(previous[2] - row["action"][2]) <= 2
        assert row["action"][4] == pytest.approx(wrist_deg(row["goal_wrist_tick"]))
        previous = row["action"]
    with pytest.raises(FileExistsError):
        simulate(root, Limits.load(LIMITS), "new")


@pytest.mark.parametrize(
    "fault",
    [
        "unit",
        "disconnect",
        "jump",
        "nan",
        "stale",
        "duplicate",
        "expired",
        "wrong_zero",
        "reverse",
        "stop",
        "invalid_encoder",
        "late",
        "wrong_goal",
        "fast",
    ],
)
def test_latched(fault, monkeypatch):
    rig = Bench()
    session = loop(rig)
    session.step()
    camera = rig.camera

    def bad_image():
        rgb, n, t, m, d = camera()
        if fault == "duplicate":
            n -= 1
        elif fault == "stale":
            t -= 32_000_000
            rig.t += 30_000_000
        elif fault == "late":
            t += 100_000_000
            rig.t += 100_000_000
        elif fault == "fast":
            t -= 33_000_000
            rig.t -= 33_000_000
            rig.measured[2] += 2
        return rgb, n, t, m, d

    rig.camera = bad_image
    if fault == "unit":
        rig.units = ("ticks",) * 6
    if fault == "disconnect":

        def fail():
            raise ConnectionError("dropped")

        rig.state = fail
    if fault == "jump":
        rig.request[1] = 90
    if fault == "nan":
        rig.request[3] = float("nan")
    if fault == "expired":

        def slow():
            rig.t += 90_000_000
            return rig.request, 2048

        rig.leader = slow
    if fault == "wrong_zero":
        rig.state = lambda: (rig.measured, 0)
    if fault == "reverse":
        rig.leader = lambda: (rig.request, 2047)
    if fault == "invalid_encoder":
        rig.quantize = lambda xs: [*xs[:4], 179.0, 0.0]
    if fault == "stop":
        session.cancelled = lambda: True
    if fault == "wrong_goal":
        rig.send = lambda xs: rig.measured
    with pytest.raises((Stop, ConnectionError)):
        session.step()
    assert session.closed and session.audit["reason"] and len(rig.commands) == 1
    with pytest.raises(Stop, match="stopped"):
        session.step()
    assert len(rig.commands) == 1


@pytest.mark.parametrize("a,b", [(0, 4095), (4095, 0), (30, 4060), (4060, 30), (900, 2948), (3000, 952)])
def test_no_modulo(a, b):
    with pytest.raises(Stop, match="discontinuity"):
        wrist_check(wrist_deg(b), b, a, 24)


def test_comparison(tmp_path):
    limits = Limits.load(LIMITS)
    rows = wrist(limits)
    for case in set(r["case"] for r in rows):
        goals = [r["driver_goal_tick"] for r in rows if r["case"] == case]
        if case == "slow":
            assert all(0 <= b - a <= 3 for a, b in zip(goals, goals[1:]))
        else:
            assert None in goals and all(v is None for v in goals[goals.index(None) :])
    res = compare(limits, tmp_path / "traces")["elbow_relative_deg"]
    assert res["3"]["clip_fraction"] > res["15"]["clip_fraction"]
    assert res["3"]["simulated_first_t90_ms"] > res["15"]["simulated_first_t90_ms"]


def test_policy_resets_and_does_not_use_leader():
    class Predictor:
        resets = 0

        def reset(self):
            self.resets += 1

        def predict(self, rgb, state):
            assert rgb and len(state) == 6
            return [0, 0, 10, 0, 0, 50]

    rig = Bench()
    rig.leader = None
    policy = Predictor()
    session = loop(rig, policy=policy)
    assert session.step()["action"][2] < 3
    rig.measured[4] = wrist_deg(0)
    with pytest.raises(Stop):
        session.step()
    assert policy.resets == 2 and len(rig.commands) == 1
    rig.measured[4] = wrist_deg(2048)
    with pytest.raises(Stop):
        session.step()
    new = loop(rig, policy=policy)
    assert policy.resets == 3 and new.last is None
    new.close()
    assert policy.resets == 4


@pytest.mark.parametrize(
    "key,val",
    [
        ("units", ["rad"] * 6),
        ("fps", 5),
        ("max_sent_step", {}),
        ("max_period_ms", 0),
        ("wrist_margin_ticks", 0),
    ],
)
def test_bad_limits(tmp_path, key, val):
    obj = json.loads(LIMITS.read_text())
    obj[key] = val
    path = tmp_path / "c.json"
    path.write_text(json.dumps(obj))
    with pytest.raises(Stop):
        Limits.load(path)


def test_ambiguous_joint_limit_stops_before_session(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text(LIMITS.read_text().replace('"wrist_roll": 2,', '"wrist_roll": 2, "wrist_roll": 15,'))
    with pytest.raises(ValueError, match="duplicate JSON key"):
        Limits.load(path)


@pytest.mark.parametrize("fault", ["readback", "stop"])
def test_post_send_fault_excludes_label(fault, tmp_path):
    rig = Bench()
    session = loop(rig)
    session.step()
    send = rig.send

    def delayed(values):
        actual = send(values)
        if fault == "readback":
            # Fresh image, but over 90 ms since the previous send.
            rig.t += 59_000_000
        else:
            session.cancelled = lambda: True
        return actual

    rig.send = delayed
    draft = Store(tmp_path, fps=30, width=64, height=64, task="test", source="mock").begin()
    with pytest.raises(Stop, match="period|during write"):
        session.step(draft)
    assert session.closed and session.audit["sent"] and draft.n == 0
    draft.discard()


def test_separate_limits(tmp_path):
    c = json.loads(LIMITS.read_text())
    c["max_sent_step"]["elbow_flex"] = 10
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(c))
    rig = Bench()
    s = Session(rig, Limits.load(path), clock=rig.clock)
    first = s.step()
    assert 2.8 < first["action"][2] - first["state"][2] <= 3
    rig.measured[2] = -14
    rig.request[2] = -10
    with pytest.raises(Stop, match="disjoint"):
        s.step()
    assert len(rig.commands) == 1


def test_out_of_range_feedback_never_enters_policy():
    class Predictor:
        def reset(self):
            pass

        def predict(self, rgb, state):
            pytest.fail("Invalid feedback reached the policy")

    rig = Bench()
    rig.measured[3] = 500
    session = loop(rig, policy=Predictor())
    with pytest.raises(Stop, match="range"):
        session.step()
    assert session.closed and not rig.commands
