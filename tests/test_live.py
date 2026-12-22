"""Run the actual orchestration exclusively against the software bench."""

from pathlib import Path
import json
import pytest

from so101_drawer import act, hardware, live
from so101_drawer.bench import Bench
from so101_drawer.cli import main
from so101_drawer.control import Stop
from so101_drawer.data import Store
from so101_drawer.evaluation import score, task_description

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "configs/task.example.json"
COMMON = [
    "--limits",
    str(ROOT / "configs/control.example.json"),
    "--task",
    str(TASK),
    "--hardware",
    "never-real",
    "--seconds",
    "0.12",
]


class FakeRig(Bench):
    binding = "a" * 64

    def __init__(self, config, leader):
        super().__init__()
        self.has_leader = leader
        self.shutdown = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.shutdown = True


@pytest.fixture
def rigs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    instances = []

    def create(*a, **kw):
        obj = FakeRig(*a, **kw)
        instances.append(obj)
        return obj

    monkeypatch.setattr(hardware, "Rig", create)
    from so101_drawer.control import Session

    monkeypatch.setattr(live, "Session", lambda rig, c, **kw: Session(rig, c, clock=rig.clock, **kw))
    monkeypatch.setattr(live, "sleep", lambda seconds: None)
    monkeypatch.setattr(live, "confirm", lambda *args: None)
    return instances


def test_no_live(rigs):
    with pytest.raises(Stop, match="locked"):
        main(["teleop", *COMMON])
    assert not rigs


def test_interactive_gate(monkeypatch):
    monkeypatch.setattr(live.sys.stdin, "isatty", lambda: False)
    with pytest.raises(Stop):
        live.confirm("deploy", "test", 1)


def test_record_retry_resume(monkeypatch, rigs):
    answers = iter(["r", "s", "s"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    base = ["record", "capture", *COMMON, "--live"]
    main([*base, "--total", "1"])
    assert len(rigs) == 2 and Store.open("capture").count() == 1
    main([*base, "--total", "1"])
    assert not rigs[-1].commands
    main([*base, "--add", "1"])
    assert Store.open("capture").count() == 2
    assert all(r.shutdown for r in rigs if r.commands)


def test_deploy_fault_is_counted_before_prediction(monkeypatch, rigs):
    class TestRunner:
        task = task_description(TASK)

        def __init__(self, *a, **kw):
            self.n = 0

        def reset(self):
            self.n = 0

        def predict(self, rgb, state):
            if rgb[0]:
                raise ConnectionError("injected")
            return state

    monkeypatch.setattr(act, "Runner", TestRunner)
    with pytest.raises(ConnectionError):
        main(["deploy", *COMMON, "--live", "--layout", "L1", "--checkpoint", "dummy"])
    assert score(Path("private/attempts.csv"))["attempts"] == 1
    assert rigs[0].shutdown and not rigs[0].has_leader and not rigs[0].commands
    log = next(Path("private/logs").glob("*.jsonl"))
    assert json.loads(log.read_text().splitlines()[-1])["fault"] == "injected"


def test_stop_during_startup_prevents_attempt_and_first_goal(monkeypatch, rigs):
    class TestRunner:
        task = task_description(TASK)

        def __init__(self, *args, **kwargs):
            self.calls = []

        def reset(self):
            self.calls.clear()

        def predict(self, rgb, state):
            self.calls.append(rgb[0])
            return state

    def stop_during_setup(self):
        Path("private/STOP").touch()
        return self

    monkeypatch.setattr(act, "Runner", TestRunner)
    monkeypatch.setattr(FakeRig, "__enter__", stop_during_setup)
    with pytest.raises(Stop, match="stop requested during device startup"):
        main(["deploy", *COMMON, "--live", "--layout", "L1", "--checkpoint", "dummy"])
    assert not Path("private/attempts.csv").exists()
    assert rigs[0].shutdown and not rigs[0].commands
