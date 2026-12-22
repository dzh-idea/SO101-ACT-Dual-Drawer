"""All six-axis and device identity fixtures here are invented and offline."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from so101_drawer import hardware as hw
from so101_drawer.hardware_camera import D435
from so101_drawer.hardware_config import arms, axes, calibration_path, match_port
from so101_drawer.schema import JOINTS, IMAGE_KEY

TEMPLATE = Path(__file__).parents[1] / "configs/hardware.example.json"


@pytest.fixture
def local(tmp_path):
    config = hw.read_json(TEMPLATE)
    config["camera"]["serial_number_or_name"] = "0000"
    for i, name in enumerate(("leader", "follower"), 1):
        calibration = {
            joint: dict(id=n, drive_mode=0, homing_offset=i, range_min=1000, range_max=3000)
            for n, joint in enumerate(JOINTS, 1)
        }
        calibration["wrist_roll"].update(range_min=0, range_max=4095)
        c = config[name]
        blob = json.dumps(calibration).encode()
        c.update(
            port=f"COM{i}",
            match={"location": f"1-{i}"},
            calibration_sha256=sha256(blob).hexdigest(),
            neutral_counts=[2000] * 4 + [2047, 1000],
            positive_counts=[2100] * 4 + [2147, 1100],
            wrist_limit_deg=120,
        )
        dest = tmp_path / c["calibration_dir"] / (c["id"] + ".json")
        dest.parent.mkdir(parents=True)
        dest.write_bytes(blob)
    path = tmp_path / "hardware.json"
    path.write_text(json.dumps(config))
    return path


@pytest.mark.parametrize(
    "role,key,value",
    [
        ("leader", "port", "com2"),
        ("leader", "port", r"\\.\COM2"),
        ("leader", "type", "so100_leader"),
        ("leader", "use_degrees", False),
        ("leader", "calibration_dir", "calibration/follower"),
        ("leader", "id", "so101_yellow_follower"),
        ("leader", "calibration_sha256", ""),
        ("leader", "match", {"location": "1-2"}),
        ("leader", "positive_counts", [1900] * 4 + [2048, 1100]),
        ("follower", "neutral_counts", [2000] * 4 + [0, 1000]),
        ("follower", "wrist_limit_deg", 180),
        ("follower", "positive_counts", []),
        ("camera", "image_key", "observation.images.wrist"),
        ("camera", "color_mode", "bgr"),
        ("camera", "fps", -1),
        ("camera", "serial_number_or_name", "D435"),
    ],
)
def test_block_misconfigured_rig(local, role, key, value):
    config = hw.read_json(local)
    config[role][key] = value
    local.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        hw.Rig(local, leader=False)


def test_usb_binding(local):
    cfg = arms(local)["leader"]
    port = SimpleNamespace(device="COM1", location="1-1")
    match_port(cfg, [port])
    with pytest.raises(ValueError):
        match_port(cfg, [port, port])
    port.location = "1-2"
    with pytest.raises(ValueError):
        match_port(cfg, [port])


@pytest.mark.parametrize("change", ["camera", "wrist", "calibration"])
def test_capture_and_prediction_require_same_binding(local, change):
    from so101_drawer.replay_control import RecordedRig

    initial = hw.Rig(local, leader=True)
    assert initial.binding == hw.Rig(local, leader=False).binding
    recording = dict(
        fps=initial.fps,
        width=initial.width,
        height=initial.height,
        source="leader",
        binding=initial.binding,
    )
    offline = RecordedRig(recording, local)
    assert offline.ranges == initial.ranges
    assert offline.quantize([0.01, 0.0, -1.0, 0, 2.0, 2.34]) == initial.quantize(
        [0.01, 0.0, -1.0, 0, 2.0, 2.34]
    )
    config = hw.read_json(local)
    if change == "camera":
        config["camera"]["serial_number_or_name"] = "0001"
    elif change == "wrist":
        config["follower"]["wrist_limit_deg"] -= 1
    else:
        path = calibration_path(arms(local)["follower"])
        mapping = hw.read_json(path)
        mapping["shoulder_pan"]["homing_offset"] += 1
        path.write_text(json.dumps(mapping))
        config["follower"]["calibration_sha256"] = sha256(path.read_bytes()).hexdigest()
    local.write_text(json.dumps(config))
    assert hw.Rig(local, leader=False).binding != initial.binding
    with pytest.raises(ValueError, match="binding"):
        RecordedRig(recording, local)


@pytest.mark.parametrize(
    "key,value",
    [
        ("drive_mode", 1),
        ("id", 4),
        ("homing_offset", 2048),
        ("range_max", 4094),
        ("range_min", -1),
        ("range_min", False),
    ],
)
def test_wrist_calibration(local, key, value):
    calibration = hw.read_json(calibration_path(arms(local)["leader"]))
    calibration["wrist_roll"][key] = value
    with pytest.raises(ValueError):
        axes(calibration)


def test_backup_and_no_clobber(local):
    cfg = arms(local)["leader"]
    path = calibration_path(cfg)
    hw.main(["backup", "--config", str(local), "--role", "leader"])
    (backup,) = (path.parent / "backups").glob("*.json")
    assert backup.read_bytes() == path.read_bytes()
    with pytest.raises(FileExistsError):
        hw._calibrate("leader", cfg)


@pytest.mark.parametrize("command", ["ports", "preview", "calibrate", "inspect"])
def test_no_implicit_hardware(command, local):
    with pytest.raises(SystemExit) as ex:
        hw.main([command, "--config", str(local), "--role", "leader"])
    assert ex.value.code == 2


def test_explicit_live_still_requires_local_confirmation(local, monkeypatch):
    monkeypatch.setattr(hw.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    monkeypatch.setattr(hw, "_inspect", lambda *args: pytest.fail("no device access"))
    with pytest.raises(SystemExit):
        hw.main(["inspect", "--live", "--config", str(local), "--role", "leader"])


class FakeBus:
    registers = ("Goal_Position", "Torque_Enable", "Present_Position", "Operating_Mode")
    model_ctrl_table = {"sts3215": dict.fromkeys(registers, (0, 2))}

    def __init__(self):
        self.raw = {k: dict.fromkeys(JOINTS, 0) for k in self.registers}
        self.raw["Present_Position"] = dict(zip(JOINTS, [2000] * 4 + [2047, 1000], strict=True))
        self.calls = []
        self.sync_reader = SimpleNamespace(isAvailable=lambda *args: True)
        self.lose_write = False

    def sync_read(self, key, *, normalize):
        assert normalize is False
        return self.raw[key].copy()

    def sync_write(self, key, values, *, normalize):
        assert normalize is False
        self.calls.append(key)
        if not self.lose_write:
            self.raw[key] = values.copy()


@pytest.fixture
def stand(monkeypatch, local):
    bus = FakeBus()

    @contextmanager
    def fake_open(role, cfg, mapping):
        yield SimpleNamespace(bus=bus)

    @contextmanager
    def fake_camera(cfg):
        yield D435(cfg)

    monkeypatch.setattr(hw, "_open", fake_open)
    monkeypatch.setattr(hw, "D435", fake_camera)
    rig = hw.Rig(local, leader=True)
    return rig, bus


def test_final_ticks_and_shutdown(stand):
    rig, bus = stand
    with rig:
        state, wrist = rig.state()
        assert state == rig.leader()[0]
        assert wrist == 2047 and state[4] == pytest.approx(-180 / 4095)
        goal = [0.01, 0.0, -1.0, 0, 2.0, 2.34]
        accepted = rig.send(goal)
        assert accepted == rig.quantize(goal)
        expected = dict(zip(JOINTS, [2000, 2000, 1989, 2000, 2070, 1047], strict=True))
        assert bus.raw["Goal_Position"] == expected
        assert accepted[-1] == pytest.approx(2.35)
    assert not any(bus.raw["Torque_Enable"].values())
    with pytest.raises(RuntimeError):
        rig.send(goal)
    with pytest.raises(RuntimeError):
        with rig:
            pytest.fail("must require a fresh session")


def test_control_reaches_mocked_driver_with_quantized_limited_target(stand, monkeypatch):
    from so101_drawer.control import Limits, Session

    rig, bus = stand
    start = 1_000_000_000
    monkeypatch.setattr(hw, "monotonic_ns", lambda: start)
    with rig:
        leader = FakeBus()
        rig._buses["leader"] = leader
        leader.raw["Present_Position"]["elbow_flex"] += 100
        sample = (bytes(rig.width * rig.height * 3), 77, start, 2.3, "device")
        rig._reader.latest = (sample, None)
        limits = Limits.load(TEMPLATE.with_name("control.example.json"))
        session = Session(rig, limits, clock=lambda: start)
        row = session.step()
        assert row["sent"] and row["raw"][2] > 8
        assert 0 < row["action"][2] <= 2
        assert bus.raw["Goal_Position"]["wrist_roll"] == row["goal_wrist_tick"]
        assert rig._maps["follower"].decode(bus.raw["Goal_Position"]) == row["action"]
        assert leader.calls == []
        session.close()


@pytest.mark.parametrize(
    "fault",
    [
        "nan",
        "jump",
        "wrap",
        "mode",
        "lost",
        "missing",
        "timeout",
        "cancelled",
        "expired",
        "power",
        "duplicate",
        "receiver",
    ],
)
def test_latch_and_reject_after_driver_fault(stand, fault):
    rig, bus = stand
    with rig:
        goal, _ = rig.state()
        rig.send(goal)
        if fault != "duplicate":
            rig.state()
        if fault == "nan":
            goal[1] = float("nan")
        elif fault == "jump":
            goal[4] = 115
        elif fault == "wrap":
            goal[4] = -180
        elif fault == "mode":
            bus.raw["Operating_Mode"]["wrist_roll"] = 1
        elif fault == "lost":
            goal[3] = 1
            original = bus.sync_write

            def lose_only_goal(key, values, *, normalize):
                bus.lose_write = key == "Goal_Position"
                original(key, values, normalize=normalize)

            bus.sync_write = lose_only_goal
        elif fault == "missing":
            del bus.raw["Operating_Mode"]["wrist_roll"]
        elif fault == "timeout":
            rig._sample_ns -= 1_000_000_000
        elif fault == "cancelled":
            rig.set_interlock(lambda: True, hw.monotonic_ns() + 1_000_000_000)
        elif fault == "expired":
            rig.set_interlock(lambda: False, hw.monotonic_ns() - 1)
        elif fault == "power":
            bus.raw["Torque_Enable"]["shoulder_pan"] = 0
        elif fault == "receiver":
            rig._reader.error = RuntimeError("disconnect")
        with pytest.raises((RuntimeError, ValueError, OSError)):
            rig.camera() if fault == "receiver" else rig.send(goal)
        with pytest.raises(RuntimeError):
            rig.send([0] * 6)
        assert bus.calls.count("Goal_Position") == (2 if fault == "lost" else 1)
        assert not any(bus.raw["Torque_Enable"].values())


def test_expired_camera_budget_latches_before_waiting(stand):
    rig, bus = stand
    with rig:
        rig.send(rig.state()[0])
        rig.set_interlock(lambda: False, hw.monotonic_ns() - 1)
        with pytest.raises(TimeoutError, match="camera deadline"):
            rig.camera()
        assert not rig._active and not any(bus.raw["Torque_Enable"].values())


@pytest.mark.parametrize(
    "failure", ["before_goal", "stop", "Goal_Position", "Torque_Enable", "next_goal"]
)
def test_receiver_failure_between_sample_and_bus_readback(stand, failure, monkeypatch):
    rig, bus = stand
    monkeypatch.setattr(hw, "monotonic_ns", lambda: 1_000_000_000)
    with rig:
        if failure == "next_goal":
            rig.send(rig.state()[0])
            bus.calls.clear()
        goal = rig.state()[0]
        if failure == "stop":
            rig._reader.stop.set()
        elif failure in ("before_goal", "next_goal"):
            rig._reader.error = ConnectionError("mock receiver failed during inference")
        else:
            write = bus.sync_write

            def fail_after_write(key, values, *, normalize):
                write(key, values, normalize=normalize)
                if key == failure and any(values.values()):
                    rig._reader.error = ConnectionError("mock receiver failed during transmission")

            bus.sync_write = fail_after_write
        with pytest.raises(RuntimeError, match="D435 receiver stopped"):
            rig.send(goal)
        assert not rig._active and not any(bus.raw["Torque_Enable"].values())
        assert (
            bus.calls
            == {
                "stop": [],
                "before_goal": [],
                "next_goal": ["Torque_Enable"],
                "Goal_Position": ["Goal_Position", "Torque_Enable"],
                "Torque_Enable": ["Goal_Position", "Torque_Enable", "Torque_Enable"],
            }[failure]
        )
        with pytest.raises(RuntimeError, match="faulted"):
            rig.send(goal)


def test_atomic_frame(local):
    camera = D435(hw.read_json(local)["camera"])
    sample = (b"\x01\x02\x03", 2, 777, 12.3, "hardware_clock")
    camera.latest = (sample, None)
    assert camera.read()[0] == sample
    with pytest.raises(TimeoutError):
        camera.read(timeout=0)


def test_silent_receiver_exit_is_a_fault(local):
    camera = D435(hw.read_json(local)["camera"])
    camera.thread = SimpleNamespace(is_alive=lambda: False)
    with pytest.raises(RuntimeError, match="receiver stopped"):
        camera.check_health()


def test_closed_camera_never_returns_cached_frame(local):
    camera = D435(hw.read_json(local)["camera"])
    camera.latest = ((b"rgb", 1, 0, 0.0, "hardware_clock"), None)
    camera.pipe = SimpleNamespace(stop=lambda: None)
    camera.__exit__()
    with pytest.raises(RuntimeError, match="stopped"):
        camera.read(timeout=0)


def test_shutdown_joins_receiver_even_if_camera_driver_fails(local):
    camera = D435(hw.read_json(local)["camera"])
    joined = []

    def fail():
        raise RuntimeError("USB disconnected")

    camera.pipe = SimpleNamespace(stop=fail)
    camera.thread = SimpleNamespace(
        is_alive=lambda: not joined, join=lambda timeout: joined.append(timeout)
    )
    with pytest.raises(RuntimeError, match="USB disconnected"):
        camera.__exit__()
    assert joined == [2]


@pytest.mark.integration
def test_pinned_classes_without_connecting(local):
    pytest.importorskip("lerobot")
    pytest.importorskip("scservo_sdk")
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig

    camera = hw.read_json(local)["camera"]
    assert camera.pop("image_key") == IMAGE_KEY
    kind = camera.pop("type")
    assert RealSenseCameraConfig(**camera).type == kind
    for role, cfg in arms(local).items():
        # Constructor loads the local JSON. Never open the bus or create an SDK pipeline.
        arm = hw._device(role, cfg)
        assert not arm.bus.is_connected
        assert tuple(arm.bus.motors) == JOINTS
        mapping = hw.Mapping(cfg)
        for raw in [1500, 2047, 2048, 2999]:
            expected = arm.bus._normalize(dict.fromkeys(range(1, 7), raw))
            values = mapping.decode(dict.fromkeys(JOINTS, raw))
            assert list(expected.values()) == pytest.approx(values)
            assert mapping.encode(values) == dict.fromkeys(JOINTS, raw)
