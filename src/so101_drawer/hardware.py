"""SO-101 hardware boundary. Constructing a Rig or importing this file performs no I/O on devices."""

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns, time_ns

from .hardware_config import (
    Mapping,
    arms,
    axes,
    binding,
    calibration_path,
    camera_config,
    match_port,
    read_json,
)
from .hardware_camera import D435, preview
from .schema import JOINTS, UNITS


def _device(role, cfg):
    """Construct the pinned LeRobot classes without calling SO*.connect or configure."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    if version("lerobot") != "0.5.1" or version("feetech-servo-sdk") != "1.0.0":
        raise RuntimeError("require lerobot 0.5.1 and feetech-servo-sdk 1.0.0")
    controller, config = (
        (SO101Leader, SO101LeaderConfig) if role == "leader" else (SO101Follower, SO101FollowerConfig)
    )
    return controller(
        config(port=cfg["port"], id=cfg["id"], calibration_dir=cfg["calibration_dir"], use_degrees=True)
    )


def _register(bus, name):
    """SDK getData returns zero when a reply is unavailable. Reject that ambiguity."""
    raw = bus.sync_read(name, normalize=False)
    address, length = bus.model_ctrl_table["sts3215"][name]
    if set(raw) != set(JOINTS) or not all(
        bus.sync_reader.isAvailable(i, address, length) for i in range(1, 7)
    ):
        raise ConnectionError(f"partial reply for {name}")
    return raw


@contextmanager
def _open(role, cfg, mapping=None):
    from serial.tools.list_ports import comports

    match_port(cfg, comports())
    arm = _device(role, cfg)
    bus = arm.bus
    try:
        bus.connect()  # handshake verifies IDs, models and common firmware
        bus.port_handler.ser.write_timeout = 0.1
        if any(_register(bus, "Torque_Enable").values()):
            raise RuntimeError("support arm and verify all servos are off before use")
        if mapping is not None:
            if {
                k: asdict(c) for k, c in arm.calibration.items()
            } != mapping.calibration or not bus.is_calibrated:
                raise ValueError(f"{role}: local or device calibration mismatch")
            _position_mode(bus)
            mapping.decode(_register(bus, "Present_Position"))
        yield arm
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)  # avoid writes on inspection/failed handshake


def _position_mode(bus):
    if any(_register(bus, "Operating_Mode").values()):
        raise ValueError("require position mode 0 on all six joints")


def _guarded(method):
    @wraps(method)
    def checked(self, *args):
        if not self._active:
            raise RuntimeError("closed or faulted rig")
        try:
            return method(self, *args)
        except BaseException:
            self.stop()
            raise

    return checked


class Rig:
    """Single-use context for a locally confirmed run, owned by one control thread."""

    units = UNITS

    def __init__(self, config: Path, *, leader: bool):
        self._arms = arms(config)
        self._maps = {r: Mapping(cfg) for r, cfg in self._arms.items()}
        if self._maps["leader"].calibration == self._maps["follower"].calibration:
            raise ValueError("duplicated calibrations: verify independent arm identity")
        self._roles = ("follower", "leader") if leader else ("follower",)
        self._camera = camera_config(read_json(config)["camera"])
        self.binding = binding(self._arms["follower"], self._camera)
        self.width, self.height, self.fps = (self._camera[k] for k in ("width", "height", "fps"))
        self.ranges = self._maps["follower"].ranges
        self.resolution = tuple(a.tick for a in self._maps["follower"].axes)
        self._used = self._active = self._commanded = False
        self._previous = self._measured = None
        self._cancelled = self._deadline_ns = None
        self._stack = ExitStack()

    def __enter__(self):
        if self._used:
            raise RuntimeError("reconnection requires a new, confirmed session")
        self._used = True
        try:
            self._buses = {
                r: self._stack.enter_context(_open(r, self._arms[r], self._maps[r])).bus
                for r in self._roles
            }
            self._reader = self._stack.enter_context(D435(self._camera))
            self._active = True
            return self
        except BaseException:
            self._stack.close()
            raise

    def __exit__(self, *_):
        try:
            self.stop()
        finally:
            self._stack.close()

    def stop(self):
        """Latch first. Never retry a motion packet, including after failed readback."""
        self._active = False
        if self._commanded:
            bus = self._buses["follower"]
            try:
                bus.sync_write("Torque_Enable", dict.fromkeys(JOINTS, 0), normalize=False)
                if any(_register(bus, "Torque_Enable").values()):
                    raise RuntimeError("torque is still enabled")
                self._commanded = False
            except Exception as exc:
                raise RuntimeError("torque-off unconfirmed, use the independent power cutoff") from exc

    @_guarded
    def camera(self):
        if self._deadline_ns is None:
            return self._reader.read()[0]
        remaining = (self._deadline_ns - monotonic_ns()) / 1e9
        if remaining <= 0 or self._cancelled():
            raise TimeoutError("stopped or camera deadline expired")
        return self._reader.read(timeout=min(0.5, remaining))[0]

    def _observe(self, role):
        counts = _register(self._buses[role], "Present_Position")
        return self._maps[role].decode(counts), counts["wrist_roll"]

    @_guarded
    def state(self):
        self._sample_ns = monotonic_ns()
        values, wrist = self._observe("follower")
        self._measured = values.copy()
        return values, wrist

    @_guarded
    def leader(self):
        return self._observe("leader")

    def quantize(self, values):
        mapping = self._maps["follower"]
        return mapping.decode(mapping.encode(values))

    def set_interlock(self, cancelled, deadline_ns):
        self._cancelled, self._deadline_ns = cancelled, deadline_ns

    def _before_write(self):
        # The receiver can fail while ACT or a bus transaction is running.
        self._reader.check_health()
        now = monotonic_ns()
        if now - self._sample_ns > 2e9 / self.fps:
            raise TimeoutError("follower measurement expired before write")
        if self._cancelled is not None and (self._cancelled() or now > self._deadline_ns):
            raise RuntimeError("emergency stop or command deadline expired")

    @_guarded
    def send(self, values: list[float]) -> list[float]:
        mapping = self._maps["follower"]
        raw = mapping.encode(values)
        sent = mapping.decode(raw)
        bus = self._buses["follower"]
        if self._measured is None:
            raise RuntimeError("require a fresh state before every command")
        for reference in (self._measured, self._previous):
            if reference is not None and any(
                abs(a - b) > 20 for a, b in zip(reference, sent, strict=True)
            ):
                raise ValueError("driver jump exceeds 20 degrees or percentage points")
        self._measured = None
        _position_mode(bus)
        expected = 0 if self._previous is None else 1
        if set(_register(bus, "Torque_Enable").values()) != {expected}:
            raise RuntimeError("torque changed outside session")
        self._before_write()
        self._commanded = True  # a failed call might already have transmitted
        bus.sync_write("Goal_Position", raw, normalize=False)
        if _register(bus, "Goal_Position") != raw:
            raise ConnectionError("goal register readback mismatch")
        if self._previous is None and set(_register(bus, "Torque_Enable").values()) == {0}:
            # Some controllers auto-enable on a goal write. Never enable over a stale goal.
            self._before_write()
            bus.sync_write("Torque_Enable", dict.fromkeys(JOINTS, 1), normalize=False)
        if set(_register(bus, "Torque_Enable").values()) != {1}:
            raise RuntimeError("unexpected torque state")
        self._reader.check_health()
        if self._deadline_ns is not None and (self._cancelled() or monotonic_ns() > self._deadline_ns):
            raise TimeoutError("stopped or deadline expired during goal readback")
        self._previous = sent.copy()
        return sent


def _save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(content)
    print(path, "sha256", sha256(content).hexdigest())


def _backup(cfg):
    source = calibration_path(cfg)
    _save(source.parent / "backups" / f"{source.stem}-{time_ns()}.json", source.read_bytes())


def _calibrate(role, cfg):
    """Never feed a pre-existing JSON to LeRobot's write-or-recalibrate prompt."""
    dest = calibration_path(cfg)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("keep this calibration intact and choose a fresh ID")
    with TemporaryDirectory() as temp:
        fresh = dict(cfg, calibration_dir=Path(temp))
        with _open(role, fresh) as arm:
            old = {k: asdict(c) for k, c in arm.bus.read_calibration().items()}
            _save(
                dest.parent / "backups" / f"{dest.stem}-before-{time_ns()}.json",
                json.dumps(old, indent=2).encode(),
            )
            arm.calibrate()
            axes(read_json(arm.calibration_fpath))
            if not arm.bus.is_calibrated:
                raise RuntimeError("device calibration did not persist")
            _save(dest, arm.calibration_fpath.read_bytes())


def _inspect(role, cfg):
    with _open(role, cfg) as arm:
        _position_mode(arm.bus)
        if not arm.bus.is_calibrated:
            raise ValueError("calibration does not match servo registers")
        print("SHA256", sha256(arm.calibration_fpath.read_bytes()).hexdigest())
        print("Order", *JOINTS)
        for register in (
            "Phase",
            "P_Coefficient",
            "I_Coefficient",
            "D_Coefficient",
            "Max_Torque_Limit",
            "Protection_Current",
            "Overload_Torque",
        ):
            print(register, _register(arm.bus, register))
        for key, instruction in (
            ("neutral_counts", "physical zero, gripper closed"),
            ("positive_counts", "small positive displacement including opening"),
        ):
            input(f"Support the arm, manually set {instruction} and press Enter: ")
            counts = _register(arm.bus, "Present_Position")
            print(key, [counts[n] for n in JOINTS])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["ports", "check", "backup", "preview", "inspect", "calibrate"]
    )
    parser.add_argument("--config", type=Path, default=Path("private/hardware.json"))
    parser.add_argument("--role", choices=["leader", "follower"])
    parser.add_argument("--snapshot", type=Path, help="preview only: new PNG for headless machines")
    parser.add_argument("--live", action="store_true", help="request interactive device access")
    args = parser.parse_args(argv)
    if args.command in {"backup", "calibrate", "inspect"} and not args.role:
        parser.error("--role is required")
    if args.command == "check":
        rig = Rig(args.config, leader=True)
        for name, bounds, unit in zip(JOINTS, rig.ranges, UNITS, strict=True):
            print(name, bounds, unit)
        return
    if args.command == "backup":
        _backup(arms(args.config)[args.role])
        return
    if not args.live or not sys.stdin.isatty():
        parser.error("requires --live and an interactive terminal")
    target = args.role or ""
    if args.command in {"inspect", "calibrate"}:
        cfg = arms(args.config)[args.role]
        target = f"{args.role} {cfg['id']} {cfg['port']}"
    if args.command == "calibrate":
        print("WARNING: calibration writes servo registers. Support the arm. Check the power cutoff.")
    token = f"{args.command} {target}".strip()
    if input(f"On site, clear the work area. Type '{token}' to proceed: ") != token:
        parser.error("cancelled")
    if args.command == "ports":
        from serial.tools.list_ports import comports

        for port in comports():
            print(port.device, "serial_number", port.serial_number, "location", port.location)
        import pyrealsense2 as rs

        for device in rs.context().query_devices():
            print(device.get_info(rs.camera_info.name), device.get_info(rs.camera_info.serial_number))
    elif args.command == "preview":
        preview(read_json(args.config)["camera"], args.snapshot)
    elif args.command == "inspect":
        _inspect(args.role, cfg)
    else:
        _calibrate(args.role, cfg)


if __name__ == "__main__":
    main()
