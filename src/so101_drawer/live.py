"""Only user-confirmed sessions may open a rig. No reconnect or retry after a fault."""

import json
import sys
from time import monotonic_ns, sleep
from uuid import uuid4

from .control import Session, require
from .data import Store
from .evaluation import start_attempt


def confirm(mode, task, seconds):
    require(sys.stdin.isatty(), "local interactive terminal required")
    print(f"{mode} | {seconds:g} s maximum | {task}")
    print(
        "Support the arm against falling when torque turns off. Clear the workspace. "
        "Keep a physical power cutoff ready. Ctrl+C stops this session. "
        "Do not proceed if response time, calibration or travel is uncertain."
    )
    require(input(f"Type ENABLE {mode} to arm once > ") == f"ENABLE {mode}", "operator declined")


def _write(log, record):
    log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    log.flush()


def _capture(args, rig, session, ep, log, path):
    with rig:
        require(not args.stop_file.exists(), "stop requested during device startup")
        if args.mode == "deploy":
            attempt = start_attempt(args.table, args.layout, path)
            _write(log, dict(layout=args.layout, attempt=attempt))
        deadline = monotonic_ns() + int(args.seconds * 1e9)
        session.cancelled = lambda: args.stop_file.exists() or monotonic_ns() >= deadline
        for frame in range(max(1, int(args.seconds * rig.fps))):
            # Leave a complete acquisition budget at the end. Expiring mid-send
            # would correctly latch the controller and invalidate the entire draft.
            if frame and monotonic_ns() + session.limits.age + 1e9 / rig.fps >= deadline:
                break
            start = monotonic_ns()
            row = session.step(ep)
            _write(log, dict(frame=frame, **row))
            # The camera paces the loop. Avoid a burst after a delayed observation.
            wait = (start + int(0.8e9 / rig.fps) - monotonic_ns()) / 1e9
            if wait > 0:
                sleep(wait)


def run(args, limits, task):
    require(args.live, "locked: requires --live plus an on-site confirmation")
    require(limits.age / 1e9 + 1 / limits.fps <= args.seconds <= 300, "invalid session duration")
    from .hardware import Rig

    deploying, recording = args.mode == "deploy", args.mode == "record"
    policy = None
    rig = Rig(args.hardware, leader=not deploying)
    require(rig.fps == limits.fps, "control rate mismatch")
    if deploying:
        from .act import Runner

        policy = Runner(
            args.checkpoint,
            fps=rig.fps,
            width=rig.width,
            height=rig.height,
            device=args.device,
            binding=rig.binding,
        )
        require(policy.task == task, "task mismatch")
        # Warm up kernels on a blank observation before device access, then clear all state.
        policy.predict(bytes(rig.height * rig.width * 3), [0.0] * 6)
        policy.reset()
    count = 1
    if recording:
        store = Store(
            args.root,
            fps=rig.fps,
            width=rig.width,
            height=rig.height,
            task=task,
            source="leader",
            binding=rig.binding,
        )
        count = store.remaining(total=args.total, add=args.add)
        print(f"{store.count()} valid episodes, {count} requested")
    while count:
        require(not args.stop_file.exists(), "stop file present")
        confirm(args.mode, task, args.seconds)
        require(not args.stop_file.exists(), "stop file present")
        args.logs.mkdir(parents=True, exist_ok=True)
        path = args.logs / f"{args.mode}-{uuid4().hex}.jsonl"
        print(f"Diagnostics {path}")
        ep = None
        with path.open("x", encoding="utf-8") as log:
            session = Session(rig, limits, policy=policy, cancelled=args.stop_file.exists)
            _write(
                log,
                dict(
                    mode=args.mode,
                    task=task,
                    limits=vars(limits),
                    checkpoint=str(args.checkpoint) if deploying else None,
                ),
            )
            try:
                if recording:
                    ep = store.begin()
                    _write(log, dict(episode=ep.index))
                _capture(args, rig, session, ep, log, path)
                _write(log, dict(status="session ended"))
            except BaseException as error:
                if ep is not None:
                    ep.discard()
                _write(log, dict(fault=str(error), last=session.audit))
                raise
            finally:
                session.close()
        if not recording:
            break
        try:
            decision = input("After shutdown: save / discard and stop / retry [s/d/r] > ")
            if decision == "s":
                ep.save()
                count -= 1
            elif decision != "r":
                break
        finally:
            if not ep.published:
                ep.discard()
        if count:
            rig = Rig(args.hardware, leader=True)
            require(rig.binding == store.meta["binding"], "calibration or camera binding changed")
            require(
                (rig.fps, rig.width, rig.height)
                == tuple(store.meta[k] for k in ("fps", "width", "height")),
                "camera configuration changed",
            )
