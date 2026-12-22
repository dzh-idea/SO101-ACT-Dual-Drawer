# SO-101 and RealSense D435 setup

[SO-101 setup in LeRobot](https://github.com/huggingface/lerobot/blob/v0.5.1/docs/source/so101.mdx) · [SO-ARM100 hardware](https://github.com/TheRobotStudio/SO-ARM100) · [Hardware example](../configs/hardware.example.json)

This guide covers future supervised commissioning. The release tests run offline. The red arm provides demonstration targets and the yellow follower moves the objects. Autonomous sessions open the follower and D435 only. Both local calibration records are still checked.

## Before powering the bench

Check the build revision, controller supply, servo wiring, gripper and wrist cable clearance against the hardware documentation. Each bus expects six STS3215 servos with IDs 1–6 at 1 Mbps. This application does not assign IDs. Close any other process using the serial ports or camera.

**Support the arm and any payload, clear the workspace and keep an independent physical power cutoff accessible.** A goal write can initiate motion. Torque release can allow the arm to fall. Software deadlines cannot guarantee a response during a USB, driver or operating system stall. Stop independently if the controller becomes unresponsive or torque release cannot be verified.

Use the [workstation environment](workstation.md). These examples assume Bash and a local terminal at the repository root.

```bash
mkdir -p private
cp -n configs/hardware.example.json private/hardware.json
python -m so101_drawer.hardware --help
```

Help, `check` and `backup` use local files only. Commands that touch devices require `--live` and an exact interactive confirmation. Keep controller identities, calibration, images and logs in the ignored `private/` directory.

## Bind devices

```bash
python -m so101_drawer.hardware ports --live
```

Identify one controller at a time and check its physical label. Set each `port` to its actual serial endpoint, a stable Linux device alias or a Windows COM port. Give each controller a distinct `id`, port, USB identity and `calibration_dir`. Set exactly one `match` field, preferably a unique `serial_number`. If only USB `location` is available, retain the same cable and socket assignment and recheck after reconnecting. Location alone cannot detect swapped boards of the same model.

Set `camera.serial_number_or_name` to the D435's numeric serial string, preserving leading zeros. Preview can run independently of the arms. Choose a desktop view or a new PNG file.

```bash
python -m so101_drawer.hardware preview --live
python -m so101_drawer.hardware preview --live --snapshot private/d435-check.png
```

The window requires Tk. Press Esc to exit. The example requests 640 × 480 RGB8 at 30 Hz under `observation.images.front`. Verify the model, colors, field of view, exposure and occlusions across both drawers, the objects and the gripper. The reader rejects an unexpected device or substituted stream profile. For a failed profile check, inspect USB bandwidth, permissions, device ownership and supported modes. Optional `use_depth` asks for matching Z16 frames and supplies a grayscale preview only. The policy and journal consume RGB.

[Camera acquisition](../src/so101_drawer/hardware_camera.py) uses LeRobot's camera configuration with the [RealSense SDK](https://github.com/realsenseai/librealsense/tree/v2.56.5). The receiving thread captures host monotonic time on return from the SDK and copies pixels, device timestamp, clock domain and frame number from the same color frame. Arrival time includes transport and scheduling delay. A slow consumer may skip frame numbers. The reader allows up to 0.5 s for a fresh frame after startup, subject to the shorter active control deadline.

## Calibrate or reuse existing calibration

Each `calibration_dir` is relative to the configuration file and holds its own `<id>.json`. Back up existing files before inspecting them. Skip recalibration when the existing mapping remains valid.

```bash
python -m so101_drawer.hardware backup --role leader
python -m so101_drawer.hardware backup --role follower
```

Backups are timestamped in an adjacent `backups/` directory. **Calibration writes device registers.** Run the next commands only when necessary, one arm at a time, with new IDs and writable calibration directories. Confirm the role before each run.

```bash
python -m so101_drawer.hardware calibrate --role leader --live
python -m so101_drawer.hardware calibrate --role follower --live
```

The adapter saves the current device calibration fields before calling LeRobot's calibration method. It refuses an existing destination. Align both wrists to the same physical reference and avoid forcing stops or cables. The single-turn wrist maps counts 0–4095. Measure actual clearance independently. If interrupted, inspect the physical setup and registers before proceeding. No automatic restore is attempted.

```bash
python -m so101_drawer.hardware inspect --role leader --live
python -m so101_drawer.hardware inspect --role follower --live
```

Check position mode, phase, PID, torque and protection registers against the installed firmware and bench requirements. Normal startup does not call the follower's configuration writer. Set `use_degrees` to true and use the verified `drive_mode` of 0 required by this adapter. Record neutral and small positive manual displacements in this order.

| ID | Channel | Reference |
| --- | --- | --- |
| 1 | `shoulder_pan` | Calibrated midpoint, degrees |
| 2 | `shoulder_lift` | Calibrated midpoint, degrees |
| 3 | `elbow_flex` | Calibrated midpoint, degrees |
| 4 | `wrist_flex` | Calibrated midpoint, degrees |
| 5 | `wrist_roll` | Single-turn midpoint 2047.5 counts, degrees |
| 6 | `gripper` | 0% closed, 100% open |

- Put each calibration file's own digest in `calibration_sha256`. Keep the two files independent.
- `neutral_counts` has six raw readings with the gripper closed. Each decoded value must be within 5° or 5 percentage points of zero.
- `positive_counts` must increase each channel by 1–10° or 1–10 percentage points. Inspect assembly and offsets if a direction disagrees. The physical reference must be checked by the operator.
- Set `wrist_limit_deg` to the smaller usable travel in either direction after reserving mechanical and cable clearance. It must be positive and no greater than 160°. Bounds are rounded inward to whole counts. This software ceiling cannot establish safe travel on a particular bench.

Physical recordings carry a private digest of the follower ID, calibration digest, wrist travel limit and camera settings, including the configured camera identity. Changing any of those values blocks a mixed capture session and prevents loading that policy for motion. The digest cannot detect a shifted camera mount, a moved drawer or mechanical damage. Verify the scene and mechanism before every trial. A policy recorded before this binding was introduced remains suitable for compatible offline analysis only.

```bash
python -m so101_drawer.hardware check
python -m pytest -q tests/test_hardware.py
```

The first command prints the configured follower ranges and rejects the unbound example. Tests use fabricated identities and readings. With optional dependencies installed, they also instantiate the SDK classes without opening a bus.

## Motion and fault boundaries

The [adapter](../src/so101_drawer/hardware.py) verifies USB identity, bus response, servo models, calibration, position mode and torque state. It checks for a fresh measurement before each write. Its separate jump check is 20° or 20 percentage points relative to both measured and previously sent positions. The [controller](../src/so101_drawer/control.py) imposes the tighter configured bounds.

Commands go to raw goal registers. The adapter reads back goals and torque, since a group write alone does not confirm every servo. If all motors remain unpowered after a verified first goal, it explicitly enables torque after another deadline check. It checks the D435 receiver before each goal or torque-enable write and again after readback. The [fault tests](../tests/test_hardware.py) inject a receiver failure during each phase on a virtual bus. The serial write timeout is 100 ms. Readback adds latency and must be measured on site.

A fault or stop request after a write may leave a command on the bus. Treat the arm as potentially moving. The session latches off, excludes the failed frame and attempts torque release after a write. There is no automatic motion retry, homing or reconnection. Check the independent stop and actual arm position before any fresh confirmation.

Relevant field reports include [wrist zero alignment](https://github.com/huggingface/lerobot/issues/3193), [wraparound](https://github.com/huggingface/lerobot/issues/1255) and [goal bounds](https://github.com/huggingface/lerobot/issues/3585). These reports inform fault tests. They cannot characterize the behavior of every firmware revision.
