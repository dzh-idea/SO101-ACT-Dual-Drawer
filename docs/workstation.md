# From workstation setup to a supervised trial

Use the [Windows instructions](../README.md) for the tested CPU path. The Linux and hardware commands below are a commissioning guide for a compatible bench. This release was not exercised on a live arm or an RTX 4090.

## Linux training environment

The [Ubuntu dependency list](../requirements-ubuntu.lock) targets x86-64, CPython 3.12 and CUDA 12.6 wheels. It was resolved for Linux and remains to be tested on a target workstation. Use a compatible NVIDIA driver and install the Python development headers, C compiler, Linux input headers, FFmpeg shared libraries and appropriate RealSense permissions. The two source dependencies are `evdev` 1.9.2 and `feetech-servo-sdk` 1.0.0. Tk is optional for desktop preview and replay.

Run in Bash from the repository root with a fresh environment. Do not combine the Windows and Ubuntu dependency lists.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1+cu126 torchvision==0.24.1+cu126 torchcodec==0.9.1+cu126
python -m pip install -r requirements-ubuntu.lock
python -m pip install --no-deps .
python -m pip check
python scripts/verify.py --full
drawer doctor --gpu
```

The full verifier uses CPU only. The separate GPU check reports the visible device, memory, CUDA version and RTX 4090 matching result, and executes a small tensor calculation.

## Configure a session

```bash
mkdir -p private
cp -n configs/task.example.json private/task.json
cp -n configs/control.example.json private/control.json
cp -n configs/hardware.example.json private/hardware.json
```

Set one distinct object per drawer under `assignments`. `placement_order` specifies both objects, and `closure_order` independently orders the two drawers. Both placements precede both closures. The dataset and checkpoint carry this task description. Changing its text cannot teach a saved policy a new sequence.

Follow the [hardware guide](hardware.md) to bind each controller, back up calibration, verify travel and check the camera. Review the [control example](../configs/control.example.json) before any live use. Its values are starting points specific to this implementation.

- `max_relative_target` limits the difference from the current measured follower position. `max_sent_step` bounds the change from the last verified goal. The initial step uses the measured state. Short cycles tighten the step bound. Late cycles never relax it.
- The controller intersects both ranges with calibrated travel and checks again after quantization. Empty intersections and excessive `reject_error` stop the session. Arm channels use degrees and gripper deltas use percentage points.
- At 30 Hz, the example permits 40 ms of image–state skew, 85 ms from RGB arrival to completed write and 90 ms between control updates. A cycle shorter than one quarter of the nominal period also stops control. Check serial, camera and inference latencies on the target before enabling motion.
- The example wrist guard excludes the first and last 24 counts. A discontinuity over 228 counts, a mapping discrepancy or travel beyond the measured soft limit stops the session. The wrist never takes a modular shortcut across the encoder boundary.

## Live commands

**These examples can energize motors.** Confirm the installation and relative starting poses on site. Support the arm and payload, clear the workspace and provide an independent power cutoff. Torque removal can cause the arm to drop. Use the physical stop if any process, driver or bus stalls. Each live command requires a fresh interactive confirmation.

```bash
COMMON=(--hardware private/hardware.json --limits private/control.json --task private/task.json)
drawer teleop "${COMMON[@]}" --seconds 3 --live
drawer record private/capture "${COMMON[@]}" --seconds 30 --add 1 --live
```

After camera warm-up, `--seconds` sets an upper bound. The loop reserves time for the final frame and write. Ctrl+C or a `private/STOP` file requests a stop. A fault ends the session. Inspect the cause and verify the equipment before restarting. Released or disconnected devices can still move under gravity.

After shutdown, enter `s` to save a completed episode, `d` to discard it and exit, or `r` to discard it and request a new confirmed session. Failed drafts stay out of the dataset. Logs retain the fault context. `--add 1` appends one new episode. `--total 2` requests only enough to bring the total to two. Use at least two complete episodes to create separate training and holdout sets.

[Validate and export the journal](data.md), review entire trajectories, then follow the [ACT training guide](act.md). Read back held-out predictions before any trial. The original trained model is not distributed.

## Autonomous trials

Replace the example checkpoint with a trusted full model trained on validated leader data. Deployment checks the task, control frequency, image geometry and processors before accessing the bench. The policy warms up on blank inputs and resets its action queue. Only the follower and D435 are opened.

```bash
drawer deploy "${COMMON[@]}" --seconds 30 --checkpoint runs/drawer-a/checkpoints/010000 --layout 01 --live
drawer score private/attempts.csv
```

The deployment program appends a started attempt before control begins. Complete the corresponding CSV row after reviewing the run. A [blank assessment form](../configs/evaluation.example.csv) also supports manual scoring.

| Fields | Interpretation |
| --- | --- |
| `layout_id`, `attempt_id`, `started` | Initial arrangement, unique attempt within that arrangement and whether the run started |
| `item_1_correct`, `item_2_correct` | Each object reached its assigned drawer |
| `drawer_1_closed`, `drawer_2_closed` | Both drawers fully closed in the configured sequence |
| `order_ok`, `intervention` | Both placement and closure order were correct, and whether a person intervened |
| `failure_stage`, `evidence` | Failure stage if known and a private reference to the log or recording |

Use 1 for yes and 0 for no. Success requires both placements, both closures, correct order and no intervention. Every started attempt remains in the denominator. Incomplete outcomes contribute to `unresolved` and cannot count as successes. The rate is null when no attempts have started.
