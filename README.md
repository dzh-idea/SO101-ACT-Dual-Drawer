# Learning a two-drawer task with SO-101 and ACT

Can one arm learn to put two objects in separate drawers and push both drawers closed in order? We taught an SO-101 follower by moving a second arm as the leader. At deployment, an Action Chunking with Transformers (ACT) policy used a RealSense D435 color image, five joint angles and the gripper opening to predict the next sequence of targets.

**My contributions.** I co-led the two-person project at the Robotics Innovation Center, Beijing University of Chemical Technology. I calibrated the arms, integrated the D435 with LeRobot, built the synchronized recording pipeline and trained and deployed ACT. I tuned joint command limits during teleoperation and tested wrist wraparound offline.

**Historical hardware experiments · November–December 2026.** We collected 120 demonstrations and trained on an RTX 4090. The robot completed **9 of 10 trials**, one per initial arrangement. The original data, policy, calibration and trial logs are unavailable for this release. The CPU experiments below exercise the reconstructed software.

[Quick start](#quick-start) · [Animated replay](docs/replay.md) · [Hardware setup](docs/hardware.md) · [Trial protocol](docs/workstation.md) · [Engineering portfolio](https://github.com/dzh-idea)

## Which action should ACT learn?

A human can move the leader farther in one frame than the follower should travel. Recording the raw request would teach the policy to repeat a command the controller had to change. The recorder stores the request, measured state and quantized goal separately. **The action label is the goal read back from the follower's register.** Subsequent position measurements show how the mechanism responded.

![Simulated elbow commands stay within the admissible range when the ACT prediction changes abruptly](docs/assets/replay.png)

*CPU simulation, one held-out episode.* At 100 ms the raw elbow prediction jumps by about 11°. The controller limits the largest command step in this trace to 1.93°. The green band combines joint travel, measured-position error and step limits. [Replay the animation and regenerate the plot](docs/replay.md).

## Quick start

From a checkout, run the first check with Python 3.12 or later. It uses the standard library and synthetic observations. If pytest is installed, it also runs the base tests.

```bash
git clone https://github.com/dzh-idea/SO101-ACT-Dual-Drawer.git
cd SO101-ACT-Dual-Drawer
python scripts/verify.py
```

Expect a 12-frame recording, matching playback, wrist fault checks and a final `PASS | offline smoke only` line. The check requires no network after cloning and opens no devices.

### Run ACT on a CPU

Use 64-bit CPython 3.12 on Windows. From the project root in PowerShell, install the [pinned environment](requirements-windows.lock) from a package index or local mirror.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-windows.lock
python -m pip install --no-deps .
python -m pip check
drawer doctor
python scripts/verify.py --full
```

If PowerShell blocks activation, skip that line and call `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\drawer.exe` directly. For example, run `.\.venv\Scripts\python.exe scripts/verify.py --full`.

This checks LeRobot 0.5.1, PyTorch 2.9.1, dataset conversion, checkpoint loading, action queues, temporal ensembling and the control loop. It imports the SDK bindings without opening a camera or bus. [The offline workflow](.github/workflows/offline.yml) runs base checks on Linux and the full CPU suite on Windows.

To see predictions flow through the controller, use fresh output directories. The short run trains a reduced ACT network for 64 updates on synthetic data.

```powershell
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:HF_DATASETS_CACHE = ".cache/ds"
drawer simulate private/demo --episodes 8 --frames 24
python -m so101_drawer.data export private/demo private/v3
python -m so101_drawer.act train private/v3 private/act --config configs/act.replay.example.json
python -m so101_drawer.act inspect private/v3 private/act/checkpoints/000064
python -m so101_drawer.act dry-run private/v3 private/act/checkpoints/000064 --limits configs/control.example.json --trace private/early.jsonl
```

Check for `"source": "mock"`, 24 held-out frames, zero robot commands and `"task_success": null`. [Resume to 512 updates](docs/replay.md) to reproduce the figure. A short checkout path helps avoid Windows path limits. Set `SO101_TEST_CACHE` to a short writable directory if needed. On Windows the test suite checks whether the path can fit a dataset lock and a checkpoint. If necessary it uses a temporary subdirectory of `.cache` or the system temp directory. For your own training runs, choose a short output path.

## How the parts fit together

```mermaid
flowchart TD
    L["SO-101 leader"] -->|Demonstration target| C["Shared controller<br/>Timing, travel, wrist and step checks"]
    D["D435 RGB frame and timestamp"] --> C
    S["Measured follower joints"] --> C
    C -->|Quantized goal| B["Feetech bus"]
    B --> F["SO-101 follower"]
    F --> S
    B -->|Goal readback| J["Demonstration journal"]
    D --> J
    S --> J
    J --> V["Validation and LeRobot v3 export"]
    V --> A["ACT training<br/>Episode split and normalization"]
    A -->|Checkpoint| I["ACT inference"]
    S --> I
    D --> I
    I -->|Six predicted targets| C
    V -->|Offline holdout| R["Recorded observations and timing"]
    R --> I
    C -->|Dry run only| T["Simulated commands and trace"]
```

A session uses either the leader or ACT. Dry runs replay recorded observations, simulate the writes and save a per-frame trace. The controller uses degrees for the five arm joints and percent open for the gripper. A missing sampling interval clears pending ACT actions. A missed deadline, receiver failure or failed goal readback ends the session.

## Current software validation

| Experiment | Observation | Scope |
| --- | --- | --- |
| [Simulation results](docs/replay.md) | Elbow prediction RMSE fell from 15.40° at update 64 to 1.93° at update 512. | The same 24 frames from one of eight synthetic episodes, held out from training. |
| [Offline replay](docs/replay.md#external-single-drawer-reference) | A separate trained ACT model produced six finite outputs for each of 244 paired two-camera observations. | One training episode from a public single-drawer dataset. The camera layout differs and the gripper units are unverified. |
| [Fault injection](tests/test_continuity.py) | A gap in either clock invalidates the current action chunk, even when frame numbers remain consecutive. | Simulated host and camera clocks, with separate tests for queue and temporal ensemble faults. |
| [Wrist and command limits](docs/replay.md#command-limits) | Forward and reverse wrap, abrupt changes and boundary jitter trigger a latched stop. | Software fault injection and simulated encoder counts. |

**Hardware validation pending.** This release has issued zero physical commands in testing. The next bench checks are camera pose, servo calibration, timing under load and independent stop behavior. A successful [trial](docs/workstation.md#autonomous-trials) requires both placements and both closures in order, without intervention.

## Engineering guide

| Area | Implementation and setup |
| --- | --- |
| Recorded data | [Journal, curation and synchronization](docs/data.md) · [LeRobot adapter](src/so101_drawer/data_lerobot.py) |
| Policy | [Training, resume and normalization](docs/act.md) · [ACT code](src/so101_drawer/act.py) |
| Control | [Joint limits](src/so101_drawer/control.py) · [Recorded-time replay](src/so101_drawer/replay_control.py) · [Tests](tests) |
| Bench setup | [Calibration and D435](docs/hardware.md) · [Hardware example](configs/hardware.example.json) · [Task order](configs/task.example.json) |
| Workstation | [Linux setup, live sessions and scoring](docs/workstation.md) · [Control parameters](configs/control.example.json) |

**Before any powered session**, support the arm and load, clear the workspace and keep an independent power cutoff within reach. Device commands require explicit opt-in and on-site confirmation. Torque release can let the arm fall. Software checks cannot guarantee a stop during a driver or USB failure.

## Acknowledgments and terms

This project uses [LeRobot](https://github.com/huggingface/lerobot/tree/v0.5.1) and its implementation of [ACT by Zhao et al.](https://arxiv.org/abs/2304.13705). [Third-party notices](THIRD_PARTY_NOTICES.md) cover dependencies and the optional external replay. No project-wide license is granted.
