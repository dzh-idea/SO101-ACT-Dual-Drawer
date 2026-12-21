# SO-101 · Two-drawer manipulation with ACT

[简体中文](README.zh-CN.md) · [Test results](reports/acceptance.md) · [Hardware](docs/hardware.md) · [Data format](docs/data.md) · [Policy training](docs/act.md)

A single SO-101 follower must place two objects in their assigned drawers and then push the drawers closed in order. A human moves the red leader arm during demonstrations. At inference time, an Action Chunking with Transformers (ACT) policy takes over, using front-facing RealSense D435 RGB images and the yellow follower's joint state.

```mermaid
flowchart LR
    Leader[Leader during recording] --> Guard[Joint limits and wrist checks]
    Policy[ACT during deployment] --> Guard
    Guard --> Goal[Quantized goal]
    Goal --> Arm[SO-101 follower]
    Arm -->|Joint feedback| Guard
    Arm -->|Goal register readback| Log[Episode journal]
    RGB[D435 RGB and host timestamps] --> Log
    Log --> Data[LeRobot v3 dataset]
    Data --> Train[ACT training]
    Train --> Policy
```

## Results

| Experiment | Observations |
| --- | --- |
| Original hardware project | 120 demonstrations, ACT training on an RTX 4090 and deployment on the follower. **9 of 10 full tasks succeeded** across ten initial object arrangements, one trial each. |
| Offline reproduction | **131 software tests passed** on Windows x64. The 125 base tests cover control, capture, fault handling and scoring. Six integration tests exercise LeRobot 0.5.1, video codecs, SDK classes and a small CPU training run. |
| Held-out evaluation | A separate installed-package check trained for two optimization steps on synthetic data and evaluated two held-out episodes, ten frames in total. It checked per-joint error metrics and episode separation. |

The hardware result is the author's record of the original project. This implementation uses synthetic inputs for offline verification. The historical episodes, calibration, trial logs and trained checkpoint are outside this repository. The tests do not reproduce the hardware success rate.

## Quick start

```bash
git clone https://github.com/dzh-idea/SO101-ACT-Dual-Drawer.git
cd SO101-ACT-Dual-Drawer
```

Run from the repository root. The smoke check needs Python 3.12+ and no external packages. It records a simulated 12-frame episode, validates and replays it, compares two control limits and checks that the scoring template is empty.

```bash
python scripts/verify.py
```

For the 125 base tests and a fresh control plot, use an isolated environment. These commands do not open a camera or a servo port.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python scripts/verify.py
drawer compare --output private/analysis-01
python scripts/plot_response.py private/analysis-01
drawer score reports/evaluation.template.csv
```

Open `private/analysis-01/response.svg` to see the comparison. Pick a new output directory for subsequent runs.

<details>
<summary>Windows PowerShell · full offline suite with LeRobot and CPU training</summary>

Use CPython 3.12 x64. The first installation requires a package index or a mirror. The verification script disables online model access, experiment tracking and GPU use during the tests.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock
& .\.venv\Scripts\python.exe -m pip install --no-deps -e .
& .\.venv\Scripts\python.exe scripts/verify.py --full
```

The suite checks LeRobotDataset image and H.264 round trips, ACT optimization, checkpoint save and reload, inference and resume. For deep paths, set `SO101_TEST_CACHE` to a short writable directory if Windows reports error 206.

</details>

## Why track three joint values?

A requested angle can change before it reaches the motor. The [controller](src/so101_drawer/control.py) limits the goal relative to the measured position and limits its step from the last sent goal. It then converts the goal into encoder ticks and checks the result again.

For new recordings, the training label is the goal verified by register readback. The raw request and measured joint position are kept separately. Readback confirms the goal register value. A later observation is needed to establish physical motion.

![Synthetic elbow step responses at 30 Hz for 3-degree and 15-degree relative position limits](reports/offline/response.svg)

In this [synthetic comparison](reports/offline/summary.json), the first step reached 90% in 733 ms at 3° and 167 ms at 15°. The larger limit also increased the maximum step. The comparison isolates one limit by disabling the adjacent-goal cap and hardware quantization. **Do not transfer these limits to hardware.** The [wrist trace](reports/offline/wrist.csv) separately records blocked wraparound requests.

## From demonstration to evaluation

1. Configure the [workstation](docs/workstation.md) and [task mapping](configs/task.example.json). Object names, assignments and sequence are configurable.
2. Bind each device in a private copy of the [hardware template](configs/hardware.example.json). Follow the [calibration guide](docs/hardware.md) and keep calibration, serial numbers and recordings outside version control.
3. [Validate and export](docs/data.md) paired images, actions and feedback into a fresh LeRobot dataset.
4. [Train ACT](docs/act.md) using episode-level splits and training-only statistics. Inspect held-out observations and reset the policy queue between episodes.
5. Log every started attempt in a private copy of the [evaluation template](reports/evaluation.template.csv). A success requires both placements and both closures in order without intervention.

Physical operation requires explicit opt-in and on-site confirmation. Keep an independent power cutoff available and support the arm against falling when torque is removed. A fault latches the session. The software does not automatically reconnect or return the arm to a pose.

[Implementation map](docs/inventory.md) · [Upstream components and licenses](references/sources.md) · [Offline test details](reports/acceptance.md)

## Rights

The original code is published for inspection without an open-source license. External dependencies and referenced projects retain their respective licenses.
