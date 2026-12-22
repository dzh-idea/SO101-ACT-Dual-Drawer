# What happens after the policy predicts a goal?

[Project overview](../README.md) · [Action labels](data.md) · [Training and inference](act.md)

![Simulation of an ACT elbow prediction and the resulting bounded commands over 24 frames](assets/replay.gif)

*Simulation played in slow motion.* The cursor follows the recorded clock. The shaded interval is the intersection of three bounds on the next goal. The first uses calibrated travel. The second follows the measured position. The third follows the previous command. Quantization happens before the final range check.

The largest change in the raw elbow prediction occurs 100 ms into this episode, from 1.04° to 12.27°. The controller moves its target from 1.01° to 2.95°. A controller can limit the size of a commanded step even when the policy makes a poor prediction. That tells us nothing about whether an object reached a drawer.

## Reproduce the controller experiment

Complete the [Windows CPU setup and 64-step run](../README.md#run-act-on-a-cpu) first. The software bench generates eight 24-frame episodes at 30 Hz. Leader goals vary by episode. A first-order model moves halfway from the current position to each bounded target. Images are synthetic RGB patterns at 64 × 64 resolution. This exercise contains no contact physics or drawer geometry.

With seed 7, episodes 0–5 and 7 provide the 168 training frames. Episode 6 supplies 24 held-out frames. The [CPU plan](../configs/act.replay.example.json) predicts five targets at a time and consumes three before requesting another chunk. The same plan and split are retained on resume.

```powershell
python -m so101_drawer.data check private/v3
python -m so101_drawer.data replay private/v3 6
python -m so101_drawer.act evaluate private/v3 private/act/checkpoints/000064
python -m so101_drawer.act resume private/v3 private/act/checkpoints/000064 private/continued --steps 512
python -m so101_drawer.act infer private/v3 private/continued/checkpoints/000512 --episode 6 --frame 5
python -m so101_drawer.act evaluate private/v3 private/continued/checkpoints/000512
python -m so101_drawer.act dry-run private/v3 private/continued/checkpoints/000512 --limits configs/control.example.json --trace private/continued.jsonl
python scripts/plot_replay.py private/continued.jsonl private/plots --gif
```

Allow about 1.3 GB for the example checkpoints and optimizer states. The plotter writes `replay.png` and `replay.gif`. It accepts a single synthetic episode and rejects physical data. Check the [dry-run implementation](../src/so101_drawer/replay_control.py) for the trace schema.

| Quantity on episode 6 | 64 updates | 512 updates |
| --- | ---: | ---: |
| Raw elbow prediction RMSE | 15.398° | 1.932° |
| Raw gripper prediction RMSE | 13.795 percentage points | 2.680 percentage points |
| Frames with at least one limited target | 24 / 24 | 6 / 24 |
| Largest elbow command step | 1.934° | 1.934° |

These figures come from one CPU run on Windows with Python 3.12, LeRobot 0.5.1 and PyTorch 2.9.1. Numerical results can vary across processors. Prediction errors compare ACT's output with the recorded verified target before applying the replay controller. A target counts as limited if it changes by more than half an encoder increment. The reported step is the largest change between simulated commands, using the measured state as the starting reference.

The controller sees recorded states at every frame. Its simulated writes cannot affect the next observation. The timing checks use the recorded acquisition and write intervals. To measure wall-clock inference and bus latency, use a separately instrumented workstation and bench.

## Command limits

```bash
drawer compare --output private/response
python scripts/plot_response.py private/response
```

![Elbow tracking simulated under two measured-position limits at 30 Hz](assets/response.svg)

This [120-frame comparison](../src/so101_drawer/bench.py) isolates the distance between a goal and the current simulated position. At 30 Hz the request moves from 0° to 36°, then to −12° and back to 0°. Each frame closes half the remaining distance to the limited goal. The experiment disables encoder quantization and the separate limit on consecutive commands.

| Limit relative to measured position | Frames clipped | Mean absolute tracking error | Time to 90% of the first step |
| --- | ---: | ---: | ---: |
| 3° | 48.33% | 10.84° | 733 ms |
| 15° | 6.67% | 2.69° | 167 ms |

The tracking error compares the request with the simulated position. The wider interval reduces lag here but allows larger command jumps. Both settings belong to this comparison only. The [full controller](../src/so101_drawer/control.py) checks consecutive commands, travel and wrist continuity.

The same command exports `wrist.csv` with six encoder traces. For the sequence 4050 → 4060 → 4095 → 0 → 1, the simulated driver accepts only 4050 and 4060. The first boundary violation stops the session. The file records 13 blocked frames in 101 samples, including requests after a stop. An 80-frame interior sweep passes throughout. [Fault tests](../tests/test_control.py) also exercise reverse wrap, jitter, abrupt jumps, stale observations and readback failures.

## External single-drawer reference

A separate [checkpoint](https://huggingface.co/aiden-li/so101-act-close-upper-drawer) and [recording](https://huggingface.co/datasets/aiden-li/so101-close-upper-drawer) by **aiden-li** allow a real-image inference check without access to our private demonstrations. They cover closing the upper drawer on another SO-101 setup. The source uses two views, overhead and ego, and stores normalization statistics inside the model file.

The optional [standalone script](../scripts/replay_reference.py) pins both revisions and verifies the SHA-256 and byte count of each file. Run the download step once with network access, about 216 MB. Existing files must already match. The second command uses the local files only.

```bash
python scripts/replay_reference.py private/reference --fetch
python scripts/replay_reference.py private/reference --trace private/reference-actions.jsonl
```

The script decodes the 1280 × 720 and 640 × 480 AV1 streams together with their six-channel Parquet rows and checks the presentation times. It separates the archived normalization buffers, loads the remaining ACT tensors strictly, and applies the saved mean and standard deviation in each direction.

| Reference check | Observed |
| --- | --- |
| Data | Episode 0 from the published training dataset, 244 frames at 30 Hz |
| Policy | 100 × 6 action chunks, consuming 30 targets per query |
| Outputs | Six finite values for every frame, zero commands to a robot |
| Per-channel RMSE in original source coordinates | 1.696, 2.165, 2.691, 2.204, 1.208, 0.008 |

The error is an in-dataset comparison. It does not estimate generalization or physical success. The recorded gripper target is zero throughout the episode. Of 244 predictions, 184 fall slightly below zero. The script reports their unmodified range in `gripper_diagnostic`. The source names the channel `gripper.pos` but does not establish a physical scale. A small error against a constant label cannot demonstrate gripper control. This two-camera policy stays separate from the single-camera deployment path.

[Licenses and sources](../THIRD_PARTY_NOTICES.md) · [Hardware validation](workstation.md)
