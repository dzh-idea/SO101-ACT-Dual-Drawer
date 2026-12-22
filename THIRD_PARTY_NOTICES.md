# Third-party notices and project material

The application imports separately installed libraries. No upstream source checkout, SDK binary, CAD assembly, dataset or trained policy is bundled. Each dependency retains its own license and notices. No project-wide license is granted by this document.

## Runtime dependencies

| Component | Role | Upstream terms |
| --- | --- | --- |
| [Hugging Face LeRobot 0.5.1](https://pypi.org/project/lerobot/0.5.1/) | SO-101 classes, motor bus, dataset v3, ACT model and processors, training state | [Apache-2.0](https://github.com/huggingface/lerobot/blob/v0.5.1/LICENSE) |
| [Feetech Servo SDK 1.0.0](https://pypi.org/project/feetech-servo-sdk/1.0.0/) | `scservo_sdk` packet and group I/O through LeRobot | The Unlicense, as declared in the source distribution |
| [RealSense SDK 2.56.5](https://github.com/realsenseai/librealsense/tree/v2.56.5) and [Python bindings 2.56.5.9235](https://pypi.org/project/pyrealsense2/2.56.5.9235/) | D435 frame acquisition, timestamps and device identity | Apache-2.0 |
| [PyTorch 2.9.1](https://github.com/pytorch/pytorch/tree/v2.9.1) and [torchvision 0.24.1](https://github.com/pytorch/vision/tree/v0.24.1) | Optimization, image backbone and tensor operations | BSD-3-Clause for the library code, with component-specific notices in the distributions |
| [Hugging Face Datasets 4.8.4](https://pypi.org/project/datasets/4.8.4/) and Apache Arrow | Dataset and Parquet access | Apache-2.0 |
| [Safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/) and draccus | Tensor state and configuration decoding | Apache-2.0 and MIT, respectively |
| [PyAV 15.1.0](https://pypi.org/project/av/15.1.0/) | Optional H.264 export and decoding | BSD-3-Clause for PyAV. FFmpeg and codec terms depend on the installed build. |
| NumPy, pandas, Pillow, pySerial | Numeric arrays, tables, preview images and serial devices | BSD-3-Clause, BSD-3-Clause, MIT-CMU and BSD, respectively |
| pytest and Ruff | Offline regression tests and static checks | MIT |

See the [Windows](requirements-windows.lock) and [Linux](requirements-ubuntu.lock) lists for transitive versions. Check the notices in the actual packages before redistributing a binary environment, particularly multimedia and CUDA components. The project installs these separately.

## Technical references

- [LeRobot v0.5.1](https://github.com/huggingface/lerobot/tree/v0.5.1) provides the runtime implementation. The project adds the local command checks, recording journal, conversion checks, episode split and training loop. The local camera adapter pairs pixels and hardware timestamps in a single sample.
- [RealSense frame metadata](https://github.com/realsenseai/librealsense/blob/v2.56.5/include/librealsense2/h/rs_frame.h) defines the camera timestamp in milliseconds and its clock domain. The controller compares intervals only within each clock.
- The gripper convention follows the [SO follower](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/robots/so_follower/so_follower.py) and [motor bus normalization](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/motors/motors_bus.py). Queue and ensemble validation read the state maintained by [LeRobot's ACT implementation](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/policies/act/modeling_act.py). Check these interfaces before upgrading.
- [Zhao, Kumar, Levine and Finn, 2023](https://arxiv.org/abs/2304.13705) introduced ACT. Their [reference implementation](https://github.com/tonyzhaozh/act) carries an [MIT license](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/LICENSE). The project training path uses LeRobot's implementation and initializes its own model.
- [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) documents the SO-101 hardware. Its [hardware reference license](https://github.com/TheRobotStudio/SO-ARM100/blob/141aea7bcac2744d92998e30268c413202a56f96/LICENSE) is Apache-2.0.
- [PokerJosh's SO-101 engineering notes](https://github.com/PokerJosh/LeRobot-So-101-public) were consulted as an independent engineering reference. The LeRobot fork retains Apache-2.0 notices. No patches or deployment settings are bundled.
- The [RoboColosseum drawer dataset](https://huggingface.co/datasets/RoboColosseum/so101-cube-drawer) and [CoRL2026-CSI drawer dataset](https://huggingface.co/datasets/CoRL2026-CSI/SO101_teleop_close_drawer_100epi_wristfix) were used as schema references only. Neither dataset is used for training, distributed here or included in the reported robot experiments.

## LeRobot interfaces used by this project

The paths below are relative to `src/lerobot/` in the [v0.5.1 source tree](https://github.com/huggingface/lerobot/tree/v0.5.1). They identify the interfaces to check when changing versions.

| Upstream modules | Local integration |
| --- | --- |
| `robots/so_follower/`, `teleoperators/so_leader/` and `motors/feetech/` | [Device access](src/so101_drawer/hardware.py) constructs one controller per role. [Encoder mapping](src/so101_drawer/hardware_config.py) checks direction, travel and motor order before any motion. |
| `cameras/realsense/` and `scripts/lerobot_record.py` | [D435 acquisition](src/so101_drawer/hardware_camera.py) reads the frame and device timestamp together through the RealSense SDK. [The recorder](src/so101_drawer/data.py) distinguishes the requested action from the goal verified by the driver. |
| `lerobot_dataset.py`, `dataset_writer.py` and `dataset_reader.py` in `datasets/` | [Dataset conversion](src/so101_drawer/data_lerobot.py) checks episode boundaries and retains host timestamps separately from nominal video times. |
| `policies/act/`, `processor/normalize_processor.py` and `utils/train_utils.py` | [Training and inference](src/so101_drawer/act.py) use ACT, its paired processors and the saved optimizer and random state. [Recorded-time replay](src/so101_drawer/replay_control.py) applies the project controller to those predictions. |

## Optional single-drawer replay

The [separate reference script](scripts/replay_reference.py) can fetch the following Apache-2.0 resources from aiden-li. The model, video clips, metadata and action rows remain outside this repository.

- [SO-101 ACT upper-drawer checkpoint](https://huggingface.co/aiden-li/so101-act-close-upper-drawer/tree/10b4ce7256e3aa473d6051316bdf92fa4d65c493), revision `10b4ce7256e3aa473d6051316bdf92fa4d65c493`.
- [SO-101 close-upper-drawer dataset](https://huggingface.co/datasets/aiden-li/so101-close-upper-drawer/tree/1e26613e218060ea87bd0a0639ca01d23fe3d818), revision `1e26613e218060ea87bd0a0639ca01d23fe3d818`, episode 0 only.

The adapter reads the embedded statistics following LeRobot's [earlier normalization convention](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/policies/normalize.py). [The reported comparison](docs/replay.md#external-single-drawer-reference) concerns that separate policy and training recording. Neither resource is used to train or deploy the dual-drawer policy.

## Project assets

The [response plot](docs/assets/response.svg) comes from the [synthetic controller comparison](scripts/plot_response.py). The [policy plot](docs/assets/replay.png) and [animation](docs/assets/replay.gif) come from the [recorded-time simulation](scripts/plot_replay.py) documented in the [walkthrough](docs/replay.md). The team's photographs, calibration, recorded demonstrations, evaluation logs, camera identities and trained policy remain private. Obtain permission from the relevant rights holders before reusing project material.
