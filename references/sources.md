# 依赖、源码和许可

## LeRobot

[Hugging Face LeRobot v0.5.1](https://github.com/huggingface/lerobot/releases/tag/v0.5.1) 对应提交 [1396b9f](https://github.com/huggingface/lerobot/commit/1396b9fab7aecddd10006c33c47a487ffdcb54b4)，[Apache-2.0](https://github.com/huggingface/lerobot/blob/v0.5.1/LICENSE)。安装包 `lerobot-0.5.1-py3-none-any.whl` 的本次 SHA-256 为 `bbd11021023fde0947b6d1ff1c52fe91c86a28ab09a96359892f3ef7e8866862`。按版本依赖原库，未修改安装包或复制上游代码树。表中路径相对 `src/lerobot/`，项目配置、示例和测试相对上游仓库根目录。本地 Python 路径相对 `src/so101_drawer/` 或 `tests/`。

| 文件 | 阅读或调用的部分 | 本地去向 |
| --- | --- | --- |
| [`pyproject.toml`](https://github.com/huggingface/lerobot/blob/v0.5.1/pyproject.toml) | 依赖边界与命令入口 | pyproject.toml、两份依赖锁 |
| [`robots/so_follower/so_follower.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/robots/so_follower/so_follower.py) | SO101Follower 标定、连接、send_action 限幅与返回值 | hardware.py、control.py |
| [`robots/so_follower/config_so_follower.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/robots/so_follower/config_so_follower.py) | so101_follower、use_degrees、max_relative_target | hardware_config.py |
| [`robots/utils.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/robots/utils.py) | ensure_safe_goal_position 的实测偏差定义 | control.py 独立实现双区间交集 |
| [`teleoperators/so_leader/so_leader.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/teleoperators/so_leader/so_leader.py) | SO101Leader.get_action、校准及配置副作用 | hardware.py |
| [`teleoperators/so_leader/config_so_leader.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/teleoperators/so_leader/config_so_leader.py) | so101_leader 标识与单位 | hardware_config.py |
| [`motors/motors_bus.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/motors/motors_bus.py) | 归一化、反算、同步读写 | hardware_config.py、test_hardware.py |
| [`motors/feetech/feetech.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/motors/feetech/feetech.py) | 握手、标定读回与偏置 | hardware.py |
| [`motors/feetech/tables.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/motors/feetech/tables.py) | STS3215 地址、长度与模式 | hardware.py |
| [`cameras/realsense/configuration_realsense.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/cameras/realsense/configuration_realsense.py) | RealSenseCameraConfig、RGB、序列号 | hardware_camera.py |
| [`cameras/realsense/camera_realsense.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/cameras/realsense/camera_realsense.py) | read_latest 与设备元数据边界 | hardware_camera.py 改用 SDK 取完整帧 |
| [`scripts/lerobot_calibrate.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/scripts/lerobot_calibrate.py) | 独立选择角色，connect 仍可能配置电机 | hardware.py 单角色标定 |
| [`scripts/lerobot_teleoperate.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/scripts/lerobot_teleoperate.py) | teleop_loop 的主从处理顺序 | live.py |
| [`scripts/lerobot_record.py#L456-L465`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/scripts/lerobot_record.py#L456-L465) | _sent_action 与写入 action_values 的区别 | control.py、data.py |
| [`datasets/lerobot_dataset.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/datasets/lerobot_dataset.py) | create、save_episode、finalize、resume、读取 | data_lerobot.py、act.py |
| [`datasets/dataset_writer.py#L163-L182`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/datasets/dataset_writer.py#L163-L182) | frame_index 与标称 timestamp | data.py 另记主机和设备时间 |
| [`datasets/dataset_reader.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/datasets/dataset_reader.py) | 动作窗口、填充与回合边界 | act.py、test_act.py |
| [`datasets/dataset_metadata.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/datasets/dataset_metadata.py) | v3 元数据、分片和回合统计 | data_lerobot.py |
| [`datasets/video_utils.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/datasets/video_utils.py) | PyAV 解码与 FFmpeg 合并路径 | data_lerobot.py 的分片处理 |
| [`scripts/lerobot_train.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/scripts/lerobot_train.py) | update_policy、状态恢复与处理器 | act.py 的本地训练循环 |
| [`policies/act/configuration_act.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/policies/act/configuration_act.py) | ACTConfig 和 chunk 约束 | act_contract.py、act.example.json |
| [`policies/act/modeling_act.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/policies/act/modeling_act.py) | ACTPolicy.forward、select_action、reset、ACTTemporalEnsembler | act.py |
| [`policies/act/processor_act.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/policies/act/processor_act.py) | make_act_pre_post_processors | act.py |
| [`policies/pretrained.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/policies/pretrained.py) | 本地严格载入权重 | act.py |
| [`processor/pipeline.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/processor/pipeline.py) | 成对存取处理流程 | act.py |
| [`processor/normalize_processor.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/processor/normalize_processor.py) | 归一化与动作复原 | act.py |
| [`processor/converters.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/processor/converters.py) | 张量与处理管线的转换 | act.py |
| [`optim/optimizers.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/optim/optimizers.py) | AdamWConfig | act.py |
| [`utils/train_utils.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/utils/train_utils.py) | save_training_state、load_training_state | act.py |
| [`utils/random_utils.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/utils/random_utils.py) | set_seed | act.py |
| [`examples/training/train_policy.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/examples/training/train_policy.py) | 离线训练示例与处理器保存 | act.py 自行计算训练集统计 |
| [`tests/datasets/test_lerobot_dataset.py`](https://github.com/huggingface/lerobot/blob/v0.5.1/tests/datasets/test_lerobot_dataset.py) | 新建与读取时的读写器生命周期 | test_data_lerobot.py |

项目元数据要求 Python ≥3.12，torch ≥2.7 且 <2.11，torchvision ≥0.22 且 <0.26，datasets ≥4 且 <5，NumPy ≥2 且 <2.3，av ≥15 且 <16，Feetech SDK ≥1 且 <2，pyrealsense2 ≥2.55.1.6486 且 <2.57。Linux x86_64 另有 torchcodec 约束。测试锁采用 [PyTorch 对应版本组合](https://pytorch.org/get-started/previous-versions/#v291)。旧工具包的 0.7 命令未直接移植。

[实机模仿学习](https://huggingface.co/docs/lerobot/v0.5.1/il_robots)、[相机使用](https://huggingface.co/docs/lerobot/v0.5.1/cameras)、[SO-101](https://github.com/huggingface/lerobot/blob/v0.5.1/docs/source/so101.mdx) 用于核对角色、步骤和设备类型。[腕部零点差异 #3193](https://github.com/huggingface/lerobot/issues/3193)、[腕部回绕报告 #1255](https://github.com/huggingface/lerobot/issues/1255) 和[扭矩问题 #3585](https://github.com/huggingface/lerobot/issues/3585) 提供测试线索。[#4280](https://github.com/huggingface/lerobot/issues/4280) 是 LeKiwi 的键名问题，未把它套用到 SO-101。问题讨论仅作背景，未复制补丁。

## 其他上游材料

| 版本与源文件 | 许可 | 采用范围与去向 |
| --- | --- | --- |
| TheRobotStudio/SO-ARM100 [README.md](https://github.com/TheRobotStudio/SO-ARM100/blob/141aea7bcac2744d92998e30268c413202a56f96/README.md) | [Apache-2.0](https://github.com/TheRobotStudio/SO-ARM100/blob/141aea7bcac2744d92998e30268c413202a56f96/LICENSE) | SO-101 主从结构、STS3215 和硬件版本对照，见 hardware.md。未复制 CAD |
| librealsense [rs_frame.h](https://github.com/realsenseai/librealsense/blob/50d06ec64d2c9b3d857ba0a1cb9cd04a38ef2160/include/librealsense2/h/rs_frame.h)、v2.56.5 [pyrs_pipeline.cpp](https://github.com/realsenseai/librealsense/blob/v2.56.5/wrappers/python/pyrs_pipeline.cpp)、[pyrs_frame.cpp](https://github.com/realsenseai/librealsense/blob/v2.56.5/wrappers/python/pyrs_frame.cpp) | [Apache-2.0](https://github.com/realsenseai/librealsense/blob/v2.56.5/LICENSE) | 设备时间单位与时钟域、原子取帧，hardware_camera.py 调用 [pyrealsense2 2.56.5.9235](https://pypi.org/project/pyrealsense2/2.56.5.9235/) |
| [feetech-servo-sdk 1.0.0](https://pypi.org/project/feetech-servo-sdk/1.0.0/) 中的 setup.py、scservo_sdk/group_sync_read.py、port_handler.py | Unlicense，见发行包 LICENSE | hardware.py 通过 LeRobot 使用，检查收包有效性。源码包 SHA-256 为 `d4d3832e4b1b22a8222133a414db9f868224c2fb639426a1b11d96ddfe84e69c` |
| [Zhao 等人 2023，ACT 论文](https://arxiv.org/abs/2304.13705) 和 [作者实现 imitate_episodes.py](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/imitate_episodes.py) | 论文仅引述思路，代码 [MIT](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/LICENSE) | 对照动作分块与同一时刻跨预测窗口的加权。act.py 只运行 LeRobot ACT |
| PokerJosh [工程笔记](https://github.com/PokerJosh/LeRobot-So-101-public/blob/cd2088351235a9ee01b4726939e31ba9a7c0da5b/docs/SO101_ENGINEERING_NOTES.md)、[遥操作源码](https://github.com/PokerJosh/LeRobot-So-101-public/blob/cd2088351235a9ee01b4726939e31ba9a7c0da5b/src/lerobot/scripts/lerobot_teleoperate.py) | [Apache-2.0](https://github.com/PokerJosh/LeRobot-So-101-public/blob/cd2088351235a9ee01b4726939e31ba9a7c0da5b/LICENSE) | 对照 D435、30 Hz、遥操作与 ACT 部署。未采纳其腕部 USB 相机、OpenCV 补丁或训练参数 |
| [RoboColosseum 单方块入屉后关屉](https://huggingface.co/datasets/RoboColosseum/so101-cube-drawer/blob/5d07c27a375fadc57132b76d2c13b3864a438e25/meta/info.json) | 数据卡 Apache-2.0 | v3，100 回合，38,687 帧，30 Hz，front 和 wrist。仅对照六维 .pos 键 |
| [CoRL2026-CSI 关屉示教](https://huggingface.co/datasets/CoRL2026-CSI/SO101_teleop_close_drawer_100epi_wristfix/blob/fdb61c64bbfc8e539a53c928fce1eed49d7e2b9c/meta/info.json) | 数据卡 Apache-2.0 | v3，100 回合，15,444 帧，30 Hz，left_wrist 和 topview。仅对照图像维度和任务边界 |

两份公开数据均经 Hugging Face API 和已固定修订的 `meta/info.json` 核对。未下载其示教、视频或模型。未把其它项目同样的成功率、单抽屉任务或开屉策略混入本项目。公开资料仅作核查和接口参考，依赖在各自许可下使用。本项目的原有影像和重建代码没有因此自动获得上游许可。
