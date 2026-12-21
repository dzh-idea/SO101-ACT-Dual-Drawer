# 本地 ACT 训练与推理

以下命令假定已在项目根目录安装 `learn` 依赖。所有参数均为复现示例。原工作站的训练种子、配置和权重未随仓库分发，新模型需独立评估。

## 训练前

先运行 [数据检查](data.md)。训练入口期望本项目导出的 LeRobot v3.0 数据集，含完整的 `recording.json`、`meta/`、`data/` 以及视频模式下的 `videos/`。同一目录只包含一种任务、一种来源和一种动作语义。记录目录全程保持静止，训练输出另建目录。下面的第一条命令仅检查环境，不会分配训练任务。

```bash
drawer doctor --gpu
python -m so101_drawer.data check private/export
python -m so101_drawer.act train private/export runs/drawer-a --config configs/act.example.json
```

确认显示 RTX 4090、可用的 CUDA 和足够显存后再手动运行训练。示例配置使用 CUDA、批量 8、AdamW、学习率 1e-5、每千步保存、总计一万步。显存不足时先在私有配置中调小批量。该入口使用单设备、全精度、随机初始化的 ResNet-18 和 LeRobot 的 ACT CVAE，默认不下载 ImageNet 权重。禁用 Hub 上传和外部实验跟踪。没有可用 CUDA 时会中止 CUDA 计划。

- 输入为 `observation.images.front` 的 RGB8 图像和 `observation.state` 的实测位置。图像变换为 CHW 浮点，范围 0 到 1。状态和 `action` 的顺序均为 shoulder_pan、shoulder_lift、elbow_flex、wrist_flex、wrist_roll、gripper。前五轴为度，夹爪为百分比。新训练的监督信号为成功发送的最终目标。
- 按种子打乱完整 episode，预留约 10% 供离线核验，至少需要两条有效 episode。训练加载器只打开训练 episode。先流式遍历一次，按通道计算训练帧的均值和总体标准差，标准差下限 1e-6。动作统计每帧只计算窗口首项。训练随机有放回采样，窗口到回合末尾由 LeRobot 截断并生成 `action_is_pad`，ACT 损失屏蔽填充。保留集未参与梯度、归一化或自动选模。
- 每次预测生成 `chunk_size` 个动作，执行前 `n_action_steps` 个再重算。须满足 `1 ≤ n_action_steps ≤ chunk_size`。示例为 50 和 5。时间集成默认关闭。改用 `temporal_ensemble_coeff: 0.01` 时须把 `n_action_steps` 设为 1，策略每步重算，对同一时刻的多个预测按指数权重融合，正系数给予较早预测更高权重。现场需测量推理时延。

## 恢复与离线核验

```bash
python -m so101_drawer.act resume private/export runs/drawer-a/checkpoints/010000 runs/drawer-b --steps 12000
python -m so101_drawer.act infer private/export runs/drawer-a/checkpoints/010000 --episode 0 --frame 0 --device cpu
```

`--steps` 是目标总步数。恢复需要同一数据版本、同一计划和独立的新输出目录。每个完整检查点含以下文件。

| 位置 | 内容 |
| --- | --- |
| `manifest.json` | 数据内容 SHA-256、任务、来源、关节顺序、单位、图像键和尺寸、FPS、训练与保留 episode、种子、批量、训练计划、实际步数及各文件校验值 |
| `pretrained_model/` | ACT 配置、模型 safetensors、预处理与后处理 JSON 及各自的归一化状态 |
| `training_state/` | AdamW 状态、随机数状态和步数。只在恢复时需要 |
| 运行目录的 `metrics.jsonl` | 每步损失，仅表示本次训练 |

校验值用于察觉意外改动。只加载可信来源的本地模型。恢复会重建相同步数的采样索引并还原随机数状态，不承诺跨 CUDA 版本、驱动或硬件逐位相同。不完整的临时检查点目录不能用于恢复。

离线核验可从 `manifest.json` 的 `split.validation` 选取 episode 编号。推理从该回合第 0 帧顺序处理至目标帧，输出预测目标与录制目标。它使用录制图像与状态，不向机械臂发送动作，不能据此判断闭环成功率。

## 权重接入与现场约束

部署参数指向含 `manifest.json` 的检查点目录。加载器验证模型、处理器、归一化状态、输入输出维度、相机几何、控制频率和数据来源。现场入口拒绝模拟数据和 tiny 检查点。每个新回合重新调用 `Runner.reset()`，异常或中止后清空策略队列和处理器状态，重新连接后须重新完成现场确认。预测仍需通过与遥操作相同的发送检查。

旧数据和权重保留原件。只有旧版 `pretrained_model/` 时，先在隔离环境按对应 LeRobot 版本核对原 `train_config.json`、处理器、归一化统计、动作含义、关节顺序、单位、相机与控制频率。当前部署加载器只接受本项目训练生成的完整目录。缺失映射时不要手工补造 manifest、改标签或混入新数据。合法可比的旧模型可在原环境离线对照同一帧的策略输入与输出。

## 可复跑的小样本检查

```bash
python -m pytest tests/test_act.py -m integration -q
```

该测试仅用临时合成数据，64×64 RGB、三回合、每回合五帧，CPU 下缩小 Transformer 宽度与层数。检查真实数据集读写、ACT 单步优化、保存、重载、推理、队列复位、断点恢复后再优化一步以及损坏检查点拒绝。集成依赖缺失时显示跳过。

## 实现依据

- [LeRobot ACT 配置与约束](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/policies/act/configuration_act.py) 和 [动作队列、时间集成及损失](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/policies/act/modeling_act.py)。
- [处理器工厂](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/policies/act/processor_act.py)、[回合边界](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/datasets/dataset_reader.py)、[训练入口](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/scripts/lerobot_train.py) 和 [训练状态保存恢复](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/utils/train_utils.py)。本地训练循环直接调用锁定版本的模型与状态接口。
- [ACT 论文](https://arxiv.org/abs/2304.13705) 和 [作者实现](https://github.com/tonyzhaozh/act) 用于理解动作分块和时间集成。

## 在保留回合评估动作误差

```bash
python -m so101_drawer.act evaluate private/export runs/drawer-a/checkpoints/010000 --device cpu
```

训练和续训前先逐帧检查导出内容，耗时随数据量增加。评估要求与训练时相同的数据指纹和拆分。按验证回合独立重置策略，按时间顺序输入图像和观测，比较反归一化预测与已发送目标。五个转轴用度，夹爪用百分比点，腕部按单圈绝对值计算。逐通道 MAE 与 RMSE 按帧汇总。`infer` 和 `evaluate` 都向标准输出写一个 JSON 值，模型提示走标准错误。实际任务得分另用逐次记录计算。
