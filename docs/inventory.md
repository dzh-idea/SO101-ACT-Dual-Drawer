# 模块与数据边界

[English overview](../README.md) · [中文说明](../README.zh-CN.md) · [依赖版本与许可](../references/sources.md)

这个项目用 LeRobot 0.5.1 实现主从示教、动作记录和 ACT 部署。下表按数据流组织入口。先在仓库根目录运行 `python scripts/verify.py`，检查不依赖设备的路径。

| 阶段 | 入口 | 输入与输出 | 复核点 |
| --- | --- | --- | --- |
| 任务与评分 | [任务配置](../configs/task.example.json)、[评分](../src/so101_drawer/evaluation.py) | 两个物品的目标抽屉、放置顺序和闭合顺序 | 空表不给出成功率。已启动但未完成的尝试保留在分母中 |
| 设备绑定 | [设备配置](../src/so101_drawer/hardware_config.py)、[相机](../src/so101_drawer/hardware_camera.py) | 主从身份、标定文件、D435 RGB 帧和时钟 | 设备身份和标定内容留在私有目录 |
| 目标下发 | [控制器](../src/so101_drawer/control.py)、[总线](../src/so101_drawer/hardware.py) | 原始目标和实测位置转换为受约束的目标计数 | 双限幅、单圈边界、超时和读回检查 |
| 回合记录 | [录制](../src/so101_drawer/live.py)、[数据校验](../src/so101_drawer/data.py) | 图像、动作、关节状态和时间戳写入临时回合 | 配对与时效检查通过后才保存完整回合 |
| 数据导出 | [LeRobot 导出](../src/so101_drawer/data_lerobot.py) | 将回合写入新建的 v3 数据集 | 核实标签是读回确认的量化目标，检查图像和视频内容 |
| 训练与推理 | [ACT 接口](../src/so101_drawer/act_contract.py)、[ACT 训练](../src/so101_drawer/act.py) | 输入完整训练回合，输出策略、处理器及统计量 | 按回合拆分，训练集归一化，验证集逐回合清空队列 |
| 离线对照 | [控制实验](../src/so101_drawer/bench.py)、[测试记录](../reports/acceptance.md) | 合成轨迹、模拟总线、CPU 训练 | 指标仅适用于记录中的模拟条件 |

## 接入已有数据

1. 保留原始示教目录和训练配置。先检查 `meta/info.json`、`meta/episodes`、`meta/tasks.parquet`、`data` 和 `videos`。对 v3 数据集可从项目根目录执行 `python -m so101_drawer.data check private/dataset`。
2. 确认历史动作记录的是主臂请求、控制目标还是驱动读回目标。缺少同步时钟时保留未知状态。不能通过标称帧率反推采集偏差。
3. 对照关节顺序、配置、统计量、处理器和标定，在匹配环境中执行[离线推理](act.md)。旧数据不用于追加新示教。
4. 使用 [hardware.example.json](../configs/hardware.example.json) 创建私有配置，将标定和现场日志保存在 `private/`。完成[硬件核验](hardware.md)后再进入[现场流程](workstation.md)。

原项目的 120 组示教、训练权重和逐次试验记录不在本仓库。合成回合只能验证读写、控制和算法接口。
