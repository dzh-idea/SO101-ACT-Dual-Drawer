# SO-101 双抽屉模仿学习

[English overview](README.md) · [控制与策略回放](docs/replay.md) · [设备与标定](docs/hardware.md) · [依赖与使用范围](THIRD_PARTY_NOTICES.md)

示教时，操作者移动红色主臂，黄色从臂跟随。自主执行时，ACT 策略根据 RealSense D435 的彩色图像和六个关节位置控制同一台从臂。任务是将两件物品分别放进指定抽屉，再按顺序推合两个抽屉。

**原项目真机结果**　团队采集了 120 组示教，在 RTX 4090 上训练 ACT。10 种初始摆放各试验一次，完整任务成功 9 次，成功率为 90%。腕部防跨界保护在离线条件下验证。原始示教、模型、标定和逐次试验记录未随仓库分发。

## 在本机复现

在项目根目录使用 Python 3.12 或以上版本运行以下命令。默认流程使用模拟输入，无需机械臂和相机。如果环境中有 pytest，还会运行基础测试。

```powershell
python scripts/verify.py
```

完整 CPU 验证使用 Windows x64、CPython 3.12 和 [Windows 依赖列表](requirements-windows.lock)。以下写法可直接使用虚拟环境内的程序，无需更改 PowerShell 执行策略。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock
& .\.venv\Scripts\python.exe -m pip install --no-deps .
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\drawer.exe doctor
& .\.venv\Scripts\python.exe scripts/verify.py --full
```

从[训练示例](README.md#run-act-on-a-cpu)开始，按[回放步骤](docs/replay.md)生成模拟示教、训练、恢复检查点和重绘图表。未激活虚拟环境时，继续用上面的可执行文件路径替代 `python` 和 `drawer`。深路径遇到 WinError 206 时，可将 `SO101_TEST_CACHE` 指向可写的短目录。

![保留回合中的肘部预测、模拟位置与受限目标](docs/assets/replay.png)

图中 100 ms 附近，策略预测从 1.04° 跳到 12.27°，受限目标从 1.01° 变化到 2.95°。控制器同时约束目标与实测位置的偏差、连续目标的步长和标定范围，量化后再次检查。示教时保存的是已写入并从目标寄存器读回的关节目标，原始请求与实际位置另行记录。这里的回放采用合成图像和模拟状态，无法判断实际物体是否入屉。

## 沿数据流检查

| 阶段 | 需要核对的内容 |
| --- | --- |
| [任务与评分](docs/workstation.md) | [配置](configs/task.example.json)分别定义物品归属、放置顺序和闭合顺序。已开始的尝试都进入分母，[空白评分表](configs/evaluation.example.csv)不产生成功率。 |
| [设备与指令](docs/hardware.md) | 分别核对主从身份、关节零位、方向、活动范围和 D435 视角。腕部按单圈计数检查，发生回绕时锁止该次会话。 |
| [记录和清洗](docs/data.md) | 对齐 RGB、从臂状态和读回目标。保留原始数据，按完整回合筛选副本，核对导出数据及时钟来源。 |
| [训练和部署](docs/act.md) | 按回合划分训练与验证数据，只用训练集计算归一化统计量。先完成离线回放，检查模型与标定、相机和任务的一致性。 |

现场操作须有独立断电手段和可靠支撑，防止卸力后机械臂下落。设备入口要求明确启用和现场确认。故障后不会自动回零或继续运动。公开版本未附项目整体开源许可。
