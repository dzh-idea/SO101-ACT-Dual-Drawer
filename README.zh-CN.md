# SO-101 双抽屉模仿学习

[English](README.md) · [离线验收报告](reports/acceptance.md) · [模块与数据边界](docs/inventory.md) · [上游源码与许可](references/sources.md)

示教时，操作者移动红色 SO-101 主臂，黄色从臂按关节目标跟随。自主执行时，ACT 根据 D435 图像和关节状态控制同一台黄色从臂。任务是将两件物品分别放入指定抽屉，再按顺序推合两个抽屉。

## 项目记录

作者历史记录为 **120 组真机示教，在 RTX 4090 上训练 ACT 并部署至真机。10 种不同的物品初始摆放各测试一次，全任务成功 9/10，即 90%**。腕部防跨界验证范围为离线。

本仓库基于 LeRobot 0.5.1 复现上述流程。**131 项离线测试通过**，包括 125 项基础测试和 6 项依赖集成测试。原双抽屉示教、训练权重、设备标定和逐次评估记录未随仓库分发。合成测试不能复算历史真机成功率。

![肘关节在两种相对位置限幅下的合成响应](reports/offline/response.svg)

在这组[离线对照](reports/acceptance.md)里，3° 和 15° 两种相对反馈限幅对应的首次阶跃 90% 响应时间分别为 733 ms 和 167 ms。对照模型关闭了相邻目标步长限制与硬件量化。不能将图中的限幅值直接用于真机。

## 从根目录离线运行

PowerShell 和 Ubuntu 均可使用 Python 3.12 及以上版本运行以下命令。默认只运行模拟流程，有 pytest 时加跑基础测试。

```powershell
python scripts/verify.py
```

安装完整环境时需要软件源。Windows x64 请使用 Python 3.12，以下命令无需修改 PowerShell 执行策略。

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock
& .\.venv\Scripts\python.exe -m pip install --no-deps -e .
& .\.venv\Scripts\python.exe scripts/verify.py --full
```

完整验收会做依赖和 CLI 检查、模拟录制与读回、异常注入、真实 LeRobotDataset 图像及 H.264 写读、CPU 上的 ACT 单步优化、重载推理与恢复。测试禁用在线模型、实验跟踪和 GPU，不连接真实设备。

## Ubuntu 复现顺序

1. 按[工作站手册](docs/workstation.md)建独立环境，核对 RTX 4090、CUDA 和离线验收。根据实物填写[任务映射与顺序](configs/task.example.json)。示例名称不代表历史物品，也没有预设抽屉方位。
2. 按[硬件与标定说明](docs/hardware.md)分别检查主臂、从臂、端口身份、标定和单台 D435。示例只将 RGB 输入策略。
3. [遥操作、录制与评估](docs/workstation.md)共用[控制器](src/so101_drawer/control.py)。它分别约束目标相对实测位置的偏差和两次下发目标之间的变化。腕部按单圈绝对位置检查，遇到跨界或不可靠映射时停止。
4. [校验与回放](docs/data.md)先检查图像、时钟、从臂反馈和命令。新数据以成功读回的目标寄存器值换算出的关节目标作为训练动作。原始请求和实测位置各自保留。
5. [ACT 训练与部署](docs/act.md)按完整回合拆分，只用训练集计算归一化统计。离线检查后才进入现场评估。每次启动都应保留记录，按[空白评估表](reports/evaluation.template.csv)的四个阶段、顺序和人工干预情况计分。

真机入口需要 `--live` 和现场交互确认。必须准备独立断电急停并防止卸力掉臂。异常时锁止当前会话，无自动复位、回零或续动。软件检查不能代替实机安全验证。

## 从目录到复验

`src/so101_drawer` 实现采集、保护、数据转换和 ACT，`configs` 放示例，`tests` 与 `scripts` 提供无设备复验。将示例复制到私有目录后再绑定端口、标定和相机。`private/` 及标定文件不随公开副本分发。[验收记录](reports/acceptance.md)区分 125 项基础检查、6 项依赖测试与历史试验。[ACT](docs/act.md) 说明留出集评估，[硬件](docs/hardware.md) 说明读回超时，[数据](docs/data.md) 列出导出校验。Windows 遇到 WinError 206 时用 `SO101_TEST_CACHE` 指定可写短目录。

## 使用范围与权利

本仓库供公开展示，未对原创代码授予开源许可。外部依赖和引用项目保留各自许可。
