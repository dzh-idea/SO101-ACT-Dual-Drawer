# SO-101 与 D435 现场复现

**本仓库的硬件接口仅做过离线验证。** 红色主臂提供目标，黄色从臂执行。自主运行只连接同一台黄色从臂。模板中的角色名、RGB 参数和安全阈值均为示例，端口、标定、序列号与视场需要现场核实。

## 准备

先参照 [SO-101 装配与电机配置](https://github.com/huggingface/lerobot/blob/v0.5.1/docs/source/so101.mdx) 和 [SO-ARM100 硬件说明中的 SO-101](https://github.com/TheRobotStudio/SO-ARM100) 核实零件、电机、供电版本、线束、夹爪和腕部机械限位。这里假定每台臂的 STS3215 已逐个配置好 ID 1–6 和 1 Mbps 波特率，程序不会重写电机 ID。不要同时运行其他串口控制或相机预览软件。

在 Ubuntu 上激活独立环境，按根目录说明安装 `hardware` 依赖。桌面窗口预览需要 Tk 和 Pillow，使用无界面截图可省去 Tk。以下命令从项目根目录执行。

```bash
mkdir -p private
cp -n configs/hardware.example.json private/hardware.json
python -m so101_drawer.hardware --help
```

除 `check`、`backup` 和帮助外，硬件命令要求 `--live`、交互终端和逐字输入现场确认语。运行前固定底座、清空工作范围、支撑好从臂和负载，确保有人可随时使用独立断电急停。**发出目标即可产生运动，停止卸力后也可能掉臂。** 如果设备异常、程序卡死、总线失联或无法确认卸力，使用独立急停。软件超时无法保证阻塞的驱动、USB 或系统仍能响应。

## 识别端口和相机

```bash
python -m so101_drawer.hardware ports --live
```

分次枚举两块控制板，核对物理标签与 USB 信息。端口填实际 `/dev/tty…`、指向它的 `/dev/serial/by-id/…` 或 Windows COM 名。每台臂的 `match` 只填一个唯一属性，优先用 `serial_number`。没有唯一序列号时可改为 `{"location": "实际USB位置"}`，保持插孔和接线不变。换线或重插后再次核实。位置匹配无法识别被互换的同型号控制板。两台臂必须具有不同端口、身份、ID 和标定目录。ACT 部署也会静态检查两份配置与标定，仅从臂需要实际在线。

在 `camera.serial_number_or_name` 中填 D435 的数字序列号字符串，保留前导零。预览可独立执行，无需就绪的机械臂。任选一种方式。

```bash
python -m so101_drawer.hardware preview --live
python -m so101_drawer.hardware preview --live --snapshot private/d435-check.png
```

窗口按 Esc 退出。截图只新建文件。模板使用 `intelrealsense`、RGB8、640 × 480、30 FPS、`observation.images.front`。启动后检查实际机型、序列号和流参数，颜色异常时核对 RGB 与 BGR。确认视场覆盖两个物品、目标抽屉、推合路径和夹爪，核对遮挡及曝光。配置不支持时检查 USB 带宽、相机占用、权限和 SDK 支持的流组合，不能让程序静默替换分辨率。可选 `use_depth=true` 将请求同尺寸同帧率的 Z16，预览右侧显示灰度深度示意，不作配准或距离测量。录制和 ACT 始终只取 RGB。

[LeRobot 0.5.1 RealSense 实现](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/cameras/realsense/camera_realsense.py) 的 `read_latest` 返回图像，无法同时取出原设备帧号与时钟域。本项目沿用 `RealSenseCameraConfig`，通过 [SDK 管线](https://github.com/realsenseai/librealsense/blob/v2.56.5/wrappers/python/pyrs_pipeline.cpp) 的后台接收线程，在 `wait_for_frames` 返回后立即用主机 `monotonic_ns` 打点。由[同一彩色帧](https://github.com/realsenseai/librealsense/blob/v2.56.5/wrappers/python/pyrs_frame.cpp)提取像素副本、帧号、设备毫秒时间和时钟域并一并发布。主机到达时刻包括传输和调度延迟，无法代表曝光时刻。慢消费者可能跳帧，编号空洞留给[数据校验](data.md)统计。预热后等新帧的上限为 0.5 秒，采样和发送另受控制配置中的更短期限约束。

## 标定与验证

`calibration_dir` 相对配置文件解析，每台臂读自己的 `<id>.json`，可改指向原始文件所在目录。已存在有效标定时先做只读来源备份并跳过重新标定。

```bash
python -m so101_drawer.hardware backup --role leader
python -m so101_drawer.hardware backup --role follower
```

备份在对应目录的 `backups/` 下按时间戳新建，原文件只读。**仅在需要重新标定时**，使用未占用的 ID 和可写的独立目录。以下步骤会修改真实舵机的模式、偏置和限位。两条命令要独立运行，先核实当前角色。标定中断可能留下部分寄存器更改，应停止并由现场人员复核，不能自动回写备份。

```bash
python -m so101_drawer.hardware calibrate --role leader --live
python -m so101_drawer.hardware calibrate --role follower --live
```

此入口先保存设备当前的标定字段，再调用官方 `calibrate()`。旧 ID 已占用时拒绝执行。根据提示手动摆中，用同一物理参考方向对齐主从腕部，避开机械止挡与线束拉扯。官方方法在零位设置后只采集其余五个关节的范围，腕旋按 0–4095 处理。此数值范围不能证明机械结构允许整圈。参见[上游腕部零点讨论](https://github.com/huggingface/lerobot/issues/3193)。

```bash
python -m so101_drawer.hardware inspect --role leader --live
python -m so101_drawer.hardware inspect --role follower --live
```

检查两台臂的标定 SHA256、位置模式、相位、PID 与力矩及过流保护寄存器。根据固件和本机硬件要求复核保护值。常规启动不会调用会改写配置的 `SOFollower.configure()`，也不会替你设置官方示例的 PID 或夹爪保护值。任何不清楚的设置都应在现场查明后再启用运动。

逐台按相同物理基准手动获取两组计数，按以下顺序填入各自配置。仅当方向与机械姿态确实对应时保存。软件无法从寄存器推断装配方向。

| ID | 通道 | 单位及零位 |
|---|---|---|
| 1 | shoulder_pan | 度，标定范围中点 |
| 2 | shoulder_lift | 度，标定范围中点 |
| 3 | elbow_flex | 度，标定范围中点 |
| 4 | wrist_flex | 度，标定范围中点 |
| 5 | wrist_roll | 度，单圈标定中点 2047.5 |
| 6 | gripper | 开合百分比，最小值闭合，最大值张开 |

- `calibration_sha256` 填该臂标定文件的摘要。不得交换文件或把主臂标定复制给从臂。
- `neutral_counts` 是物理零姿态与夹爪闭合时的六个原始读数。检查换算后偏差不超过 5 度或 5 个百分点。
- `positive_counts` 是从该姿态沿各关节确定的正方向小幅移动、夹爪略张后的读数。各通道增量需在 1–10 度或 1–10 个百分点内。方向异常、半圈偏移或范围不足应先排查装配及标定。
- `wrist_limit_deg` 填从零位到正反两侧实际可用行程中的较小值，预留线束与机械余量。程序要求大于零且不超过 160°，按计数向内取整。这个软件上限和上述复核容差是重建时的限制，不能代替实测。

```bash
python -m so101_drawer.hardware check
python -m pytest -q tests/test_hardware.py
```

`check` 只校验文件，输出从臂物理范围。示例中的空白值会被拒绝。两端都是 `use_degrees=true`、`drive_mode=0`。不符合此契约的历史归一化数据、非标准方向或腕部标定需要单独核实映射。测试只用构造的读数，安装完整依赖后额外构造官方类并核对归一化，始终不开总线。

## 下发和停机边界

- 先验证 USB 身份，再用 LeRobot 总线握手核对电机 ID、型号和固件一致性，读取设备标定、位置模式、断扭矩状态及关节范围。不会通过 `connect(calibrate=False)` 假设设备只读。
- [官方位置映射](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/motors/motors_bus.py#L838-L895) 以 `(count - (min + max)/2) × 360 / 4095` 表示角度，夹爪用 `100 × (count - min)/(max - min)`。读取的是已应用舵机偏置的寄存器，不能二次扣除偏置。官方反算用整数截断。本实现先按最近计数取整，再把实际可发送的值交回控制器核验。越过标定区间一律中止。
- 遥操作和 ACT 均经共享控制器。驱动另拒绝相对实测或前次目标超过 20 度或 20 个百分点的变化。每条指令要求新实测值，在最后一次模式与扭矩读取之后再次检查急停、控制期限和不超过两个采样周期的实测年龄。使用原始计数调用 `sync_write("Goal_Position", ..., normalize=False)`。**首个目标可能已经使电机上力**，参见[上游设备报告](https://github.com/huggingface/lerobot/issues/3585)。若首个目标读回一致而所有扭矩仍为零，才显式启用扭矩。运行中扭矩状态变化会中止。
- SDK 的同步写不返回逐电机确认。本项目逐帧读回目标寄存器和扭矩状态。读回一致仅证明寄存器内容，无法证明机械到位。串口写超时配置为 100 ms，SDK 包超时由 [Feetech 总线](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/motors/feetech/feetech.py) 管理。读回开销可能影响控制频率，应在工作站检查帧龄与控制周期。总线故障、超时或 Ctrl+C 后终止会话，已尝试下发时尽力断扭矩并读回，无自动重发目标或重连恢复。重新启动需要新会话和现场确认。

## 发送后的失效条件

带力矩时相机等待受剩余帧预算约束。寄存器读回完成后再次检查中止信号与时限。如果此时已超时或请求停止，锁止会话并退出采样。此时上一条命令可能已经写入总线，不能假定硬件已静止，也不能把该帧作为正常训练样本。检查现场急停与实际位置后再建立新会话。
