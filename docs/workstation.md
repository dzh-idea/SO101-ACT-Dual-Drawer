# 从离线检查到现场评估

所有相对路径从仓库根目录开始。以下流程使用新的私有目录。训练和采集不依赖远程服务，代码不会自行上传数据、模型或指标。真机命令仅供现场确认后逐条运行。

## 1 · Python 和 RTX 4090

Ubuntu x86_64 的目标为 Python 3.12、PyTorch 2.9.1、torchvision 0.24.1 和 CUDA 12.6 版 wheel。先核对驱动、Python 开发头文件、C 编译器、Linux 输入设备头文件、FFmpeg 共享库和 D435 的设备权限。evdev 需要本地编译。图形预览和动态图像回放需要 Tk。

[Ubuntu 锁](../requirements-ubuntu.lock)用 uv 为 x86_64-manylinux_2_35 交叉解析，已指定 CUDA 版 PyTorch 系列。两项仅有源码包的依赖单独锁为 evdev 1.9.2 和 feetech-servo-sdk 1.0.0。Windows 的[完整锁](../requirements-windows.lock)来自实测的独立环境。两份锁分开安装。首次安装需要网络或本地镜像。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1+cu126 torchvision==0.24.1+cu126 torchcodec==0.9.1+cu126
python -m pip install -r requirements-ubuntu.lock
python -m pip install --no-deps -e .
python -m pip check
python scripts/verify.py --full
drawer doctor --gpu
```

GPU 检查打印当前可见的第 0 块 GPU、显存、CUDA 构建版本、RTX 4090 匹配结果并执行微型张量运算。若 `rtx4090` 为 false，核对设备选择。完整离线验收固定用 CPU。轻量开发只需独立环境和 `python -m pip install -e '.[test]'`，按需执行 `python scripts/verify.py`。

## 2 · 任务和控制

```bash
mkdir -p private
cp -n configs/task.example.json private/task.json
cp -n configs/control.example.json private/control.json
cp -n configs/hardware.example.json private/hardware.json
```

在 `assignments` 中把两个实物各自对应到一个抽屉。用 `placement_order` 排物品，用 `closure_order` 排抽屉。两份顺序可独立设置。两物入屉后才开始推合，不增加开屉操作。程序把配置转换为任务描述并绑定到数据和检查点。ACT 学习特定任务的视觉与状态到动作映射。修改文字描述不能让旧策略自动掌握新顺序。

按[硬件指南](hardware.md)先分别核对标定，确认单圈位置模式、端口和 D435，再做 `python -m so101_drawer.hardware check`。以下限幅为工程重建的起点，需要现场评估。

- `max_relative_target` 约束新目标相对从臂当前实测值的偏差。旧工具包里的 3 与此语义对应，前五轴为度，夹爪为百分点。未找到双抽屉当日的具体补丁。
- `max_sent_step` 约束新目标相对上一次已核验发送值的变化。第一帧以实测值为基准。控制器取两个区间与标定行程的交集，短周期按实际时间缩小步幅，迟到不会放宽阈值。交集为空、量化后越界或超过 `reject_error` 时停止。
- 示例 30 Hz。配对时差上限 40 ms、图像到发送完成上限 85 ms、发送周期上限 90 ms，短于四分之一周期也会停止。采样时间使用 `monotonic_ns()`。检查从臂反馈、策略推理和串口读回总开销。对持续过慢的推理应先调查负载与采样频率，不能直接放宽保护。
- 腕部标定 0…4095，对应单圈位置。镜像、超出现场核准软限位、离边界不足 24 个计数、相邻读数跳变超过 228 个计数或最终量化值映射不一致时拒绝发送。未使用取模、最短路径转动或自动回绕。离线比较命令 `drawer compare --output private/compare-01` 需要新目录。详见[轨迹与结果](../reports/acceptance.md)。

## 3 · 现场示教

**以下命令可能启动电机。** 在可立即切断电源的现场，先支撑好机械臂，检查负载和路径，确保主从位姿接近。每次输入命令都需额外确认。程序会显示具体的确认语。Ctrl+C 或由另一终端创建 `private/STOP` 可请求退出。USB、驱动或进程阻塞时要使用独立物理急停。释放扭矩可能导致掉臂。故障后禁止自动恢复，查明原因、重新核对配置并由操作员解除停机条件后才能重新开始。

```bash
# 在同一终端里设置命令参数
COMMON=(--hardware private/hardware.json --limits private/control.json --task private/task.json)
drawer teleop "${COMMON[@]}" --seconds 3 --live
drawer record private/capture "${COMMON[@]}" --seconds 30 --add 1 --live
```

相机预热后开始计时，`--seconds` 是时长上限。为最后一帧保留采集及发送预算，实际帧数可能更少。退出并卸力后，`s` 保存，`d` 丢弃当前草稿并退出，`r` 丢弃并在重新确认后重录。异常回合不进入训练集，单独日志保留原因。每次重新进入控制前都要核对现场状态。

追加用 `--add 1`。目标总数用 `--total 2`，若已有一条有效回合，只再录一条。两个选项互斥。以上数字仅示例。不补造历史示教，不改已有 LeRobot 目录。避免同时运行两个录制进程。

```bash
python -m so101_drawer.data check private/capture
python -m so101_drawer.data replay private/capture 0
python -m so101_drawer.data export private/capture private/export --video
python -m so101_drawer.data check private/export
```

[数据说明](data.md)涵盖暂存、逐帧诊断、读回和旧集检查。收齐足够示教后按 [ACT 手册](act.md)训练、恢复和离线推理。至少两条回合才可划分训练集和保留集。正式训练前需检查数据分布和整段动作质量。

## 4 · 现场自主评估

部署命令拒绝模拟来源和 tiny 测试模型，先在无设备状态加载配套处理器、核对任务、频率和维度。空白输入预热后清空历史。推理路径只连接黄色从臂和 D435。以下示例中的检查点必须替换为已验证的本地模型，日志和评估表每轮追加到私有目录。

```bash
drawer deploy "${COMMON[@]}" --seconds 30 --checkpoint runs/drawer-a/checkpoints/010000 --layout 01 --live
drawer score private/attempts.csv
```

设备就绪后、首个控制帧之前，程序追加唯一尝试编号并刷盘。失败或接管也保留，重试使用相同摆放编号和新的尝试编号。超时或故障日志不能代替人工标注。停机后填写 `private/attempts.csv`，多轮评估分别使用 `--table` 指定不同文件。勿让表格软件在写入时锁定 CSV。

| 列 | 记录规则 |
| --- | --- |
| layout_id、attempt_id、started | 物品初始摆放编号、尝试编号、已开始填 1。未启动留空或填 0 |
| item_1_correct、item_2_correct | 依放置顺序，两件物品分别进入各自指定抽屉 |
| drawer_1_closed、drawer_2_closed | 依推合顺序，两个抽屉分别完全推合 |
| order_ok | 两次放置和两次推合的整体顺序均符合任务 |
| intervention | 人工接管或干预填 1，全程自主填 0 |
| failure_stage、evidence | 失败阶段和日志或视频相对路径，未知项留空 |

标注使用 1 和 0。五项行为与顺序全部为 1、干预为 0 才计成功。分母为全部已启动尝试，未知结果计入 `unresolved`，不计成功。无已启动尝试时比率为空。摆放数按编号去重。另有[十种摆放的空白表](../reports/evaluation.template.csv)供手工评估，原模板始终留空。
