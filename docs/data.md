# 示教、对齐与离线回放

## 录制边界

一次录制只有一个示教来源、一种任务定义、一套关节顺序和一台 RGB 相机。主臂或策略的原始目标、从臂实测位置和成功调用发送接口后得到的目标是三个不同的量。这里的成功仅表示软件发送步骤完成。机械臂是否到达目标需要另一次反馈或独立测量。

[LeRobot v0.5.1 录制循环](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/scripts/lerobot_record.py#L456-L465) 接收 `_sent_action`，但构造训练样本时使用 `action_values`。[SOFollower.send_action](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/robots/so_follower/so_follower.py#L196-L222) 在启用 `max_relative_target` 时还可能根据实测位置限幅。因此旧数据的动作含义必须依据当时运行的版本和补丁确认。新采集的 `action` 使用最终下发值，语义记为 `sent_target`。被阻止或发送失败的动作不进入训练集。

先在独立目录暂存，确认后整回合发布，采集结束再调用官方 LeRobotDataset 导出到**另一个全新目录**。这样采集时不阻塞于视频编码，崩溃和重录不会修改既有 Parquet 或 MP4。不要把摄像头序列号、个人路径或密钥写进任务文本。

| 文件或字段 | 含义 |
| --- | --- |
| `recording.json` | 数据来源 `leader` 或 `mock`、任务、帧率、RGB 分辨率、`observation.images.front`、通道顺序、单位和动作定义 |
| `episode-000000/frames.rgb` | 依次写入 H×W×3 的 RGB8，无行填充。640×480、30 Hz 约 27.65 MB/s，预留暂存、导出和 HF 缓存所需空间 |
| `frames.jsonl` | 每帧的 `episode_index`、`frame_index`、`task`、`frame_number`、主机和设备时间、`raw`、`action`、`state`、`sent`、`rgb_sha256` |
| `commit.json` | 帧数、元数据和诊断文件校验值。发布回合前关闭数据文件 |
| 导出后的 `diagnostics/` | 按回合复制的诊断与校验信息。标准 LeRobot 特征保留图像、`observation.state`、`action`，任务由 LeRobot 自动索引 |

`Store.remaining(total=N)` 返回还需保存的条数，`Store.remaining(add=N)` 返回额外要录的条数。两者互斥。每次先核查已发布回合的目录连续性、诊断内容、摘要和 RGB 文件长度。异常立即中断，不把损坏的目录当成可覆盖的空位。完整 RGB 校验在 `check` 和导出时执行。

`begin()` 创建独立草稿，`save()` 只发布非空且逐帧写入成功的回合。`discard()` 只清理当前未发布草稿，重录重新 `begin()`。崩溃遗留的 `.pending-*` 不计入示教，检查结果会显示数量。已发布回合不可通过此接口删除或替换。已有 LeRobot 数据集和历史 120 组均不作为追加目标。旧动作语义不清楚时，分开保留原件和当前采集。

## 如何理解同步检查

- 主机使用同一单调时钟。图像、设备帧号、设备时间和时钟域随一次采样传递。设备毫秒与主机纳秒没有共同纪元，不互相相减。
- 以 `send_ns - image_ns` 衡量发送时帧龄，以 `abs(state_ns - image_ns)` 衡量配对时差。输出最近秩的 p50、p95 和 p100，单位为毫秒。它们反映软件采样时间，无法证明曝光与关节采样硬件同步。
- 校验拒绝重复或逆序帧号、主机时间倒退、发送早于采样、设备时钟域切换和设备时间非递增。帧号缺口汇总在 `skipped_camera_numbers`，既可能源于掉帧，也可能是控制器只读取了最新帧。不会自动插值。回合间重置相邻帧比较。
- 离线筛查上限为帧龄或配对时差 3 个标称周期，状态或动作相邻跳变前五轴 45°、夹爪 50 个百分点。这些是数据质量筛查示例，不能作为真机运动保护参数。旧集沿用原值，未知单位时跳变只表示数值异常线索。诊断中的 `changed_targets` 统计目标与下发值有差异的帧，包括量化影响。
- [DatasetWriter.add_frame](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/datasets/dataset_writer.py#L163-L182) 根据帧号除以 FPS 生成标称时间。旧 v3 集没有本项目诊断时返回 `unassessable_without_host_timestamps` 和 `unknown`。未核实动作定义前不要为它手工补写新采集的清单。

## 工作流

以下命令从项目根目录执行，替换为本地数据路径。基础检查仅需 Python。导出和检查 LeRobot 数据需要安装项目的 `learn` 依赖。默认逐帧解码验证，遇到坏帧以非零退出码停止。

```console
python -m so101_drawer.data check private/capture
python -m so101_drawer.data replay private/capture 0 --out private/episode-0
python -m so101_drawer.data export private/capture private/dataset
python -m so101_drawer.data check private/dataset
python -m so101_drawer.data replay private/dataset 0 --show
```

`replay` 无参数时依次解码指定回合并汇报帧数，`--out` 导出 PPM 序列到新目录，`--show` 需要桌面与 Tk，按标称帧周期等待，实际速度受解码耗时影响。全过程不访问机器人。历史多视角回放显示第一路，检查解码全部 RGB 视角。

默认导出使用嵌入式图像，读回后比对每帧 RGB 和诊断摘要。用 `--video` 可选 H.264，需偶数宽高和支持 H.264 的 PyAV。视频有损压缩，检查逐帧解码、维度、标称时间与跨回合时间区间。另存压缩文件摘要和回合区间，复查时能识别同长度视频被调换的情况。两种模式均重读所有动作和状态，按照 float32 与诊断逐项比较。仅通过回读后才在导出目录写入 `recording.json`。导出若中断应保留暂存、改用新输出目录重试。

LeRobot 0.5.1 的 [视频拼接实现](https://github.com/huggingface/lerobot/blob/v0.5.1/src/lerobot/datasets/video_utils.py#L488-L532) 使用操作系统默认文本编码写入带单引号的绝对路径。在中文 Windows 路径下默认编码可能与 FFmpeg 不一致。遇到非 ASCII 路径或引号等特殊字符，导出器会在本次新建目录内逐集调用 `finalize()` 和 `resume()`，让每个回合独占一个 MP4 文件。原始暂存和其他数据目录均保持不变。

旧工作站上的完整 LeRobot v3.0 目录可用同一个 `check` 只读全检，或用 `replay` 抽检指定回合。若目录缺文件或格式早于 v3.0，应在另一个目录制作副本，使用与旧数据对应的官方工具转换副本。此命令不自动下载、转换或改写原数据。HF 的 Arrow 缓存由依赖管理，必要时在启动 Python 前设置 `HF_DATASETS_CACHE` 为可写的私有目录。

## 数据准入

状态采样时刻不得早于配对图像。实采帧需要发送起始时刻和一致的目标读回证据。导出后同时核对诊断记录与数据集帧数。旧数据缺少这些字段时应从原始记录核对，避免用估算时刻填补。
