# Recording and validating demonstrations

[Workstation guide](workstation.md) · [ACT training](act.md) · [Journal implementation](../src/so101_drawer/data.py) · [LeRobot adapter](../src/so101_drawer/data_lerobot.py)

## What an action means

A recording has one source, one task, one joint order and one front RGB stream. The intervention point is the follower's command register. The project stores three vectors for every accepted frame.

| Field | Meaning |
| --- | --- |
| `raw` | Requested positions from the leader before limiting |
| `state` | Measured follower positions paired with the current frame |
| `action` | Quantized goal verified by reading back the written register |

In a physical recording, `requested` must agree with `action`. The record must contain a valid send start time and verified status. A matching goal register alone cannot establish that the arm reached its target. The next state is an independent measurement. The adapter exports the verified target directly, so a training example preserves the effect of both clipping and quantization.

## Local journal

Use one recording process at a time. Keep the journal, LeRobot export and training run in separate private directories.

| Path relative to the journal | Contents |
| --- | --- |
| `recording.json` | Source (`leader` or `mock`), task, frame rate, geometry, image key, units, joint order, action semantics and a private hardware digest for physical captures |
| `episode-000000/frames.rgb` | Contiguous RGB8 frames. At 640 × 480 and 30 Hz, allow about 27.65 MB/s plus export and cache space. |
| `episode-000000/frames.jsonl` | Frame and episode numbers, task, timing, state, request, goal, verification and image digest |
| `episode-000000/commit.json` | Frame count, recording metadata and diagnostic digest |

`Store.begin()` creates a private draft. `save()` closes the files and renames a complete nonempty draft into place. `discard()` acts only on its own unpublished draft. Interrupted `.pending-*` directories appear in the check report and do not count as demonstrations. Never fill a gap in the episode numbers by overwriting an existing recording.

`--add N` requests additional episodes. `--total N` records only the shortfall. Before resuming, the journal checks that episode numbers are continuous, diagnostics match their digests, and the RGB files have the expected lengths. A full check and export also verify every RGB digest.

## Read, replay and export

Run from the project root with the package installed. The journal reader works with the Python standard library. LeRobot conversion and playback require the learning dependencies. Replace `private/capture` with a completed journal, or use the synthetic example in the [README](../README.md).

```bash
python -m so101_drawer.data check private/capture
python -m so101_drawer.data replay private/capture 0 --out private/episode-0
python -m so101_drawer.data export private/capture private/export
python -m so101_drawer.data check private/export
python -m so101_drawer.data replay private/export 0
```

Replay decodes frames without controlling any devices. Use `--out` for a new PPM image directory or `--show` for Tk playback on a desktop. Playback waits one nominal period between decoded frames. For external multi-view datasets, playback displays the first view and the reader checks every RGB view.

The default export embeds images and checks the exact decoded RGB bytes against the journal. Use `--video` for H.264 with even dimensions and a compatible PyAV build. Video is lossy. Validation decodes frames, verifies geometry and episode intervals, and compares stored file digests and intervals to detect replacement. On paths with non-ASCII characters, quotes or line breaks, each episode gets a separate MP4 to avoid ambiguous concatenation paths in LeRobot 0.5.1.

Both modes copy the diagnostic journal into `diagnostics/` and compare the reloaded states, actions and task to the original records. State and action values are checked after conversion to float32. The export receives `recording.json` only after readback succeeds. On interruption, preserve the original journal and export to a fresh directory.

## Inspect an existing recording

Keep the original dataset, training plan and calibration together. Work on a copy. For a LeRobot v3 transfer, look for `meta/info.json`, `meta/tasks.parquet`, `meta/episodes/` and `data/`. A video-backed dataset also needs the corresponding `videos/` shards. Run the check and replay commands above on that directory before selecting a training source.

Check the joint names, units, camera views and meaning of each action against the recording program. A valid upstream dataset can still lack evidence of which goals reached the follower. Keep missing timing or command information marked unknown. A nominal frame rate cannot reconstruct the original skew. Do not append new demonstrations to an old export.

On Windows, keep the project's `--capture=sys` pytest setting when exercising H.264. It leaves native video-library file handles intact. Run [the image and video round-trip tests](../tests/test_data_lerobot.py) before switching decoding libraries or upgrading torchvision.

### Check the gripper convention

In this project, a fully closed gripper reads 0 and fully open reads 100. The other five channels use degrees. A value of 1 could mean one percent, fully open on a fractional scale, or one encoder count. Verify both state and action definitions against the original recorder.

For an external v3 copy without a project manifest, choose **one** of these read-only checks after confirming the source convention. Both features must name the same six joints in project order, ending in `gripper.pos`. The tick endpoints below are examples. Supply the closed and open readings from that recording's calibration.

```bash
python -m so101_drawer.data check private/transfer --gripper-unit percent
python -m so101_drawer.data check private/transfer --gripper-unit fraction
python -m so101_drawer.data check private/transfer --gripper-unit ticks --closed-count 850 --open-count 2850
```

The report gives separate state and action ranges in percent. A fraction is multiplied by 100. Counts use `100 × (count − closed) / (open − closed)`. The audit accepts either orientation with integer endpoints in 0–4095 separated by at least 100 counts. It rejects out-of-range values, fractional ticks and overrides of project recordings. An audit never rewrites samples, verifies the claimed units or makes a transfer eligible for deployment. If the two channels use different scales or their meaning is uncertain, omit the flag and keep the transfer unverified.

## Curate complete episodes

Review every candidate episode before training. For example, after inspecting the first four demonstrations, the following command keeps episodes 0, 2 and 3 in a new journal. Select your own indices in increasing order.

```bash
python -m so101_drawer.data curate private/capture private/reviewed --keep 0 2 3
python -m so101_drawer.data check private/reviewed
```

The command rejects duplicate indices, gaps in frame numbers or sampling intervals, invalid timestamps, corrupt images and existing destinations. It copies whole demonstrations, renumbers them from zero and writes `selection.json` with source indices and diagnostic hashes. The original journal remains intact. Keep an independent record of excluded episodes and reasons. Curating training data must never remove attempted trials from the evaluation table.

## Reading the timing report

- The host uses one monotonic clock. Record the device timestamp, frame number and clock domain with the same RGB frame. Host and device clocks have different epochs.
- `frame_age_ms` measures `send_ns - image_ns`. `pair_skew_ms` measures `abs(state_ns - image_ns)`. Both use host times converted to milliseconds and nearest-rank p50, p95 and maximum. These measure software timing. Camera exposure and physical sampling may have additional offsets.
- Repeated or reversed frame numbers, reversed host timestamps, a state sampled before the image, invalid send times, changing camera domains and non-increasing device timestamps cause rejection. `skipped_camera_numbers` counts gaps, including jumps to a newer frame. The reader never interpolates missing examples.
- `estimated_missing_slots` also considers host and device intervals separately. Each interval is rounded to the nearest nominal period, with a half period rounded up. The largest gap from the two clocks and the frame counter is counted once. At 30 Hz, a 50 ms interval flags one missed slot even with consecutive IDs. This conservative rule can also flag host scheduling jitter. `episodes_with_gaps` lists the affected episodes. Both curation and training reject those episodes.
- The offline quality screen rejects a frame age or skew above three nominal periods. For project recordings its adjacent state and action thresholds are 45° on arm joints and 50 percentage points on the gripper. The [controller limits](../configs/control.example.json) are separate. `changed_targets` counts all discrepancies between request and accepted goal, including rounding.

The upstream LeRobot v3 timestamp is the frame index divided by the nominal rate. A standalone v3 transfer without this project's host diagnostics returns `unassessable_without_host_timestamps` and `unknown` action semantics. Verify the original command convention before using older recordings. Use matching upstream tools on a separate copy for older formats. The checker requests local data only. Set `HF_DATASETS_CACHE` to a short writable private directory if necessary.
