"""Real LeRobotDataset round trips. Optional on a base-only installation."""

from pathlib import Path

import pytest

from so101_drawer.data import Store, check, export_lerobot, replay
from so101_drawer.schema import IMAGE_KEY

pytestmark = pytest.mark.integration


def test_control_driver_to_actual_dataset(tmp_path):
    """Exercise the same limit and quantization code as hardware sessions."""
    pytest.importorskip("lerobot")
    from so101_drawer.bench import Bench
    from so101_drawer.control import Limits, Session
    from so101_drawer.data_lerobot import _open

    limits = Limits.load(Path(__file__).resolve().parents[1] / "configs/control.example.json")
    rig = Bench()
    store = Store(
        tmp_path / "stage",
        fps=rig.fps,
        width=rig.width,
        height=rig.height,
        task="offline bench",
        source="mock",
    )
    session = Session(rig, limits, clock=rig.clock)
    draft = store.begin()
    logs = [session.step(draft) for _ in range(5)]
    session.close()
    draft.save()
    assert logs[0]["raw"][2] - logs[0]["state"][2] > limits.relative[2]
    assert abs(logs[0]["action"][2] - logs[0]["state"][2]) <= limits.step[2]
    export_lerobot(store.root, tmp_path / "data")
    ds = _open(tmp_path / "data")
    assert len(ds) == len(rig.commands)
    for n, command in enumerate(rig.commands):
        assert ds[n]["action"].tolist() == pytest.approx(command)
        assert ds[n]["observation.state"].tolist() == pytest.approx(logs[n]["state"])
        assert ds[n]["action"].tolist() != pytest.approx(logs[n]["raw"])


@pytest.mark.parametrize(
    "video,dirname",
    [(False, "dataset"), (True, "dataset"), (True, "模拟视频")],
    ids=["embedded-image", "h264", "h264-unicode"],
)
def test_actual_dataset_after_clipping(tmp_path, video, dirname):
    pytest.importorskip("lerobot")
    from so101_drawer.data_lerobot import _open

    stage = tmp_path / "stage"
    out = tmp_path / dirname
    store = Store(stage, fps=30, width=64, height=64, task="synthetic task", source="mock")
    for i in range(2):
        episode = store.begin()
        for j in range(4):
            t = 1_000_000_000 + j * 33_333_333
            rgb = bytes([40 + 100 * i, 40 + 40 * j, 100]) * (64 * 64)
            state = [i, 0, j, 0, 0, 50]
            raw = [i, 0, j + 18, 0, 0, 50]
            sent = [q + max(-3, min(3, r - q)) for r, q in zip(raw, state, strict=True)]
            episode.append(
                rgb,
                dict(
                    state=state,
                    action=sent,
                    raw=raw,
                    sent=True,
                    frame_number=j,
                    image_ns=t,
                    state_ns=t + 1,
                    send_ns=t + 2,
                    device_ms=None,
                    clock_domain=None,
                ),
            )
        episode.save()
    result = export_lerobot(stage, out, video=video)
    assert result["episodes"] == 2 and result["frames"] == 8
    assert result["changed_targets"] == 8 and result["action_semantics"] == "sent_target"
    assert result["video_keys"] == ([IMAGE_KEY] if video else [])
    if video and not dirname.isascii():
        assert len(list((out / "videos").rglob("*.mp4"))) == 2
    dataset = _open(out)
    item = dataset[5]
    assert item["action"][2].item() == 4
    assert item["observation.state"][2].item() == 1
    assert item["episode_index"].item() == item["frame_index"].item() == 1
    assert item[IMAGE_KEY].shape == (3, 64, 64)
    assert abs(item[IMAGE_KEY][0, 0, 0].item() * 255 - 140) < 10
    assert abs(item[IMAGE_KEY][1, 0, 0].item() * 255 - 80) < 10
    assert replay(out, 0)["frames"] == 4
    with pytest.raises(FileExistsError):
        export_lerobot(stage, out)
    assert check(out) == result
    if video and not dirname.isascii():
        first, second = sorted((out / "videos").rglob("*.mp4"))
        first.write_bytes(second.read_bytes())
        with pytest.raises(ValueError, match="video file"):
            check(out)
    # Simulate an older v3 transfer containing only upstream files, with
    # no recording contract or monotonic clocks. Never edit the source.
    if not video:
        import shutil

        old = tmp_path / "upstream-only"
        for name in ("meta", "data"):
            shutil.copytree(out / name, old / name)
        info = check(old)
        assert info["sync"] == "unassessable_without_host_timestamps"
        assert info["action_semantics"] == "unknown"
        from so101_drawer.data_lerobot import GripperScale

        checked = check(old, gripper=GripperScale("percent"))
        assert checked["gripper_percent_range"] == {"state": [50, 50], "action": [50, 50]}
        assert checked["source"] == "unverified" and checked["action_semantics"] == "unknown"
        with pytest.raises(ValueError, match="specified input"):
            check(old, gripper=GripperScale("fraction"))
        with pytest.raises(ValueError, match="override"):
            check(out, gripper=GripperScale("percent"))
