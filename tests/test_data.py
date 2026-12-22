import json

import pytest

from so101_drawer.data import Store, check, main, make_fixture, replay


def _store(root):
    return Store(root, fps=30, width=2, height=2, task="dual drawer test", source="mock")


def _row(n=0):
    t = 1000 + n * 33_333_333
    state = [0, 0, n, 0, -2, 40]
    raw = [0, 0, n + 18, 0, -2, 40]
    action = raw.copy()
    action[2] = min(raw[2], state[2] + 3)
    return dict(
        state=state,
        action=action,
        raw=raw,
        sent=True,
        frame_number=42 + n,
        image_ns=t,
        state_ns=t + 500_000,
        send_ns=t + 3_000_000,
        device_ms=n * 1000 / 30,
        clock_domain="synthetic",
    )


def test_discard_rerecord_and_resume(tmp_path):
    store = _store(tmp_path)
    assert store.remaining(total=2) == 2
    a = store.begin()
    a.append(bytes(12), _row())
    assert store.count() == 0
    assert check(tmp_path)["pending"] == 1
    a.discard()
    b = store.begin()
    b.append(bytes(range(12)), _row())
    b.append(bytes(12), _row(2))
    b.save()
    with pytest.raises(ValueError):
        b.discard()
    resumed = _store(tmp_path)
    assert resumed.count() == 1
    assert resumed.remaining(total=2) == 1
    assert resumed.remaining(add=2) == 2
    assert resumed.remaining(total=0) == 0
    for plan in ({}, {"total": 1, "add": 1}, {"add": -1}):
        with pytest.raises(ValueError):
            resumed.remaining(**plan)
    stats = check(tmp_path)
    assert stats["frame_age_ms"]["p95"] == 3.0
    assert stats["pair_skew_ms"]["p50"] == 0.5
    assert stats["skipped_camera_numbers"] == 1
    assert stats["changed_targets"] == 2
    (first, rgb), (second, _) = list(resumed.frames(0))
    assert rgb == bytes(range(12))
    assert first["action"][2] == 3 and first["raw"][2] == 18 and first["state"][2] == 0
    assert second["frame_index"] == 1 and second["frame_number"] == 44
    with pytest.raises(ValueError):
        Store(tmp_path, fps=30, width=2, height=2, task="dual drawer test", source="leader")


@pytest.mark.parametrize(
    "change",
    [
        {"sent": False},
        {"frame_number": 42},
        {"frame_number": 41},
        {"image_ns": 1},
        {"state_ns": 33_334_332},
        {"send_ns": 150_000_000},
        {"clock_domain": "changed"},
        {"clock_domain": "   "},
        {"device_ms": None},
        {"device_ms": 0},
        {"action": [1, 2]},
        {"raw": [float("nan")] * 6},
        {"state": [100] * 6},
        {"action": [0, 0, 0, 0, 0, 101]},
        {"state_ns": 99_000_000},
    ],
)
def test_bad_samples_taint_draft(tmp_path, change):
    episode = _store(tmp_path).begin()
    episode.append(bytes(12), _row())
    with pytest.raises(ValueError):
        episode.append(bytes(12), _row(1) | change)
    with pytest.raises(ValueError):
        episode.save()
    episode.discard()
    assert _store(tmp_path).count() == 0


def test_replay_and_cross_episode_mix(tmp_path, capsys):
    root = tmp_path / "stage"
    make_fixture(root, episodes=2, frames=3)
    main(["check", str(root)])
    assert json.loads(capsys.readouterr().out)["episodes"] == 2
    out = tmp_path / "frames"
    assert replay(root, 1, out=out)["frames"] == 3
    assert (out / "000002.ppm").read_bytes().endswith(bytes([41, 50, 171]))
    with pytest.raises(FileExistsError):
        replay(root, 1, out=out)
    path = root / "episode-000000"
    other = root / "episode-000001"
    (path / "frames.rgb").write_bytes((other / "frames.rgb").read_bytes())
    with pytest.raises(ValueError, match="RGB mismatch"):
        check(root)
    for f in ["frames.jsonl", "commit.json"]:
        (path / f).write_bytes((other / f).read_bytes())
    with pytest.raises(ValueError, match="wrong episode"):
        check(root)


def test_preserve_foreign_and_distinct_semantics(tmp_path):
    foreign = tmp_path / "original"
    foreign.write_text("original", encoding="utf-8")
    with pytest.raises(ValueError):
        _store(tmp_path)
    assert foreign.read_text(encoding="utf-8") == "original"
    root = tmp_path / "new"
    _store(root)
    manifest = root / "recording.json"
    obj = json.loads(manifest.read_text(encoding="utf-8"))
    obj["action_semantics"] = "raw"
    manifest.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError):
        _store(root)


def test_physical_labels_require_verified_goal_and_readback(tmp_path):
    store = Store(tmp_path, fps=30, width=2, height=2, task="test", source="leader")
    row = _row()
    good = dict(row, requested=row["action"], status="verified", send_start_ns=row["state_ns"])
    for bad in (row, dict(good, requested=row["raw"])):
        draft = store.begin()
        with pytest.raises(ValueError, match="readback"):
            draft.append(bytes(12), bad)
        draft.discard()
    assert store.count() == 0


def test_publication_conflict_never_overwrites(tmp_path):
    store = _store(tmp_path)
    a, b = store.begin(), store.begin()
    a.append(bytes(12), _row())
    b.append(bytes([99]) * 12, _row())
    a.save()
    with pytest.raises(FileExistsError):
        b.save()
    b.discard()
    assert next(store.frames(0))[1] == bytes(12)


def test_cli_fixture_and_replay_retain_provenance(tmp_path, capsys):
    journal = tmp_path / "offline journal"
    main(["fixture", str(journal)])
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "mock" and report["episodes"] == 3 and report["frames"] == 15
    main(["replay", str(journal), "2"])
    assert json.loads(capsys.readouterr().out) == {
        "source": "mock",
        "episode": 2,
        "frames": 5,
        "fps": 30,
    }
    with pytest.raises(FileExistsError):
        main(["fixture", str(journal)])
    assert check(journal) == report


def test_duplicate_metadata_and_invalid_angles_rejected(tmp_path):
    root = tmp_path / "stage"
    store = _store(root)
    ep = store.begin()
    bad = _row()
    bad["raw"][4] = 181
    with pytest.raises(ValueError, match="angle"):
        ep.append(bytes(12), bad)
    ep.discard()
    manifest = root / "recording.json"
    manifest.write_text(manifest.read_text().replace('"fps": 30', '"fps": 60, "fps": 30'))
    with pytest.raises(ValueError, match="duplicate"):
        Store.open(root)


@pytest.mark.parametrize("fault", ["wrist", "clock", "cadence"])
def test_capture_consistency_guard(tmp_path, fault):
    from pathlib import Path
    from so101_drawer.bench import Bench
    from so101_drawer.control import Session, Limits

    limits = Limits.load(Path(__file__).parents[1] / "configs/control.example.json")
    store = Store(tmp_path, fps=30, width=64, height=64, task="test", source="leader", binding="1" * 64)
    draft = store.begin()
    rig = Bench()
    session = Session(rig, limits, clock=rig.clock)
    session.step(draft)
    row = session.step()
    if fault == "wrist":
        row["goal_wrist_tick"] += 1
    elif fault == "clock":
        row["device_ms"] = None
    else:
        for key in ("image_ns", "state_ns", "send_start_ns", "send_ns"):
            row[key] += 100_000_000
    with pytest.raises(ValueError):
        draft.append(bytes(64 * 64 * 3), row)
    draft.discard()
    assert Store.open(tmp_path).count() == 0
