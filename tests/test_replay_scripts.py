"""Exercise the standalone plotting and external-data checks without a network."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_never_fetches_by_default(tmp_path, monkeypatch):
    ref = script("replay_reference")
    monkeypatch.setattr(ref, "urlopen", lambda *args, **kwargs: pytest.fail("Network access"))
    with pytest.raises(FileNotFoundError):
        ref.verify(tmp_path)
    path = tmp_path / "config.json"
    ref.FILES = {path.name: (3, sha256(b"one").hexdigest())}
    path.write_bytes(b"two")
    with pytest.raises(ValueError, match="SHA-256"):
        ref.verify(tmp_path, fetch=True)
    assert path.read_bytes() == b"two"
    path.write_bytes(b"one")
    ref.verify(tmp_path, fetch=True)


def test_reference_requires_separate_download_and_analysis(tmp_path, monkeypatch):
    ref = script("replay_reference")
    for flags in [[], ["--fetch", "--trace", "unused"]]:
        monkeypatch.setattr(sys, "argv", ["reference", str(tmp_path), *flags])
        with pytest.raises(SystemExit) as exc:
            ref.main()
        assert exc.value.code == 2


def test_plot_rejects_physical_or_inconsistent_data(tmp_path):
    plot = script("plot_replay")
    trace = tmp_path / "trace.jsonl"
    first = dict(
        source="mock", episode=2, frame=0, image_ns=1, bounds=[[-1, 1]] * 6, guarded_target=[0] * 6
    )
    second = dict(first, frame=1, image_ns=2)
    for change in [
        dict(source="leader"),
        dict(episode=1),
        dict(image_ns=1),
        dict(guarded_target=[2] * 6),
    ]:
        trace.write_text(json.dumps(first) + "\n" + json.dumps(second | change))
        with pytest.raises(ValueError):
            plot.read_trace(trace)
    trace.write_text(json.dumps(first) + "\n" + json.dumps(second))
    assert plot.read_trace(trace) == [first, second]
