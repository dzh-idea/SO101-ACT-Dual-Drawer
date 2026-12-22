"""Never use the operator's model or dataset caches during tests."""

import os
from tempfile import TemporaryDirectory, gettempdir

from pathlib import Path

cache_dir = Path(os.environ.get("SO101_TEST_CACHE", Path(__file__).resolve().parents[1] / ".cache"))
cache_dir = cache_dir.resolve()
# A checkpoint component may append 130 characters. Datasets 4.8
# repeats the cache path inside its lock filename. Choose an isolated
# directory that accommodates both, even with a nested runner temp path.
if os.name == "nt":
    candidates = (cache_dir, Path.cwd() / ".cache", Path(gettempdir()))
    for candidate in candidates:
        prefix = len(str(candidate)) + 12  # random directory and "d"
        local = candidate.anchor.casefold() == Path.cwd().anchor.casefold()
        repeated = min(prefix, len(os.path.relpath(candidate)) + 12) if local else prefix
        if prefix + 130 < 260 and prefix + repeated + 111 < 260:
            cache_dir = candidate
            break
    else:
        raise RuntimeError("Set SO101_TEST_CACHE to a shorter writable path on Windows")

cache_dir.mkdir(exist_ok=True, parents=True)
_CACHE = TemporaryDirectory(prefix="", dir=cache_dir, ignore_cleanup_errors=True)
datasets_cache = Path(_CACHE.name) / "d"
if os.name == "nt" and datasets_cache.anchor.casefold() == Path.cwd().anchor.casefold():
    relative_cache = Path(os.path.relpath(datasets_cache))
    if len(str(relative_cache)) < len(str(datasets_cache)):
        datasets_cache = relative_cache
os.environ.update(
    HF_HOME=_CACHE.name,
    HF_DATASETS_CACHE=str(datasets_cache),
    HF_HUB_CACHE=_CACHE.name + "/hub",
    TORCH_HOME=_CACHE.name + "/torch",
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    WANDB_MODE="disabled",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
)
