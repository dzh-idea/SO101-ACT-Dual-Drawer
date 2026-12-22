"""Never use the operator's model or dataset caches during tests."""

import os
from tempfile import TemporaryDirectory

from pathlib import Path

cache_dir = Path(os.environ.get("SO101_TEST_CACHE", Path(__file__).resolve().parents[1] / ".cache"))
cache_dir = cache_dir.resolve()
cache_dir.mkdir(exist_ok=True, parents=True)
_CACHE = TemporaryDirectory(prefix="", dir=cache_dir, ignore_cleanup_errors=True)
# Datasets 4.8 embeds the cache path a second time in the lock filename.
# A relative path makes long Windows checkouts work without a registry edit.
datasets_cache = Path(_CACHE.name) / "d"
if os.name == "nt" and datasets_cache.anchor.casefold() == Path.cwd().anchor.casefold():
    # The runner can also supply a sibling directory outside the checkout.
    relative_cache = Path(os.path.relpath(datasets_cache))
    if len(str(relative_cache)) < len(str(datasets_cache)):
        datasets_cache = relative_cache
if os.name == "nt" and len(_CACHE.name) + len(str(datasets_cache)) + 111 >= 260:
    # Datasets appends a Parquet signature, version and a 64-digit hash.
    # Keep just these disposable index files under a short ignored path.
    local = Path.cwd() / ".cache"
    local.mkdir(exist_ok=True)
    _INDEX = TemporaryDirectory(prefix="", dir=local, ignore_cleanup_errors=True)
    datasets_cache = Path(_INDEX.name).relative_to(Path.cwd())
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
