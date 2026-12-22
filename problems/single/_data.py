"""Locate the numerical benchmark tables without importing a MATLAB runtime."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

# Digests identify the external reference tables used in the scientific audit.
_HASHES = {
    "CEC 2008/CEC2008.mat": "ea4567cc3c47c0d1bf3fe5efaa6196240b05f1402c255d95f2fcf318af6b98ad",
    "CEC 2010/CEC2010.mat": "dc8291373fbc29a92d3e16fdce72138afee0531a4d2a4d218669a09fb3e681ae",
    "CEC 2013/CEC2013.mat": "ce6c6c62fea485cfbf54b49d11432b35b950baec2c2950a6f94f55e4111d3a80",
    "CEC 2017/CEC2017.mat": "52eb6ab3257349718daf0acb8936c1437aa352c708f72bcbab9a6289b4751f51",
    "CEC 2020/CEC2020.mat": "2e6208359e47e405be262628bef93ded6bdd21ab65438f408ffde95e86f7f55e",
    "Real-world SOPs/Dataset_CD.mat": "1f3647783fc16c08e3061fddc75db7220c8f7099165944eb92c6e2984f924992",
    "Real-world SOPs/Dataset_MC.mat": "87c5a5c495a35cf5498dec18dedc5a9844676499467127002a3d609ea3cb19c1",
}


@lru_cache(maxsize=1)
def _neighbouring_tables() -> Path | None:
    """The tables in a copy of the benchmark suite kept next to this checkout; their digests are always checked."""
    try:
        return next(iter(sorted(Path(__file__).resolve().parents[3].glob("*/*/Problems/Single-objective optimization"))), None)
    except OSError:
        return None


def data_root() -> Path:
    configured = os.environ.get("EMOPYLAB_BENCHMARK_DATA")
    if configured:
        return Path(configured).expanduser()
    problems = Path(__file__).resolve().parents[1]
    for candidate in problems.iterdir():
        folder = candidate / "Single-objective optimization"
        if folder.is_dir():
            return folder
    return _neighbouring_tables() or Path(__file__).parent / "_data"


@lru_cache(maxsize=64)
def _verified(path: str, expected: str, mtime_ns: int, size: int) -> bool:
    """Compare the digest once per version of the file (``mtime_ns`` and ``size`` are part of the cache key)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected


def benchmark_path(relative: str) -> Path:
    expected = _HASHES[relative]
    path = data_root() / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing {relative}. Set EMOPYLAB_BENCHMARK_DATA to its benchmark root.")
    stat = path.stat()
    if not _verified(str(path), expected, stat.st_mtime_ns, stat.st_size):
        raise ValueError(f"SHA-256 mismatch for benchmark table {relative}")
    return path
