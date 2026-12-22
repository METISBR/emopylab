"""Bounded live telemetry and compressed run history for the interactive workspace.

A long run produces one Pareto-front checkpoint per generation. Keeping all of them in memory makes the process
grow linearly with the number of generations, O(G x N x M). Two pieces keep the workspace bounded:

* :class:`GenerationRingBuffer` holds the last ``B`` checkpoints (``B = 100`` by default) for live inspection.
  When a new checkpoint arrives at a full buffer, the oldest one leaves memory and is handed to an archive.
* :class:`SnapshotArchive` appends evicted checkpoints to a gzip-compressed JSON-lines file, one checkpoint per
  line. Nothing is opened or written until the first eviction, so short runs touch no file.

The buffer size trades memory for how far back a live run can be inspected: the in-memory window costs
``B x N x M`` float64 values (about 0.24 MB for B = 100, N = 100, M = 3), a smaller B forgets earlier, and a
larger B only adds history that the archive already keeps on disk.

The run history written at the end of every execution uses the same idea: :func:`append_history_entry` appends
one compressed line per execution instead of re-reading and re-writing the whole history, and
:func:`load_history` reads it back (together with a legacy ``results.json`` if one exists).
:func:`export_history_parquet` writes a columnar summary when ``pyarrow`` is installed.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

__all__ = [
    "DEFAULT_WINDOW",
    "HISTORY_ARCHIVE_NAME",
    "LEGACY_HISTORY_NAME",
    "GenerationRingBuffer",
    "SnapshotArchive",
    "append_history_entry",
    "iter_json_chunks",
    "loads_in_pieces",
    "write_json_atomic",
    "load_history",
    "history_exists",
    "clear_history",
    "export_history_parquet",
]

DEFAULT_WINDOW = 100
HISTORY_ARCHIVE_NAME = "results.jsonl.gz"
LEGACY_HISTORY_NAME = "results.json"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


#: Containers are opened piece by piece down to this depth. A stored execution keeps its runs at depth 5
#: (entry > payload > results > algorithm > run), so every run becomes a piece of its own.
_PIECE_DEPTH = 5
_ENCODER = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), default=_json_default)


def iter_json_chunks(obj: Any, depth: int = _PIECE_DEPTH) -> Iterator[str]:
    """Encode ``obj`` as compact JSON in many small strings.

    ``json.dumps`` holds the interpreter lock until the whole document is encoded: for a campaign of a thousand runs
    that freezes the interface for seconds even when the call is made from another thread. Between two pieces the
    other threads can run.
    """
    if depth > 0 and isinstance(obj, dict) and obj:
        opening = "{"
        for key, value in obj.items():
            # A one-entry document gives the key exactly as json would write it (numbers, None and booleans included).
            yield opening + _ENCODER.encode({key: 0})[1:-2]
            yield from iter_json_chunks(value, depth - 1)
            opening = ","
        yield "}"
    elif depth > 0 and isinstance(obj, (list, tuple)) and obj:
        opening = "["
        for value in obj:
            yield opening
            yield from iter_json_chunks(value, depth - 1)
            opening = ","
        yield "]"
    else:
        yield _ENCODER.encode(obj)


def write_json_atomic(path: str | Path, obj: Any) -> None:
    """Write ``obj`` as compact JSON. The previous file stays intact until the new one is complete on disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(partial, "w", encoding="utf-8") as handle:
            for chunk in iter_json_chunks(obj):
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


_DECODER = json.JSONDecoder()
_SPACE = re.compile(r"[ \t\n\r]*")


def loads_in_pieces(text: str) -> Any:
    """``json.loads`` for large documents, decoding one run at a time (see :func:`iter_json_chunks`)."""
    if len(text) < 1_000_000:
        return json.loads(text)
    skip = lambda i: _SPACE.match(text, i).end()  # noqa: E731

    def read(i: int, depth: int) -> tuple[Any, int]:
        i = skip(i)
        kind = text[i:i + 1]
        if depth <= 0 or kind not in ("{", "["):
            return _DECODER.raw_decode(text, i)
        closing = "}" if kind == "{" else "]"
        out: Any = {} if kind == "{" else []
        i = skip(i + 1)
        if text[i:i + 1] == closing:
            return out, i + 1
        while True:
            if kind == "{":
                key, i = _DECODER.raw_decode(text, skip(i))
                i = skip(i)
                if not isinstance(key, str) or text[i:i + 1] != ":":
                    raise json.JSONDecodeError("Expecting ':' delimiter", text, i)
                out[key], i = read(i + 1, depth - 1)
            else:
                value, i = read(i, depth - 1)
                out.append(value)
            i = skip(i)
            mark = text[i:i + 1]
            i += 1
            if mark == closing:
                return out, i
            if mark != ",":
                raise json.JSONDecodeError("Expecting ',' delimiter", text, i - 1)

    value, end = read(0, _PIECE_DEPTH)
    if skip(end) != len(text):
        raise json.JSONDecodeError("Extra data", text, end)
    return value


def _append_gzip_line(path: Path, record: Any) -> int:
    """Append one JSON line as its own gzip member (concatenated members read back as one stream)."""
    # Compressed in memory first, so an encoding error leaves no truncated line behind.
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6) as member:
        for chunk in iter_json_chunks(record):
            member.write(chunk.encode("utf-8"))
        member.write(b"\n")
    data = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as handle:
        handle.write(data)
    return len(data)


def _read_gzip_lines(path: Path) -> Iterator[Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield loads_in_pieces(line)
            except json.JSONDecodeError:
                continue  # a line cut short by an interrupted write does not invalidate the rest


class SnapshotArchive:
    """Append-only, gzip-compressed JSON-lines store for generational checkpoints."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.n_written = 0
        self.bytes_written = 0

    def append(self, checkpoint: dict[str, Any]) -> None:
        self.bytes_written += _append_gzip_line(self.path, checkpoint)
        self.n_written += 1

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self.path.is_file():
            yield from _read_gzip_lines(self.path)


class GenerationRingBuffer:
    """Sliding window over the last ``capacity`` generational checkpoints of a run.

    ``push`` stores a checkpoint (evaluation counter and objective matrix). Once the window is full the oldest
    checkpoint is evicted to ``archive`` (a :class:`SnapshotArchive`, a path, a callable, or a zero-argument factory
    returning one of those; ``None`` discards it). Memory use is therefore bounded by ``capacity`` checkpoints
    however long the run is.
    """

    def __init__(self, capacity: int = DEFAULT_WINDOW, archive: Any = None) -> None:
        self.capacity = max(1, int(capacity))
        self._window: deque[dict[str, Any]] = deque()
        self._archive_spec = archive
        self._archive: Any = None
        self.n_pushed = 0
        self.n_evicted = 0

    def _resolve_archive(self) -> Any:
        if self._archive is None and self._archive_spec is not None:
            spec = self._archive_spec
            if callable(spec) and not isinstance(spec, SnapshotArchive):
                try:
                    produced = spec()          # zero-argument factory (lazy path creation)
                except TypeError:
                    produced = spec            # a sink callable taking the checkpoint
                spec = produced
            if isinstance(spec, (str, Path)):
                spec = SnapshotArchive(spec)
            self._archive = spec
        return self._archive

    def push(self, n_eval: int, front: Any, **extra: Any) -> None:
        checkpoint = {"n_eval": int(n_eval), "front": np.array(front, dtype=float, copy=True)}
        if extra:
            checkpoint.update(extra)
        self._window.append(checkpoint)
        self.n_pushed += 1
        while len(self._window) > self.capacity:
            evicted = self._window.popleft()
            self.n_evicted += 1
            sink = self._resolve_archive()
            if sink is None:
                continue
            try:
                if isinstance(sink, SnapshotArchive):
                    sink.append(evicted)
                elif callable(sink):
                    sink(evicted)
            except Exception:  # noqa: BLE001  (telemetry must never interrupt an optimization run)
                pass

    def __len__(self) -> int:
        return len(self._window)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._window)

    def window(self) -> list[dict[str, Any]]:
        """The checkpoints currently in memory, oldest first."""
        return list(self._window)

    def latest(self) -> dict[str, Any] | None:
        return self._window[-1] if self._window else None

    def nbytes(self) -> int:
        """Bytes held by the objective matrices of the window."""
        return int(sum(np.asarray(c["front"]).nbytes for c in self._window))

    def summary(self) -> dict[str, Any]:
        archive = self._archive if isinstance(self._archive, SnapshotArchive) else None
        return {
            "capacity": self.capacity,
            "checkpoints_in_memory": len(self._window),
            "checkpoints_total": self.n_pushed,
            "checkpoints_archived": self.n_evicted if self._archive is not None else 0,
            "window_n_eval": [int(c["n_eval"]) for c in self._window],
            "window_bytes": self.nbytes(),
            "archive_file": str(archive.path) if archive is not None else None,
            "archive_bytes": int(archive.bytes_written) if archive is not None else 0,
        }


def append_history_entry(results_dir: str | Path, entry: dict[str, Any]) -> Path:
    """Append one execution to the compressed run history of ``results_dir`` and return the archive path."""
    path = Path(results_dir) / HISTORY_ARCHIVE_NAME
    _append_gzip_line(path, entry)
    return path


def history_exists(results_dir: str | Path) -> bool:
    root = Path(results_dir)
    return (root / HISTORY_ARCHIVE_NAME).is_file() or (root / LEGACY_HISTORY_NAME).is_file()


def load_history(results_dir: str | Path) -> list[dict[str, Any]]:
    """All stored executions, oldest first: the legacy ``results.json`` (if any), then the compressed archive."""
    root = Path(results_dir)
    history: list[dict[str, Any]] = []
    legacy = root / LEGACY_HISTORY_NAME
    if legacy.is_file():
        try:
            text = legacy.read_text(encoding="utf-8")
            data = loads_in_pieces(text) if text.strip() else []
            if isinstance(data, list):
                history.extend(item for item in data if isinstance(item, dict))
        except Exception:  # noqa: BLE001
            pass
    archive = root / HISTORY_ARCHIVE_NAME
    if archive.is_file():
        try:
            history.extend(item for item in _read_gzip_lines(archive) if isinstance(item, dict))
        except Exception:  # noqa: BLE001
            pass
    return history


def clear_history(results_dir: str | Path) -> list[str]:
    """Delete the run history (compressed archive, legacy file and Parquet export). Returns the removed files."""
    root = Path(results_dir)
    removed: list[str] = []
    for name in (HISTORY_ARCHIVE_NAME, LEGACY_HISTORY_NAME, "results.parquet"):
        path = root / name
        if path.is_file():
            path.unlink()
            removed.append(str(path))
    return removed


def export_history_parquet(results_dir: str | Path, out_path: str | Path | None = None) -> Path | None:
    """Write one row per stored run (identity, seed, runtime, metrics) to a Parquet file.

    Returns the path, or ``None`` when ``pyarrow`` is not installed or there is nothing to export.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception:  # noqa: BLE001
        return None

    rows: list[dict[str, Any]] = []
    for entry in load_history(results_dir):
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        results = payload.get("results") if isinstance(payload.get("results"), dict) else {}
        for runs in results.values():
            for run in runs if isinstance(runs, list) else []:
                if not isinstance(run, dict):
                    continue
                row: dict[str, Any] = {
                    "timestamp_iso": str(entry.get("timestamp_iso", "")),
                    "manifest_sha256": str(entry.get("manifest_sha256", "")),
                    "algorithm": str(run.get("algorithm", "")),
                    "problem": str(run.get("problem", "")),
                    "run_index": run.get("run_index"),
                    "seed": run.get("seed"),
                    "n_obj": run.get("n_obj"),
                    "n_var": run.get("n_var"),
                    "evaluations": run.get("evaluations"),
                    "time_s": run.get("time_s"),
                    "backend": str(run.get("backend", "")),
                }
                for name, value in (run.get("metrics") or {}).items():
                    try:
                        row[f"metric_{name}"] = float(value)
                    except (TypeError, ValueError):
                        continue
                rows.append(row)
    if not rows:
        return None
    columns = sorted({key for row in rows for key in row})
    table = pa.table({key: [row.get(key) for row in rows] for key in columns})
    target = Path(out_path) if out_path is not None else Path(results_dir) / "results.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target, compression="zstd")
    return target
