"""Provenance records for EmoPyLab runs: what was run, where, what came out, and a way to check it later.

Three kinds of JSON records are produced, each closed by a SHA-256 checksum:

* the **campaign manifest** (:func:`build_campaign_manifest`) holds the configuration, the selection and the seed
  plan. Its ``manifest_sha256`` covers only those deterministic fields, so two campaigns with the same configuration
  and seeds have the same digest on any machine and at any time. The software environment and the timestamp are
  stored next to the digest, not inside it;
* the **run sidecar** (:func:`build_run_sidecar`) describes one optimization run: seed, budget, metrics, the software
  environment, digests of the final objective matrix F and decision matrix X, and digests of the files written;
* the **decision record** (:func:`build_mcdm_record`) stores an MCDM decision: method, weights, ranking, the selected
  objective vector and the decision vector recovered for it.

Sidecars and decision records carry ``payload_sha256``, a checksum over every other field of the record, and
``result_sha256``, a digest over the deterministic outcome only (it is identical for two bit-identical reruns).
:func:`verify_manifest`, :func:`verify_record` and :func:`verify_directory` recompute all of them, which is what
``emopylab verify <dir>`` runs.

A matching checksum shows that a record was not altered after it was written. It does not show that a rerun on
another machine reproduces the numbers: floating-point results can differ across BLAS builds, accelerators and
library versions, which is why the environment is recorded with every run.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from core.execution.reproducibility import (
    _canonical_json_dumps,
    _sha256_text,
    create_run_sidecar_metadata,
    generate_experiment_manifest,
)

__all__ = [
    "PROVENANCE_SCHEMA_VERSION",
    "MANIFEST_DETERMINISTIC_KEYS",
    "array_sha256",
    "file_sha256",
    "canonical_json",
    "environment_fingerprint",
    "seal",
    "verify_seal",
    "build_campaign_manifest",
    "build_run_sidecar",
    "build_mcdm_record",
    "verify_manifest",
    "verify_record",
    "verify_directory",
]

PROVENANCE_SCHEMA_VERSION = 2
SEAL_FIELD = "payload_sha256"

#: Fields of a campaign manifest covered by ``manifest_sha256`` (see ``build_execution_manifest``).
MANIFEST_DETERMINISTIC_KEYS: tuple[str, ...] = (
    "manifest_version",
    "config",
    "config_hash",
    "selection",
    "seed_plan",
    "execution_backend",
    "execution_backend_label",
)

_ENVIRONMENT_PACKAGES: tuple[str, ...] = (
    "numpy", "scipy", "numba", "torch", "jax", "jaxlib", "mlx", "cupy", "cupy-cuda12x", "psutil", "PySide6",
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json(data: Any) -> str:
    """Canonical JSON text of ``data`` (sorted keys, no whitespace, NumPy values converted)."""
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def _plain(data: Any) -> Any:
    """``data`` as plain JSON types, exactly as it will read back from disk."""
    return json.loads(canonical_json(data))


def array_sha256(values: Any) -> str:
    """SHA-256 of an array, independent of memory layout: shape, then little-endian float64 values in C order."""
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(("x".join(str(int(s)) for s in arr.shape) + ";").encode("ascii"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_fingerprint() -> dict[str, Any]:
    """Software environment of this process: interpreter, operating-system kernel, EmoPyLab and backend builds.

    Package versions come from the installed distribution metadata, so nothing heavy is imported.
    ``environment_sha256`` is the digest of all other fields.
    """
    packages: dict[str, str] = {}
    for name in _ENVIRONMENT_PACKAGES:
        try:
            packages[name] = importlib_metadata.version(name)
        except Exception:  # noqa: BLE001
            continue
    try:
        from version import __version__ as emopylab_version
    except Exception:  # noqa: BLE001
        emopylab_version = "unknown"
    env: dict[str, Any] = {
        "emopylab": str(emopylab_version),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.system(),
        "os_kernel": platform.release(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "byteorder": sys.byteorder,
        "packages": packages,
    }
    env["environment_sha256"] = _sha256_text(_canonical_json_dumps(env))
    return env


def seal(record: Mapping[str, Any], field: str = SEAL_FIELD) -> dict[str, Any]:
    """Return ``record`` as plain JSON types with ``field`` set to the SHA-256 of all its other fields."""
    body = _plain({k: v for k, v in record.items() if k != field})
    body[field] = _sha256_text(_canonical_json_dumps(body))
    return body


def verify_seal(record: Mapping[str, Any], field: str = SEAL_FIELD) -> bool:
    """True when ``record[field]`` equals the SHA-256 of all other fields."""
    stored = record.get(field)
    if not isinstance(stored, str) or not stored:
        return False
    body = _plain({k: v for k, v in record.items() if k != field})
    return _sha256_text(_canonical_json_dumps(body)) == stored


def build_campaign_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    """Campaign manifest: the deterministic ``manifest_sha256`` of the configuration plus the environment."""
    manifest = generate_experiment_manifest(dict(config))
    manifest["provenance_schema_version"] = PROVENANCE_SCHEMA_VERSION
    manifest["environment"] = environment_fingerprint()
    return _plain(manifest)


def _artifact_entry(path: str | Path, base_dir: Path | None) -> dict[str, Any]:
    p = Path(path)
    try:
        name = Path(os.path.relpath(p, base_dir)).as_posix() if base_dir is not None else p.name
    except ValueError:  # different drives on Windows
        name = p.name
    return {"file": name, "sha256": file_sha256(p), "bytes": int(p.stat().st_size)}


def build_run_sidecar(
    *,
    algorithm_name: str,
    problem_name: str,
    run_index: int,
    seed: int,
    n_eval: int,
    n_gen: int,
    pop_size: int,
    runtime_seconds: float,
    metrics: Mapping[str, float] | None = None,
    backend: str = "cpu",
    F: Any = None,
    X: Any = None,
    G: Any = None,
    files: Iterable[str | Path] = (),
    base_dir: str | Path | None = None,
    n_obj: int | None = None,
    n_var: int | None = None,
    parameters: Mapping[str, Any] | None = None,
    manifest_sha256: str | None = None,
    mcdm: Mapping[str, Any] | None = None,
    embed_arrays: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sealed sidecar of one run.

    ``F``/``X``/``G`` are digested with :func:`array_sha256` (and embedded when ``embed_arrays`` is true);
    ``files`` are the artifacts already written to disk, digested with :func:`file_sha256`.
    """
    sidecar = create_run_sidecar_metadata(
        algorithm_name=algorithm_name,
        problem_name=problem_name,
        run_index=run_index,
        seed=seed,
        n_eval=n_eval,
        n_gen=n_gen,
        pop_size=pop_size,
        runtime_seconds=runtime_seconds,
        metrics=dict(metrics or {}),
        backend=backend,
        extra=dict(extra) if extra else None,
    )
    sidecar["provenance_schema_version"] = PROVENANCE_SCHEMA_VERSION
    if n_obj is not None:
        sidecar["n_obj"] = int(n_obj)
    if n_var is not None:
        sidecar["n_var"] = int(n_var)
    if parameters:
        sidecar["parameters"] = dict(parameters)
    if manifest_sha256:
        sidecar["manifest_sha256"] = str(manifest_sha256)

    arrays: dict[str, Any] = {}
    for label, values in (("F", F), ("X", X), ("G", G)):
        if values is None:
            continue
        arr = np.asarray(values, dtype=float)
        arrays[label] = {"shape": [int(s) for s in arr.shape], "sha256": array_sha256(arr)}
        if embed_arrays:
            arrays[label]["values"] = arr.tolist()
    base = Path(base_dir) if base_dir is not None else None
    sidecar["artifacts"] = {"arrays": arrays, "files": [_artifact_entry(p, base) for p in files]}
    if mcdm:
        sidecar["mcdm"] = dict(mcdm)
    sidecar["environment"] = environment_fingerprint()

    sidecar["result_sha256"] = _sha256_text(_canonical_json_dumps(_plain({
        "algorithm_name": sidecar["algorithm_name"],
        "problem_name": sidecar["problem_name"],
        "seed": sidecar["seed"],
        "n_eval": sidecar["n_eval"],
        "n_gen": sidecar["n_gen"],
        "pop_size": sidecar["pop_size"],
        "n_obj": sidecar.get("n_obj"),
        "n_var": sidecar.get("n_var"),
        "arrays": {k: {"shape": v["shape"], "sha256": v["sha256"]} for k, v in arrays.items()},
    })))
    return seal(sidecar)


def build_mcdm_record(
    *,
    method: str,
    weights: Sequence[float],
    scores: Sequence[float],
    selected_index: int,
    selected_objectives: Sequence[float],
    selected_decision: Sequence[float] | None = None,
    selected_constraints: Sequence[float] | None = None,
    front: Any = None,
    run_reference: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sealed record of an MCDM decision: weights, full ranking, the chosen point and its decision vector."""
    score_arr = np.asarray(scores, dtype=float).reshape(-1)
    # every implemented method either maximizes (TOPSIS closeness, PROMETHEE net flow) or minimizes its score;
    # the ranking is stored best-first, anchored on the selected index.
    sel = int(selected_index)
    descending = bool(score_arr.size and score_arr[sel] >= np.nanmax(score_arr))
    order = np.argsort(-score_arr if descending else score_arr, kind="stable")
    record: dict[str, Any] = {
        "kind": "emopylab_mcdm_decision",
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "method": str(method),
        "weights": [float(w) for w in np.asarray(weights, dtype=float).reshape(-1)],
        "selected_index": sel,
        "selected_objectives": [float(v) for v in np.asarray(selected_objectives, dtype=float).reshape(-1)],
        "scores": score_arr.tolist(),
        "ranking_best_first": [int(i) for i in order],
        "score_direction": "higher_is_better" if descending else "lower_is_better",
        "timestamp_iso": datetime.now().astimezone().isoformat(),
    }
    if selected_decision is not None:
        record["selected_decision"] = [float(v) for v in np.asarray(selected_decision, dtype=float).reshape(-1)]
    if selected_constraints is not None:
        record["selected_constraints"] = [float(v) for v in np.asarray(selected_constraints, dtype=float).reshape(-1)]
    if front is not None:
        arr = np.asarray(front, dtype=float)
        record["front"] = {"shape": [int(s) for s in arr.shape], "sha256": array_sha256(arr)}
    if run_reference:
        record["run_reference"] = dict(run_reference)
    if extra:
        record["extra"] = dict(extra)
    record["result_sha256"] = _sha256_text(_canonical_json_dumps(_plain({
        k: record[k] for k in ("method", "weights", "selected_index", "selected_objectives", "scores")
    } | {"front": record.get("front"), "selected_decision": record.get("selected_decision")})))
    return seal(record)


def verify_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute ``config_hash`` and ``manifest_sha256`` of a campaign manifest."""
    issues: list[str] = []
    stored = str(manifest.get("manifest_sha256", "") or "")
    if not stored:
        issues.append("manifest_sha256 is missing")
    config = manifest.get("config")
    if "config_hash" in manifest:
        if _sha256_text(_canonical_json_dumps(config)) != manifest.get("config_hash"):
            issues.append("config_hash does not match the stored configuration")
    payload = {key: manifest[key] for key in MANIFEST_DETERMINISTIC_KEYS if key in manifest}
    recomputed = _sha256_text(_canonical_json_dumps(payload))
    if stored and recomputed != stored:
        issues.append("manifest_sha256 does not match the deterministic fields")
    env = manifest.get("environment")
    if isinstance(env, Mapping) and "environment_sha256" in env:
        body = {k: v for k, v in env.items() if k != "environment_sha256"}
        if _sha256_text(_canonical_json_dumps(body)) != env.get("environment_sha256"):
            issues.append("environment_sha256 does not match the stored environment")
    return {"kind": "manifest", "ok": not issues, "issues": issues, "sha256": stored, "recomputed": recomputed}


def verify_record(record: Mapping[str, Any], base_dir: str | Path | None = None) -> dict[str, Any]:
    """Check the seal of a run sidecar or decision record and re-hash every artifact file it lists."""
    issues: list[str] = []
    if SEAL_FIELD not in record:
        issues.append(f"{SEAL_FIELD} is missing (record written by a release without sealed sidecars)")
    elif not verify_seal(record):
        issues.append(f"{SEAL_FIELD} does not match the record contents")
    artifacts = record.get("artifacts") if isinstance(record.get("artifacts"), Mapping) else {}
    for label, entry in (artifacts.get("arrays") or {}).items():
        if isinstance(entry, Mapping) and "values" in entry:
            if array_sha256(entry["values"]) != entry.get("sha256"):
                issues.append(f"embedded array {label} does not match its sha256")
    base = Path(base_dir) if base_dir is not None else None
    checked = 0
    for entry in artifacts.get("files") or []:
        name = str(entry.get("file", ""))
        path = (base / name) if base is not None else Path(name)
        if not path.is_file():
            issues.append(f"artifact file is missing: {name}")
            continue
        checked += 1
        if file_sha256(path) != entry.get("sha256"):
            issues.append(f"artifact file was modified: {name}")
    return {"kind": str(record.get("kind", "run_sidecar")), "ok": not issues, "issues": issues,
            "sha256": str(record.get(SEAL_FIELD, "")), "files_checked": checked}


def verify_directory(directory: str | Path) -> dict[str, Any]:
    """Verify every manifest (``manifest*.json``), run sidecar (``meta_*.json``) and decision record
    (``mcdm_*.json``) below ``directory``, and that each sidecar points to a manifest present there."""
    root = Path(directory)
    reports: list[dict[str, Any]] = []
    manifest_digests: set[str] = set()

    def _load(path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    for path in sorted(root.rglob("manifest*.json")):
        try:
            report = verify_manifest(_load(path))
        except Exception as exc:  # noqa: BLE001
            report = {"kind": "manifest", "ok": False, "issues": [f"unreadable: {exc}"]}
        report["file"] = str(path.relative_to(root))
        if report.get("ok") and report.get("sha256"):
            manifest_digests.add(str(report["sha256"]))
        reports.append(report)

    for pattern in ("meta_*.json", "mcdm_*.json"):
        for path in sorted(root.rglob(pattern)):
            try:
                record = _load(path)
                report = verify_record(record, base_dir=path.parent)
                linked = record.get("manifest_sha256")
                if linked and manifest_digests and linked not in manifest_digests:
                    report["ok"] = False
                    report["issues"].append("manifest_sha256 points to no valid manifest in this directory")
            except Exception as exc:  # noqa: BLE001
                report = {"kind": "record", "ok": False, "issues": [f"unreadable: {exc}"]}
            report["file"] = str(path.relative_to(root))
            reports.append(report)

    failed = [r for r in reports if not r.get("ok")]
    return {"directory": str(root), "n_records": len(reports), "n_failed": len(failed),
            "ok": bool(reports) and not failed, "records": reports}
