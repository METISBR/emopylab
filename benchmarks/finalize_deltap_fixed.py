"""Camada derivada de indicadores: Delta_p (p = 1) e HV contra UMA referencia por celula.

Problema que este script corrige (verificado em 2026-12-10 no LNCC):
`_calc_pareto_front` do WFG amostra o conjunto de Pareto com o gerador global.
Chamada ao final de cada run, gera uma referencia DIFERENTE por run (mesma seed
=> igual; seed ou consumo de RNG diferentes => diferente). Como `hypervolume`
normaliza os objetivos pelo range da PF e `averaged_hausdorff_distance` mede a
distancia ate ela, tanto o Delta_p quanto o HV das celulas WFG eram calculados
contra uma referencia propria de cada run. DTLZ e MaF tem frente analitica
deterministica e nao sofrem disso.

O que faz:
1. Gera uma referencia WFG por (problema, M) com seed fixa, numa malha
   Das-Dennis mais densa que o default, deduplicada e validada.
2. Reavalia `hausdorff`, `hv` e `hv_fast` de TODOS os fronts salvos (CSV) das
   celulas WFG contra essa referencia, usando o proprio `evaluate_front` da
   framework (mesmo estimador).
3. Escreve a camada derivada em <OUT>/delta_fixed/ (originals intactos em
   manifests/), marcando cada sidecar como derivado com a origem e o selo.
4. Falha alto se qualquer celula nao tiver todos os sidecars reavaliados.

Uso: python benchmarks/finalize_deltap_fixed.py <OUT>
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from typing import Any

import numpy as np

REF_SEED = 20261210
WFG = ["WFG1", "WFG2", "WFG4", "WFG8"]
OBJECTIVES = (5, 8, 10)
DENSE_PARTITIONS = {5: 10, 8: 6, 10: 5}  # ~1000 direcoes Das-Dennis por M
INDICATORS = ["hausdorff", "hv_fast"]  # as duas metricas do artigo
SENS_SEEDS = list(range(1, 11))
SCRIPT = "benchmarks/finalize_deltap_fixed.py"


def _sha256_file(path: str) -> str:
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return ""


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _write_json(path: str, payload: dict[str, Any]) -> bool:
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return True
    except (OSError, ValueError, TypeError):
        return False


def _load_front(path: str) -> np.ndarray | None:
    try:
        front = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))
    except (OSError, ValueError):
        return None
    return front if front.ndim == 2 and front.size else None


def _fixed_reference(prob_name: str, m: int) -> np.ndarray | None:
    """Amostra unica do conjunto de Pareto, com seed fixa e malha mais densa."""
    from core.execution.reproducibility import seed_all_hardware_backends
    from problems.registry import get_problem

    problem = get_problem(prob_name, n_obj=m)
    dirs = None
    try:
        from util.ref_dirs import get_reference_directions

        dirs = get_reference_directions("das-dennis", m, n_partitions=DENSE_PARTITIONS[m])
    except Exception as exc:  # noqa: BLE001
        print(f"[!] {prob_name} M={m}: sem malha Das-Dennis ({type(exc).__name__}); usando o default")
    seed_all_hardware_backends(REF_SEED)
    try:
        if dirs is not None:
            raw = problem._calc_pareto_front(ref_dirs=dirs, n_iterations=100, points_each_iteration=200)
        else:
            raw = problem.pareto_front()
    except Exception as exc:  # noqa: BLE001
        print(f"[!] {prob_name} M={m}: amostragem da referencia falhou: {type(exc).__name__}: {exc}")
        return None
    ref = np.asarray(raw, dtype=float)
    ref = ref[np.isfinite(ref).all(axis=1)]
    ref = np.unique(ref.round(10), axis=0)
    if ref.ndim != 2 or ref.shape[1] != m or ref.shape[0] < 50 or not (ref.max(0) - ref.min(0) > 0).all():
        print(f"[!] {prob_name} M={m}: referencia invalida {ref.shape}")
        return None
    return ref


def _recompute(front: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    from metrics.evaluator import evaluate_front

    # Mesmos parametros do estimador usados na campanha: p = 1 e seed do Sobol
    # do HV = 1 (o runner chama evaluate_front sem "seed" no contexto). Assim a
    # reavaliacao muda APENAS a referencia, e a auditoria separa os dois efeitos.
    return dict(evaluate_front(front, pf_true=ref, metrics=list(INDICATORS), context={"p": 1, "hv_seed": 1, "hv_mc_samples": 2 ** 11}))


def main(out: str) -> int:
    sys.path.insert(0, os.getcwd())
    from metrics.evaluator import averaged_hausdorff_distance
    from problems.registry import get_problem
    from core.execution.reproducibility import seed_all_hardware_backends

    manifests = os.path.join(out, "manifests")
    fixed = os.path.join(out, "delta_fixed")
    refdir = os.path.join(out, "reference")
    tabdir = os.path.join(out, "tables")
    for folder in (fixed, refdir, tabdir):
        os.makedirs(folder, exist_ok=True)
    for old in glob.glob(os.path.join(fixed, "*.json")):
        try:
            os.remove(old)
        except OSError:
            pass

    status: dict[str, Any] = {"reference_seed": REF_SEED, "script": SCRIPT,
                             "script_sha256": _sha256_file(SCRIPT), "p": 1, "cells": {}}
    ok = True
    references: list[tuple[str, int, np.ndarray]] = []

    print("=== referencia fixa por celula WFG e reavaliacao de Delta_p e HV ===")
    for prob in WFG:
        for m in OBJECTIVES:
            if not glob.glob(os.path.join(manifests, f"meta_*_{prob}_M{m}_run*.json")):
                continue  # celula ausente desta campanha: nao gera referencia
            ref = _fixed_reference(prob, m)
            cell = f"{prob}_M{m}"
            if ref is None:
                ok = False
                status["cells"][cell] = {"ok": False, "motivo": "referencia invalida"}
                continue
            digest = hashlib.sha256(ref.round(9).tobytes()).hexdigest()
            try:
                np.save(os.path.join(refdir, f"{cell}.npy"), ref)
            except OSError as exc:
                print(f"[!] nao gravou {cell}.npy: {exc}")
            references.append((prob, m, ref))

            sidecars = sorted(glob.glob(os.path.join(manifests, f"meta_*_{prob}_M{m}_run*.json")))
            expected = len(sidecars)
            done, missing = 0, []
            for sidecar in sidecars:
                name = os.path.basename(sidecar)
                tag = name[len("meta_"):-len(".json")]
                front = _load_front(os.path.join(out, f"front_{tag}.csv"))
                data = _read_json(sidecar)
                if front is None or front.shape[1] != m or data is None:
                    missing.append(tag)
                    continue
                try:
                    values = _recompute(front, ref)
                except Exception as exc:  # noqa: BLE001
                    print(f"[!] {tag}: reavaliacao falhou: {type(exc).__name__}: {exc}")
                    missing.append(tag)
                    continue
                if any(indicator not in values for indicator in ("hausdorff", "hv")):
                    missing.append(tag)
                    continue
                metrics = data.setdefault("metrics", {})
                data["original_metrics"] = {key: metrics.get(key) for key in INDICATORS}
                metrics.update(values)
                data["derived"] = {
                    "kind": "derived_recomputed_indicators",
                    "from_sidecar": name,
                    "from_sidecar_sha256": _sha256_file(sidecar),
                    "script": SCRIPT,
                    "script_sha256": status["script_sha256"],
                    "indicators": INDICATORS,
                    "p": 1,
                    "estimator": {"hv_seed": 1, "mc_samples": {"hv": 100000, "hv_fast": 10000}},
                    "reference": {"kind": "fixed_toolkit_sample", "seed": REF_SEED,
                                  "points": int(ref.shape[0]), "sha256": digest,
                                  "das_dennis_partitions": DENSE_PARTITIONS[m]},
                }
                if _write_json(os.path.join(fixed, name), data):
                    done += 1
                else:
                    missing.append(tag)
            cell_ok = done == expected and expected > 0
            ok = ok and cell_ok
            status["cells"][cell] = {"ok": cell_ok, "expected": expected, "recomputed": done,
                                      "reference_points": int(ref.shape[0]), "reference_sha256": digest,
                                      "missing": missing[:20]}
            print(f"{cell}: referencia {ref.shape[0]} pontos {digest[:12]} | "
                  f"reavaliados {done}/{expected}" + (f" | FALTAM: {missing[:5]}" if missing else ""))

    # celulas nao-WFG: frente analitica deterministica, copiar sem alterar
    for sidecar in sorted(glob.glob(os.path.join(manifests, "meta_*.json"))):
        name = os.path.basename(sidecar)
        if any(f"_{prob}_M" in name for prob in WFG):
            continue
        target = os.path.join(fixed, name)
        if not os.path.exists(target):
            try:
                with open(sidecar, "rb") as source, open(target, "wb") as dest:
                    dest.write(source.read())
            except OSError as exc:
                print(f"[!] nao copiou {name}: {exc}")
                ok = False

    # recorte focal: 30 configuracoes do artigo (30 focais de 32 shards; as duas
    # auxiliares DTLZ2/MaF1 ficam fora da tabela de Delta_p, como no manuscrito)
    focal = os.path.join(out, "delta_focal30")
    os.makedirs(focal, exist_ok=True)
    for old in glob.glob(os.path.join(focal, "*.json")):
        try:
            os.remove(old)
        except OSError:
            pass
    n_focal = 0
    for sidecar in sorted(glob.glob(os.path.join(fixed, "meta_*.json"))):
        name = os.path.basename(sidecar)
        if "_DTLZ2_M5_" in name or "_MaF1_M5_" in name:
            continue
        try:
            with open(sidecar, "rb") as source, open(os.path.join(focal, name), "wb") as dest:
                dest.write(source.read())
            n_focal += 1
        except OSError as exc:
            print(f"[!] nao copiou {name} para delta_focal30: {exc}")
            ok = False
    print(f"delta_focal30: {n_focal} sidecars (30 configuracoes focais; auxiliares fora)")

    total_fixed = len(glob.glob(os.path.join(fixed, "*.json")))
    total_manifests = len(glob.glob(os.path.join(manifests, "meta_*.json")))
    status["total_sidecars"] = {"manifests": total_manifests, "delta_fixed": total_fixed}
    status["ok"] = ok and total_fixed == total_manifests
    _write_json(os.path.join(tabdir, "finalize_status.json"), status)
    print(f"delta_fixed: {total_fixed} sidecars (manifests: {total_manifests}) | status ok={status['ok']}")

    # sensibilidade: quanto o Delta_p de um mesmo front varia com a amostra da referencia
    print("sensibilidade do Delta_p a amostra da referencia (1 front AOS por celula, 10 amostras do default):")
    with open(os.path.join(tabdir, "reference_sensitivity.csv"), "w", encoding="utf-8") as handle:
        handle.write("problem,M,ref_fixa_pontos,min,median,max,amplitude_rel,delta_ref_fixa\n")
        for prob, m, ref in references:
            fronts = sorted(glob.glob(os.path.join(out, f"front_aos_apd_maoea_{prob}_M{m}_run*.csv")))
            front = _load_front(fronts[0]) if fronts else None
            if front is None:
                continue
            values = []
            for seed in SENS_SEEDS:
                seed_all_hardware_backends(seed)
                alt = np.asarray(get_problem(prob, n_obj=m).pareto_front(), float)
                values.append(float(averaged_hausdorff_distance(front, alt, p=1.0)[0]))
            base = float(averaged_hausdorff_distance(front, ref, p=1.0)[0])
            lo, med, hi = float(np.min(values)), float(np.median(values)), float(np.max(values))
            handle.write(f"{prob},{m},{ref.shape[0]},{lo:.6f},{med:.6f},{hi:.6f},{(hi - lo) / med if med else float('nan'):.4f},{base:.6f}\n")
            print(f"  {prob} M={m}: default min={lo:.4f} mediana={med:.4f} max={hi:.4f} | ref fixa={base:.4f}")
    return 0 if status["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
