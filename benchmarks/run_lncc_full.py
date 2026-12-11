"""Campanha completa BAP-MaOEA (artigo AMO) no Santos Dumont, via `core.cli.execute_benchmark`.

Protocolo do artigo (secao 5 do main):
- 30 celulas focais: DTLZ5, DTLZ6, DTLZ7, WFG1, WFG2, WFG4, WFG8, MaF5, MaF6, MaF7
  x M em {5, 8, 10}; + 2 auxiliares (DTLZ2, MaF1) em geometria regular.
- 30 runs, N=100, teto de 35.000 avaliacoes por run (N_GEN=400 e apenas
  salvaguarda: com --max-evals 35000 o criterio efetivo e n_eval; 400 geracoes
  em N=100 passariam do teto). Baselines NSGA-III, RVEA, CMOEA-CD.
- Metricas: Delta_p (Averaged Hausdorff, Schutze et al. 2012) + HV (Sobol 2^11).
- LLM: use_llm=True TRAVADO para o AOS; telemetria em llm_event_path por shard.
- Ablacao (Tabela 6): 5 variantes {full, no_acor, no_llm, no_bandit,
  no_relocation} x 3 classes x 30 runs (ver ABLATION_SHARDS; `full` vem do grid).

Uso (1 shard = 1 celula, chamado pelo sbatch_lncc_gpu_campaign.sh):
    python benchmarks/run_lncc_full.py --problems DTLZ5 --objectives 5 \\
        --seeds 30 --n-gen 400 --max-evals 35000 --workers 16 \\
        --out-dir results/lncc-full --manifest-dir results/lncc-full/manifests
    python benchmarks/run_lncc_full.py ... --variant no_llm --algorithms aos_apd_maoea

Diferenca para run_lncc_campaign.py: inclui `hausdorff`/`DeltaP` nos manifests
(shim sobre metrics.evaluator.evaluate_front, sem tocar core/), registra
telemetria LLM por shard e recusa rodar sem servidor LLM reachavel (exceto
quando a variante nao usa supervisor).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALGORITHMS = ["NSGA3", "RVEA", "cmoea_cd", "aos_apd_maoea"]
FOCAL_PROBLEMS = ["DTLZ5", "DTLZ6", "DTLZ7", "WFG1", "WFG2", "WFG4", "WFG8", "MaF5", "MaF6", "MaF7"]
FOCAL_OBJECTIVES = [5, 8, 10]
AUX_PROBLEMS = ["DTLZ2", "MaF1"]
POP_SIZE, N_EVAL_MAX, N_GEN, N_RUNS = 100, 35_000, 400, 30
HV_MC_SAMPLES = 2 ** 11  # 2048: mesmo estimador do credito do bandit e do texto do artigo

# 32 shards: 30 focais + 2 auxiliares (M=5, geometria regular de referencia).
SHARDS = [(p, m) for p in FOCAL_PROBLEMS for m in FOCAL_OBJECTIVES]
SHARDS += [(p, 5) for p in AUX_PROBLEMS]

# --- Ablacao do artigo (Tabela 6) -------------------------------------------
# Classe I = DTLZ5/DTLZ6/MaF6; II = DTLZ7/MaF7; III = WFG8; M em {5,8,10}.
ABLATION_PROBLEMS = ["DTLZ5", "DTLZ6", "DTLZ7", "WFG8", "MaF6", "MaF7"]
ABLATION_SHARDS = [(p, m) for p in ABLATION_PROBLEMS for m in FOCAL_OBJECTIVES]

VARIANTS = ("full", "no_acor", "no_llm", "no_bandit", "no_relocation")
# Kwargs do AOS por variante (`full` = sem override). O runner nunca adiciona
# baselines sozinho: --algorithms continua explicito em todos os casos.
VARIANT_PARAMS: dict[str, dict[str, object]] = {
    "full": {},
    "no_acor": {"bandit_arms": "no_acor"},
    "no_llm": {"use_llm": False},
    "no_bandit": {"operator_policy": "uniform"},
    "no_relocation": {"relocate": False},
}

LLM_MODEL = "qwen3.5-4b-q4_k_m.gguf"


def _llm_http_ok() -> bool:
    """Servidor OpenAI-compatible alcancavel? (caminho de servidor, ex.: GPU)."""
    import os
    url = (os.environ.get("EMOPYLAB_LLM_URL") or "").strip()
    if not url:
        return False
    base = url.rstrip("/")
    if not base.startswith(("http://", "https://")):
        return False  # so aceita esquemas de rede; nunca file:/custom
    try:
        with urllib.request.urlopen(f"{base}/models", timeout=5) as resp:  # noqa: S310 (scheme ja validado acima)
            return int(getattr(resp, "status", 0) or 0) == 200
    except Exception:
        return False


def _llm_ready() -> bool:
    """llm=true travado: aceita servidor HTTP alcancavel OU GGUF in-process."""
    if _llm_http_ok():
        import os
        print(f"LLM check ok: servidor HTTP {os.environ.get('EMOPYLAB_LLM_URL')}", flush=True)
        return True
    return _llm_inprocess_ok()


def _llm_inprocess_ok() -> bool:
    """Gate in-process: GGUF canonico resolvivel + llama-cpp-python importavel."""
    from core.llm.local_llm import llama_cpp_python_available, resolve_local_model_path
    if resolve_local_model_path(LLM_MODEL) is None:
        print(f"ERRO: GGUF {LLM_MODEL} nao resolvido (llm=true travado)", flush=True)
        return False
    if not llama_cpp_python_available():
        print("ERRO: llama-cpp-python indisponivel (llm=true travado)", flush=True)
        return False
    return True


def _enable_deltap_in_manifests() -> None:
    """Fixa as DUAS metricas do artigo nos manifests, inclusive nos workers spawned.

    Protocolo (main_AOS_APD_MaOEA.tex, Sec. 4): apenas Delta_p (p = 1) e HV.
    O estimador de HV e o mesmo do credito do bandit: 2^11 = 2048 pontos
    scrambled-Sobol (``unit_hypercube_samples(m, m_pow=11)``), para que a metrica
    reportada e a recompensa usem a mesma discretizacao.
    O default do framework grava hv_fast/hv/igd_plus/spacing; este patch remove
    igd_plus, spacing e hv, e fixa hv_mc_samples. Vive tambem em
    ``metrics/__init__.py`` (EMOPYLAB_FORCE_DELTAP=1, herdado pelo spawn), porque
    cada filho do pool reimporta `metrics`.
    """
    import os

    os.environ["EMOPYLAB_FORCE_DELTAP"] = "1"
    import metrics.evaluator as ev

    if getattr(ev.evaluate_front, "_deltap_patched", False):
        return
    _orig = ev.evaluate_front

    def _patched(F, pf_true=None, metrics=None, context=None):
        if metrics is None:
            metrics = ["hv_fast", "hausdorff"]  # so HV (Sobol 2^11) e Delta_p (p=1)
        context = dict(context or {})
        context["p"] = 1                    # Delta_1 fixado pelo protocolo
        context["hv_mc_samples"] = HV_MC_SAMPLES
        return _orig(F, pf_true=pf_true, metrics=metrics, context=context)

    _patched._deltap_patched = True  # type: ignore[attr-defined]
    ev.evaluate_front = _patched
    import core.engine.runner as runner

    runner.evaluate_front = _patched


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algorithms", type=str, default=",".join(ALGORITHMS),
                    help="Subconjunto de algoritmos (ex.: so os baselines, ou so o AOS). "
                         "Permite rodar os baselines em paralelo e o AOS (que chama o LLM) em serie.")
    ap.add_argument("--problems", type=str, required=True)
    ap.add_argument("--objectives", type=str, required=True)
    ap.add_argument("--seeds", type=int, default=N_RUNS)
    ap.add_argument("--n-gen", type=int, default=N_GEN)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--backend", type=str, default="cpu")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="Default: results/lncc-gpu-35k (grid) ou results/lncc-gpu-35k/ablation/<variant>.")
    ap.add_argument("--metric", type=str, default="hausdorff",
                    help="Indicador do pipeline stats (default: hausdorff/Delta_p)")
    ap.add_argument("--manifest-dir", type=str, default=None)
    ap.add_argument("--manifest-name", type=str, default=None)
    ap.add_argument("--max-evals", type=int, default=N_EVAL_MAX,
                    help="Teto de avaliacoes por run (default 35000); criterio efetivo de parada.")
    ap.add_argument("--variant", type=str, default="full", choices=list(VARIANTS),
                    help="Variante de ablação (Tabela 6); full = grid do artigo.")
    args = ap.parse_args()
    if not args.out_dir:
        _base = "results/lncc-gpu-35k"
        args.out_dir = _base if args.variant == "full" else f"{_base}/ablation/{args.variant}"

    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    problems = [p.strip() for p in args.problems.split(",") if p.strip()]
    objectives = [int(m) for m in args.objectives.split(",") if m.strip()]

    # TRAVA llm=true: sem servidor HTTP nem GGUF/lib, sem run (nunca mais fallback silencioso).
    # Variante sem supervisor (ou chamada so com baselines) nao precisa de LLM.
    _needs_llm = ("aos_apd_maoea" in algorithms and args.variant != "no_llm")
    if _needs_llm:
        if not _llm_ready():
            return 3
        print("LLM check ok: GGUF in-process resolvido", flush=True)
    else:
        print("LLM check skipped: variante/algoritmos sem supervisor", flush=True)

    _enable_deltap_in_manifests()

    from core.cli import main as cli_main

    algo_params = {
        "aos_apd_maoea": {
            "use_llm": True,
            "llm_operator": False,
            # URL explicita: evita que a descoberta de endpoint (probe de 0.3 s)
            # falhe sob carga e mande a chamada para a porta default (8080),
            # onde nao ha servidor -> "curl exit 7" -> fallback silencioso.
            **({"llm_base_url": _llm_url} if (_llm_url := (os.environ.get("EMOPYLAB_LLM_URL") or "").strip()) else {}),
            "llm_model": LLM_MODEL,
            "llm_event_path": str(Path(args.out_dir) / "logs" /
                                  f"llm_events_{args.variant}_{'_'.join(problems)}_M{'-'.join(map(str, objectives))}.jsonl"),
            # Overrides da variante de ablação; full não adiciona nada.
            **VARIANT_PARAMS[args.variant],
        }
    }
    command = ["benchmark", "--algorithms", ",".join(algorithms),
               "--problems", ",".join(problems),
               "--objectives", ",".join(str(m) for m in objectives),
               "--seeds", str(args.seeds),
               "--pop-size", str(POP_SIZE), "--n-gen", str(args.n_gen),
               "--max-evals", str(args.max_evals),
               "--workers", str(args.workers),
               "--backend", args.backend, "--out-dir", args.out_dir,
               "--reference", "NSGA3",
               "--metric", args.metric,
               "--algo-params", json.dumps(algo_params)]
    manifest_name = args.manifest_name
    if not manifest_name:
        manifest_name = ("manifest_" + args.variant + "_" + "_".join(problems) +
                         "_M" + "-".join(str(m) for m in objectives) + ".json")
    command += ["--manifest-name", manifest_name]
    if args.manifest_dir:
        command += ["--manifest-dir", args.manifest_dir]
    return int(cli_main(command))


if __name__ == "__main__":
    raise SystemExit(main())
