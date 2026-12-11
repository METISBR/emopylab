"""Configuration of the Santos Dumont (LNCC) campaign behind Table 4 of the article, on the headless CLI.

The campaign crosses 4 solvers (NSGA-III, RVEA, cMOEA/CD, AOS-APD-MaOEA, recorded as MaACO in the historical export) with 10 problems (DTLZ5-7, WFG1/2/4/8, MaF5-7)
at M in {5, 8, 10}, population 100, 250 generations and 30 independent runs per cell: 3,600 runs. These values are
the ones recorded in the metadata of ``resultados/lncc/sdumont_maaco_complete_standard_results.json``.

This script rebuilds that configuration on ``core.cli.execute_benchmark`` (the engine of ``emopylab benchmark``),
so every run leaves a sealed sidecar and the campaign ends with the statistical report. It is not the job script
that was submitted to the cluster: the scheduler directives and the node layout of the original submission are
site-specific and are not part of the repository. Use ``--quick`` for a reduced smoke configuration.

    python benchmarks/run_lncc_campaign.py --workers 36 --out-dir results/lncc --manifest-dir results/lncc/manifests
    emopylab verify results/lncc/manifests
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALGORITHMS = ["NSGA3", "RVEA", "cmoea_cd", "aos_apd_maoea"]
PROBLEMS = ["DTLZ5", "DTLZ6", "DTLZ7", "WFG1", "WFG2", "WFG4", "WFG8", "MaF5", "MaF6", "MaF7"]
OBJECTIVES = [5, 8, 10]
POP_SIZE, N_GEN, N_RUNS = 100, 250, 30

#: Constructor kwargs per solver. ``AOSAPDMaOEA`` uses the in-process
#: ``llama-cpp-python`` backend (``force_inprocess=True``) with the GGUF model
#: shipped at ``models/qwen3.5-4b-q4_k_m.gguf``. The 16 campaign workers share
#: one process; ``OMP_NUM_THREADS=1`` keeps BLAS single-threaded so the model
#: load does not oversubscribe the node.
ALGO_PARAMS = {"aos_apd_maoea": {"use_llm": True, "llm_operator": False, "llm_base_url": "http://127.0.0.1:8081/v1"}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=0, help="worker processes (0: all cores but the reserved ones)")
    ap.add_argument("--out-dir", type=str, default="results/lncc")
    ap.add_argument("--manifest-dir", type=str, default=None)
    ap.add_argument("--export-latex", type=str, default=None)
    ap.add_argument("--backend", type=str, default="cpu")
    ap.add_argument("--problems", type=str, default=None, help="comma-separated subset (default: the campaign set)")
    ap.add_argument("--objectives", type=str, default=None, help="comma-separated subset (default: 5,8,10)")
    ap.add_argument("--seeds", type=int, default=None, help="override the run count (default: 30)")
    ap.add_argument("--n-gen", type=int, default=None, help="override the generation budget (default: 250)")
    ap.add_argument("--manifest-name", type=str, default=None,
                    help="manifest base name; defaults to one per shard, derived from --problems/--objectives")
    ap.add_argument("--quick", action="store_true", help="2 problems, M=5, 3 runs, 20 generations")
    args = ap.parse_args()

    from core.cli import main as cli_main

    problems, objectives, runs, gens = PROBLEMS, OBJECTIVES, N_RUNS, N_GEN
    if args.quick:
        problems, objectives, runs, gens = PROBLEMS[:2], OBJECTIVES[:1], 3, 20
    if args.problems:
        problems = [p.strip() for p in args.problems.split(",") if p.strip()]
    if args.objectives:
        objectives = [int(m) for m in args.objectives.split(",") if m.strip()]
    if args.seeds is not None:
        runs = args.seeds
    if args.n_gen is not None:
        gens = args.n_gen
    command = ["benchmark", "--algorithms", ",".join(ALGORITHMS), "--problems", ",".join(problems),
               "--objectives", ",".join(str(m) for m in objectives), "--seeds", str(runs),
               "--pop-size", str(POP_SIZE), "--n-gen", str(gens), "--workers", str(args.workers),
               "--backend", args.backend, "--out-dir", args.out_dir, "--reference", "NSGA3",
               "--algo-params", json.dumps(ALGO_PARAMS)]
    # A shard must not overwrite another shard's manifest: the sidecars embed the
    # manifest hash, so a shared name invalidates every earlier shard on `verify`.
    manifest_name = args.manifest_name
    if not manifest_name:
        shard = "_".join(problems) + "_M" + "-".join(str(m) for m in objectives)
        manifest_name = f"manifest_campaign_{shard}.json"
    command += ["--manifest-name", manifest_name]
    if args.manifest_dir:
        command += ["--manifest-dir", args.manifest_dir]
    if args.export_latex:
        command += ["--export-latex", args.export_latex]
    return int(cli_main(command))


if __name__ == "__main__":
    raise SystemExit(main())
