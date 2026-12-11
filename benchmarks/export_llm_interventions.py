"""Exporta a tabela de intervencoes do supervisor por configuracao.

O artigo (Sec. 4) promete "the number of interventions is reported per
configuration". Este script le `logs/llm_events_<variant>_<prob>_M<m>.jsonl` e
emite `tables/llm_interventions.{csv,tex}`. Celula sem arquivo de eventos e um
ZERO VERDADEIRO (o supervisor e condicional e pode nunca disparar), reportado
como `no_episodes` — nunca como ausente.

Uso:
    python benchmarks/export_llm_interventions.py <out_dir> [--variant full]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _cells(variant: str) -> list[tuple[str, int]]:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from run_lncc_full import ABLATION_SHARDS, SHARDS

    return list(SHARDS if variant == "full" else ABLATION_SHARDS)


def _count(path: Path) -> dict[str, object]:
    model = heur = rej = 0
    lat: list[float] = []
    if path.is_file():
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                origin = ev.get("origin")
                if origin == "model":
                    model += 1
                    if isinstance(ev.get("latency_ms"), (int, float)):
                        lat.append(float(ev["latency_ms"]))
                elif origin == "heuristic":
                    heur += 1
                elif origin == "schema_rejected":
                    rej += 1
    total = model + heur + rej
    return {
        "model": model,
        "heuristic": heur,
        "schema_rejected": rej,
        "total": total,
        "mean_latency_ms": (sum(lat) / len(lat)) if lat else None,
        "status": "no_episodes" if total == 0 else ("fallback_high" if heur > (model + heur) / 10 else "ok"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--variant", default="full")
    args = ap.parse_args()

    out = Path(args.out_dir)
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)

    rows = []
    for prob, m in _cells(args.variant):
        ev = out / "logs" / f"llm_events_{args.variant}_{prob}_M{m}.jsonl"
        c = _count(ev)
        lat = f"{c['mean_latency_ms']:.0f}" if c["mean_latency_ms"] is not None else ""
        rows.append((prob, m, c, lat))

    csv_path = tab / "llm_interventions.csv"
    with open(csv_path, "w") as fh:
        fh.write("problem,M,episodes_model,episodes_heuristic,episodes_schema_rejected,"
                 "episodes_total,mean_latency_ms,status\n")
        for prob, m, c, lat in rows:
            fh.write(f"{prob},{m},{c['model']},{c['heuristic']},{c['schema_rejected']},"
                     f"{c['total']},{lat},{c['status']}\n")

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        (
            r"\caption{Supervisory episodes per configuration over $30$ runs. "
            r"\texttt{no\_episodes} marks a configuration on which no distress condition "
            r"was met, so the supervisor was never consulted.}"
        ),
        r"\label{tab:interventions}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Benchmark & $M$ & model & heuristic & schema-rejected & mean latency (ms) \\",
        r"\midrule",
    ]
    for prob, m, c, lat in rows:
        status = "" if c["status"] != "no_episodes" else r" \textit{(no episodes)}"
        lines.append(
            f"{prob} & {m} & {c['model']} & {c['heuristic']} & {c['schema_rejected']} & "
            f"{lat or '--'}{status} \\\\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    tex_path = tab / "llm_interventions.tex"
    with open(tex_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    zeros = sum(1 for _, _, c, _ in rows if c["total"] == 0)
    print(f"[ok] {csv_path} e {tex_path} | {len(rows)} celulas, {zeros} sem episodio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
