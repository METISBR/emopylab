"""Exporta a Tabela 6 (ablacao) a partir dos sidecars das variantes.

Le `<OUT>/delta_fixed/meta_*_<prob>_M<m>_run*.json` de cada variante e do grid
(`full`), agrega o Delta_p por classe do artigo e emite
`tables/table_ablation.{tex,json}`.

Classes (main_AOS_APD_MaOEA.tex, Sec. 4):
  I   DTLZ5, DTLZ6, MaF6   (degenerate)
  II  DTLZ7, MaF7          (disconnected)
  III WFG8                 (biased, non-separable)

Agregacao: mediana sobre TODAS as runs da classe (3 problemas x 3 valores de M x
30 seeds = 270 valores), que e o que o caption declara. Celula ausente nao entra;
variante sem nenhuma run sai como `--`.

Uso: python benchmarks/export_ablation_table.py <out_dir>
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

CLASSES = {
    "I": ["DTLZ5", "DTLZ6", "MaF6"],
    "II": ["DTLZ7", "MaF7"],
    "III": ["WFG8"],
}
VARIANTS = [
    ("full", r"\texttt{full}"),
    ("no_acor", r"\texttt{no-ACOR}"),
    ("no_llm", r"\texttt{no-LLM}"),
    ("no_bandit", r"\texttt{no-bandit}"),
    ("no_relocation", r"\texttt{no-relocation}"),
]
OBJECTIVES = (5, 8, 10)


def _values(delta_dir: Path, prob: str, m: int) -> list[float]:
    out = []
    for f in delta_dir.glob(f"meta_*_{prob}_M{m}_run*.json"):
        try:
            d = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        val = (d.get("metrics") or {}).get("hausdorff")
        if isinstance(val, (int, float)):
            out.append(float(val))
    return out


def _variant_dir(out: Path, variant: str) -> Path:
    return out if variant == "full" else out / "ablation" / variant


def main(argv: list[str]) -> int:
    out = Path(argv[1])
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)

    report: dict[str, dict[str, object]] = {}
    for variant, _label in VARIANTS:
        vdir = _variant_dir(out, variant) / "delta_fixed"
        per_class: dict[str, list[float]] = {c: [] for c in CLASSES}
        for cname, probs in CLASSES.items():
            for prob in probs:
                for m in OBJECTIVES:
                    per_class[cname].extend(_values(vdir, prob, m))
        report[variant] = {
            "dir": str(vdir),
            "n": {c: len(v) for c, v in per_class.items()},
            "median": {c: (statistics.median(v) if v else None) for c, v in per_class.items()},
        }

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        (
            r"\caption{Ablation over the three irregular-front classes. Median $\Delta_p$ "
            r"pooled over every run of the class ($3$ problems $\times$ $M\in\{5,8,10\}$ "
            r"$\times$ $30$ seeds). Lower is better. Entries are \texttt{--} while the "
            r"corresponding campaign is incomplete.}"
        ),
        r"\label{tab:ablation}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Variant & Class I (degenerate) & Class II (disconnected) & Class III (biased) \\",
        r"\midrule",
    ]
    for variant, label in VARIANTS:
        cells = []
        for cname in CLASSES:
            med = report[variant]["median"][cname]
            cells.append("--" if med is None else f"{med:.4e}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]

    with open(tab / "table_ablation.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(tab / "table_ablation.json", "w") as fh:
        json.dump(report, fh, indent=2)

    missing = [v for v, _ in VARIANTS if not any(report[v]["n"].values())]
    print(f"[ok] {tab / 'table_ablation.tex'}")
    for variant, _ in VARIANTS:
        print(f"  {variant:14s} n={report[variant]['n']} median={report[variant]['median']}")
    if missing:
        print(f"[aviso] variantes sem runs: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
