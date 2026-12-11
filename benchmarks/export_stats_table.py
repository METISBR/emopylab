"""Exporta a Tabela 5 (comparacao estatistica) no formato do artigo.

O artigo (Sec. 4) pede, por contraste: p de Wilcoxon, diferenca das medianas,
rank medio de Friedman e p ajustado por Holm. Os JSONs de `cli.py stats` trazem
Wilcoxon POR CELULA; aqui o teste e refeito sobre os 30 valores pareados de
mediana por configuracao (mesma seed/instancia para os dois algoritmos), que e
o que a tabela promete. Holm e aplicado sobre os 3 contrastes, por metrica.

Wilcoxon signed-rank (pareado), nao rank-sum: as 30 configuracoes sao as mesmas
para todos os algoritmos, entao os pares existem por construcao.

Uso: python benchmarks/export_stats_table.py <out_dir>
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

SOURCES = (("deltap", "table_deltap_30.json", r"$\Delta_p$"),
           ("hv", "table_hv_all.json", "HV"))
AUX = {"DTLZ2", "MaF1"}


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (key, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[key] = running
    return out


def _paired(d: dict, ref: str, algo: str) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for inst in d["instances"]:
        if inst["instance"].split(" (")[0] in AUX:
            continue
        a = inst["algorithms"].get(algo) or {}
        b = inst["algorithms"].get(ref) or {}
        if a.get("median") is None or b.get("median") is None:
            continue
        xs.append(float(a["median"]))
        ys.append(float(b["median"]))
    return xs, ys


def main(argv: list[str]) -> int:
    out = Path(argv[1])
    tab = out / "tables"
    data = {}
    for key, fname, _label in SOURCES:
        p = tab / fname
        if p.is_file():
            data[key] = json.loads(p.read_text())
        else:
            print(f"[skip] {fname} ausente")
    if not data:
        return 1

    ref = next(iter(data.values())).get("reference", "NSGA3")
    algos = [a for a in next(iter(data.values()))["algorithms"] if a != ref]

    from scipy.stats import wilcoxon

    res: dict[str, dict[str, dict]] = {}
    for key, d in data.items():
        res[key] = {}
        raw = {}
        for algo in algos:
            xs, ys = _paired(d, ref, algo)
            entry = {"n": len(xs), "median_diff": None, "p": None}
            if len(xs) >= 6:
                entry["median_diff"] = statistics.median(x - y for x, y in zip(xs, ys))
                try:
                    entry["p"] = float(wilcoxon(xs, ys, zero_method="wilcox",
                                                alternative="two-sided").pvalue)
                except ValueError:
                    entry["p"] = None
            raw[algo] = entry["p"] if entry["p"] is not None else 1.0
            entry["rank"] = d.get("friedman", {}).get("average_ranks", {}).get(algo)
            res[key][algo] = entry
        for algo, p_adj in _holm(raw).items():
            res[key][algo]["p_holm"] = p_adj

    def cell(key: str, algo: str, field: str, fmt: str) -> str:
        v = res.get(key, {}).get(algo, {}).get(field)
        return "--" if v is None else fmt.format(v)

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        (
            r"\caption{Statistical comparison over the $30$ irregular-front configurations "
            r"(median per configuration, $30$ runs each). Wilcoxon is two-sided signed-rank "
            r"on the paired per-configuration medians; Holm adjusts over the three contrasts "
            r"within each metric; rank is the mean Friedman rank.}"
        ),
        r"\label{tab:stats}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"& \multicolumn{4}{c}{$\Delta_p$} & \multicolumn{4}{c}{HV} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Contrast & $p$ & $\Delta$ med & rank & Holm $p$ & $p$ & $\Delta$ med & rank & Holm $p$ \\",
        r"\midrule",
    ]
    for algo in algos:
        name = algo.replace("_", r"\_")
        lines.append(
            rf"\texttt{{{name}}} & "
            + " & ".join([
                cell("deltap", algo, "p", "{:.2e}"),
                cell("deltap", algo, "median_diff", "{:+.4e}"),
                cell("deltap", algo, "rank", "{:.2f}"),
                cell("deltap", algo, "p_holm", "{:.2e}"),
                cell("hv", algo, "p", "{:.2e}"),
                cell("hv", algo, "median_diff", "{:+.4e}"),
                cell("hv", algo, "rank", "{:.2f}"),
                cell("hv", algo, "p_holm", "{:.2e}"),
            ]) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]

    with open(tab / "table_stats.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(tab / "table_stats.json", "w") as fh:
        json.dump({"reference": ref, "contrasts": res}, fh, indent=2)

    print(f"[ok] {tab / 'table_stats.tex'} ({len(algos)} contrastes)")
    for key, _fname, label in SOURCES:
        if key in res:
            for algo, e in res[key].items():
                print(f"  {label} {algo:14s} n={e['n']} p={e['p']} holm={e.get('p_holm')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
