"""Re-exporta as tabelas LaTeX da campanha com MEDIANA em vez de media.

O export do `core.cli stats` imprime "Mean and standard deviation"; o protocolo
do artigo (main_AOS_APD_MaOEA.tex, Sec. 4) promete mediana. Os JSONs de stats
(table_deltap_30.json, table_hv_all.json, table_hvfast_all.json) ja contem
`median` por algoritmo/celula — este script apenas reescreve o .tex a partir
deles, sem tocar core/ e sem alterar Wilcoxon/Friedman/Holm.

Uso: python benchmarks/export_tables_median.py <out_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TABLES = ("table_deltap_30", "table_hv_all")
CAPTIONS = {
    "table_deltap_30": (
        r"Median $\Delta_p$ over $30$ runs (up to $35{,}000$ function evaluations each) "
        r"on the irregular-front campaign. Lower is better. Symbols give the "
        r"Holm-corrected Wilcoxon signed-rank decision against NSGA3 at $\alpha=0.05$."),
    "table_hv_all": (
        r"Median HV over the same campaign. Higher is better. Symbols give the "
        r"Holm-corrected Wilcoxon signed-rank decision against NSGA3 at $\alpha=0.05$."),
}
SYMBOL = {"+": "$+$", "-": "$-$", "~": r"$\approx$"}
# Celulas auxiliares (geometria regular) nao fazem parte das 10 do artigo.
AUX = {"DTLZ2", "MaF1"}

LABELS = {
    "table_deltap_30": "tab:deltap",
    "table_hv_all": "tab:hv",
}


def _tex(alg: str) -> str:
    return alg.replace("_", r"\_")


def main(argv: list[str]) -> int:
    out = Path(argv[1])
    tab = out / "tables"
    for name in TABLES:
        jf = tab / f"{name}.json"
        if not jf.is_file():
            print(f"[skip] {jf.name} ausente")
            continue
        with open(jf) as fh:
            data = json.load(fh)
        instances = data["instances"]
        algos = list(data["algorithms"])
        ref = data.get("reference", algos[0])
        # Ordem das colunas igual as Tabelas 3/4 do artigo, nao a do registro.
        canonical = ["NSGA3", "RVEA", "cmoea_cd", "aos_apd_maoea"]
        order = [a for a in canonical if a in algos] + [a for a in algos if a not in canonical]
        order = [a for a in order if a != ref] if ref not in order else order
        if ref in algos and order[0] != ref:
            order = [ref] + [a for a in order if a != ref]
        higher_better = bool(data.get("higher_better"))

        rows = []
        for inst in instances:
            if name == "table_hv_all" and inst["instance"].split(" (")[0] in AUX:
                continue
            _pick = max if higher_better else min
            best = _pick(
                (s["median"] for s in inst["algorithms"].values() if s.get("median") is not None),
                default=None)
            cells = []
            for a in order:
                st = inst["algorithms"].get(a)
                if st is None or st.get("median") is None:
                    cells.append("--")
                    continue
                val = f"{st['median']:.4e}"
                if a != ref:
                    if st.get("median") == best:
                        val = rf"\textbf{{{val}}}"
                    sym = SYMBOL.get(st.get("decision", ""), "")
                    if sym:
                        val = f"{val} {sym}"
                cells.append(val)
            rows.append(f"{_tex(inst['instance'])} & " + " & ".join(cells) + r" \\")

        header = [
            r"\begin{table*}[t]",
            r"\centering\small",
            rf"\caption{{{CAPTIONS[name]}}}",
            rf"\label{{{LABELS[name]}}}",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            "Instance & " + " & ".join(_tex(a) + (" (ref.)" if a == ref else "") for a in order)
            + r" \\",
            r"\midrule",
        ]
        body = header + rows + [r"\botrule", r"\end{tabular}", r"\end{table*}"]
        dest = tab / f"{name}.tex"
        with open(dest, "w") as fh:
            fh.write("\n".join(body) + "\n")
        print(f"[ok] {dest} ({len(rows)} celulas, mediana)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
