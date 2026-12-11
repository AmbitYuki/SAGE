from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

Table = Dict[str, Dict[str, Dict[str, float]]]

DEFAULT_COLUMNS = ["success", "collision", "deadlock", "t_goal", "clearance", "lambda2", "latency_p95_ms"]
HEADERS = {
    "success": "Succ. (%)", "collision": "Coll. (%)", "deadlock": "Dead. (%)", "t_goal": "$T_{goal}$ (s)", "clearance": "Clr. (m)",
    "lambda2": "$\\bar\\lambda_2$", "latency_p95_ms": "$p_{95}$ (ms)", "gate_acc": "Gate acc. (%)", "coverage_k15": "Cov@15 (%)",
}


def to_rows(table: Table, columns: Sequence[str] = DEFAULT_COLUMNS) -> List[Dict[str, object]]:
    rows = []
    for method, by_scen in table.items():
        for scen, summ in by_scen.items():
            rows.append({"method": method, "scenario": scen, **{c: summ.get(c, float("nan")) for c in columns}})
    return rows


def write_csv(table: Table, path: str, columns: Sequence[str] = DEFAULT_COLUMNS) -> None:
    rows = to_rows(table, columns)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "scenario", *columns])
        w.writeheader()
        w.writerows(rows)


def write_markdown(table: Table, path: str, columns: Sequence[str] = DEFAULT_COLUMNS) -> None:
    lines = ["| Method | Scenario | " + " | ".join(columns) + " |", "|---|---|" + "---|" * len(columns)]
    for r in to_rows(table, columns):
        lines.append(f"| {r['method']} | {r['scenario']} | " + " | ".join(f"{r[c]:.2f}" for c in columns) + " |")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")


def write_latex(table: Table, path: str, columns: Sequence[str] = DEFAULT_COLUMNS, caption: str = "", label: str = "") -> None:
    scens = sorted({s for m in table.values() for s in m})
    head = " & ".join(HEADERS.get(c, c) for c in columns)
    out = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\begin{tabular}{ll" + "c" * len(columns) + "}", "\\toprule",
           f"Scenario & Method & {head} \\\\", "\\midrule"]
    for scen in scens:
        first = True
        for method, by in table.items():
            if scen not in by:
                continue
            vals = " & ".join(f"{by[scen].get(c, float('nan')):.1f}" for c in columns)
            out.append(f"{scen if first else ''} & {method.replace('_', ' ')} & {vals} \\\\")
            first = False
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out += ["\\end{tabular}", "\\end{table}"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(out) + "\n")


def load_json(path: str) -> Table:
    with open(path) as f:
        return json.load(f)
