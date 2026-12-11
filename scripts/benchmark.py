#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage.agents.factory import load_calibration
from sage.config_io import apply_overrides
from sage.eval.export import write_csv, write_latex, write_markdown
from sage.eval.protocols import PROTOCOLS, paired_comparison, records_to_table, run_variants
from sage.models.system import SAGEModels
from sage.viz.benchmark import delta_heatmap, outcome_bars


def main() -> None:
    ap = argparse.ArgumentParser(description="Run an evaluation protocol (ablation, shift, ood, scale, robustness)")
    ap.add_argument("--run", required=True, help="run directory produced by run_pipeline.py")
    ap.add_argument("--protocol", required=True, choices=sorted(PROTOCOLS))
    ap.add_argument("--method", default="sage", choices=["sage", "diff_gauss", "cp_mpc", "teacher"])
    ap.add_argument("--scenarios", nargs="+", default=["S2"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.FIELD=VALUE")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to variants with these names")
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()

    run = Path(args.run)
    models = SAGEModels.load(str(run / "models.pt"), args.device) if args.method in ("sage", "diff_gauss") else None
    cfg = apply_overrides(models.cfg.copy() if models else __import__("sage.config", fromlist=["SAGEConfig"]).SAGEConfig(), args.set)
    cal = load_calibration(str(run / "calibration.pkl")) if (run / "calibration.pkl").exists() else None
    variants = PROTOCOLS[args.protocol]()
    if args.only:
        variants = [v for v in variants if v.name in args.only]
    records = run_variants(cfg, variants, args.scenarios, list(range(args.seed0, args.seed0 + args.seeds)), args.method, models, cal, args.device)
    table = records_to_table(records)
    out = run / "results" / args.protocol
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "table.json", "w") as f:
        json.dump(table, f, indent=1)
    write_csv(table, str(out / "table.csv"))
    write_markdown(table, str(out / "table.md"))
    write_latex(table, str(out / "table.tex"), caption=f"{args.protocol} results", label=f"tab:{args.protocol}")
    ref = (args.method, variants[0].name)
    comp = paired_comparison(records, ref, args.scenarios)
    with open(out / "paired.json", "w") as f:
        json.dump(comp, f, indent=1)
    if args.figures:
        for scen in args.scenarios:
            outcome_bars(records, scen, str(out / f"outcomes_{scen}.png"))
        delta_heatmap(table, "success", f"{ref[0]}:{ref[1]}", str(out / "delta_success.png"))
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
