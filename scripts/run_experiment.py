#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage.agents.factory import load_calibration
from sage.config import SAGEConfig
from sage.config_io import apply_overrides
from sage.eval.export import write_csv, write_latex, write_markdown
from sage.eval.protocols import PROTOCOLS, paired_comparison, records_to_table, run_variants
from sage.models.system import SAGEModels


def main() -> None:
    ap = argparse.ArgumentParser(description="Run an experiment described by a YAML file in configs/experiments")
    ap.add_argument("experiment")
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    spec = yaml.safe_load(open(args.experiment))
    run = Path(args.run)
    method = spec.get("method", "sage")
    models = SAGEModels.load(str(run / "models.pt"), args.device) if method in ("sage", "diff_gauss") else None
    cfg = apply_overrides((models.cfg if models else SAGEConfig()).copy(), spec.get("overrides", []))
    cal = load_calibration(str(run / "calibration.pkl")) if (run / "calibration.pkl").exists() else None
    variants = PROTOCOLS[spec["protocol"]]()
    if spec.get("only"):
        variants = [v for v in variants if v.name in spec["only"]]
    seeds = list(range(spec.get("seed0", 1000), spec.get("seed0", 1000) + spec.get("seeds", 5)))
    records = run_variants(cfg, variants, spec.get("scenarios", ["S2"]), seeds, method, models, cal, args.device)
    table = records_to_table(records)
    out = run / "results" / spec.get("name", spec["protocol"])
    out.mkdir(parents=True, exist_ok=True)
    json.dump(table, open(out / "table.json", "w"), indent=1)
    write_csv(table, str(out / "table.csv"))
    write_markdown(table, str(out / "table.md"))
    write_latex(table, str(out / "table.tex"), caption=spec.get("caption", spec["protocol"]), label=f"tab:{spec.get('name', spec['protocol'])}")
    json.dump(paired_comparison(records, (method, variants[0].name), spec.get("scenarios", ["S2"])), open(out / "paired.json", "w"), indent=1)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
