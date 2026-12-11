# Experiments

All protocols are defined in `sage/eval/protocols.py` as lists of `Variant` objects (config overrides, scene overrides, team size).

| Protocol | Variants | Notes |
|---|---|---|
| `ablation` | full, no semantic increment, isotropic radius, Gaussian region, no connectivity row, periodic trigger, always replan, single strategy, no projection, no barrier guidance, mean selection, no warm start | `encoder_variants()` (homogeneous graph, untyped relations, no edge bias/gate, no Fourier features, no memory, no lambda token, global frame) need a retrained model |
| `shift` | nominal, speed x1.5, stop-and-go, noise x2, unseen class, speed + noise | injected at `shift.time` (default 20 s) |
| `ood` | speed x1.4/x1.8, 8 crossing obstacles, narrow gates, random-walk motion, wind x2, composite | scene overrides of `SceneGenerator.generate` |
| `scale` | teams of 3-8 vehicles | the learned modules are size-agnostic through masking |
| `robustness` | disturbance x2..x5, actuation latency 50-200 ms, observation noise x2..x4, packet loss | platform mismatch hooks in `QuadNetwork` and `Simulator` |

## Running

```
python scripts/benchmark.py --run runs/full --protocol ablation --scenarios S1 S2 S3 S4 --seeds 20 --figures
python scripts/run_experiment.py configs/experiments/shift.yaml --run runs/full
```

Each run writes `table.{json,csv,md,tex}`, `paired.json` (paired bootstrap and exact McNemar tests against the first variant),
and optional figures to `<run>/results/<protocol>/`.

## Metrics

Success, collision and deadlock shares; time to goal; minimum obstacle clearance; mean algebraic connectivity and the share of steps
below `lambda_min`; per-step latency (mean, p95, share above the 50 ms period); gate decision accuracy, false-pass and false-block
rates; coverage at lookaheads 5, 15 and 30; trigger composition; relaxation-tier shares; strategy switches. Intervals use exact
Clopper-Pearson bounds (`sage.eval.stats`).

## Analyses

* `sage.analysis.calibration_slices`: coverage of a static split quantile and of the adaptive scale by motion type, semantic
  group and seen/held-out class; reliability at several nominal levels.
* `sage.analysis.failures`: attribution of collisions and deadlocks to causes from episode statistics and recordings.
* `sage.analysis.triggers`, `sage.analysis.planning_stats`: trigger composition and candidate-level planning statistics
  (feasible share, projection shift, hold share, strategy perplexity).
