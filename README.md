<div align="center">

```
 ____    _    ____ _____
/ ___|  / \  / ___| ____|
\___ \ / _ \| |  _|  _|
 ___) / ___ \ |_| | |___
|____/_/   \_\____|_____|
```

### **S**emantics-**A**ware, Calibrated and Certified Planning with a **G**enerative Planner for UAV T**e**ams

*Calibrated uncertainty, semantic risk, diffusion-based multi-modal planning, and a certified safety layer — in one simulator-to-controller research framework.*

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-85%20passing-2EA44F)
![Code](https://img.shields.io/badge/code-~8k%20LoC%20%7C%2015%20subpackages-555555)
![Safety](https://img.shields.io/badge/safety-HOCBF--QP%20certified-B2182B)
![Calibration](https://img.shields.io/badge/calibration-delayed%20ACI-4292C6)
![License](https://img.shields.io/badge/license-add%20your%20license-lightgrey)

[Overview](#overview) · [Method](#method-at-a-glance) · [Architecture](#architecture) · [Quick start](#quick-start) · [Training](#training-pipeline) · [Evaluation](#evaluation-protocols) · [Theory checks](#theory-checks) · [Extending](#extending-the-framework) · [Testing](#testing)

</div>

---

## Overview

SAGE plans for **teams of UAVs flying through dynamic, semantically diverse environments** — crossing drones, birds, vehicles,
cranes, cables, glass panels — while keeping a **communication network connected**. It couples four ideas in a single closed loop:

| Idea | What it does | Where |
|---|---|---|
| **Semantic risk** | A relation-typed graph encoder reads class posteriors through a frozen text-embedding space, so unseen classes inherit risk from semantic neighbours. A learned hazard head turns the posterior into a safety margin increment. | `sage/models/encoder.py`, `sage/models/semantics.py` |
| **Calibrated uncertainty** | Mixture forecasts are moment-matched and wrapped by **delayed adaptive conformal inference**, per lookahead and semantic group. Regions are **directional** (support-function radius), not isotropic. | `sage/calibration/` |
| **Generative multi-modal planning** | A strategy-conditioned **diffusion planner** (learned VQ codebook, classifier-free + barrier guidance, warm start) proposes candidates, a **convex projection** repairs them, and a **quantile critic** selects by CVaR with hysteresis. | `sage/planning/`, `sage/models/` |
| **Certified execution** | Whatever the planner emits is filtered by a **HOCBF-QP** with obstacle, pair, wall and **algebraic-connectivity** rows, with a tiered relaxation ladder. | `sage/control/safety_filter.py` |

The repository is a complete research stack: scenario generators, simulator, privileged teacher, three-stage training with
resumable checkpoints, five evaluation protocols with exact statistics, analysis and plotting tools, and **executable versions of the
paper's lemmas** so the theory can be tested numerically.

> **Scope note.** This is a faithful, self-consistent re-implementation intended for research and extension. Paper-scale training
> and the external baselines (MAPPO-GNN, GCBF+, MADiff+CBF, SafeDiffuser) are not bundled; models trained at smoke scale demonstrate
> a working pipeline (decreasing losses, working closed loop), not the paper's headline numbers. See [Limitations](#limitations).

## Highlights

- **End-to-end**: from stochastic scenes (`S1`–`S4`) to learned perception, planning and a certified controller, in one `pip install`.
- **Directional regions** `ρ(n) = q·√(nᵀΣ̄n)` shrink conservatism along thin directions and feed passability decisions at gates.
- **Delayed ACI** with feedback delay `2k` control steps, group-wise windows, budget allocation `ε_k`, and an optional level floor.
- **Six trigger causes** (calibration breach, time-to-violation, membership change, passability change, stall, periodic).
- **Certification independent of learning**: the filter only needs certified regions and platform constants (tested adversarially).
- **12 method ablations + 8 encoder ablations**, **5 protocols** (ablation, shift, OOD, scale, robustness), paired statistics.
- **Executable theory**: delayed-ACI bound, mixture/directional-radius identities, conditional safety, FLOP/parameter counting.
- **Engineering**: YAML/CLI configuration, checkpoint/resume, parallel data collection, TensorBoard mirror, CSV/Markdown/LaTeX export.

## Method at a glance

```mermaid
flowchart LR
    O["Observations<br/>states · tracks · class posteriors · links"] --> G["Typed graph<br/>UAV · obstacle · gate · zone · goal"]
    G --> E["Relational encoder<br/>+ gated memory"]
    E --> F["Mixture forecaster"]
    E --> S["Semantic head<br/>descriptor · Δe"]
    F --> M["Moment matching"]
    M --> C["Delayed ACI<br/>per k and group"]
    C --> R["Directional certified regions<br/>R_ie · m_j · TTV"]
    S --> R
    R --> T{"Event trigger"}
    T -- fires --> P["Guided diffusion planner<br/>+ projection + CVaR"]
    P --> K["Spline tracker"]
    K --> Q["HOCBF-QP filter<br/>+ connectivity row"]
    R --> Q
    Q --> U["Accelerations"]
    U --> O
```

**Nonconformity score and adaptive level** (per lookahead $k$ and semantic group $g$):

$$
s=\big\|\bar\Sigma^{-1/2}(o-\bar\mu)\big\|,\qquad
\alpha_{t+1}^{k,g}=\alpha_t^{k,g}+\gamma\big(\epsilon_k-\overline{\mathrm{err}}_t\big),\qquad
q_t^{k,g}=\mathrm{Quant}_{1-\alpha_t}\big(\text{window}\big)
$$

**Directional radius and certified clearance** — the region is queried along the bearing $n$ to the vehicle:

$$
\rho(n)=q\sqrt{n^{\top}\bar\Sigma\,n}\;\le\;q\sqrt{\lambda_{\max}(\bar\Sigma)},\qquad
R_{ie}=r_{\mathrm{geo}}+\Delta_e+r_d+\delta_{\mathrm{est}}+\delta_{\mathrm{lat}}+\rho(n)+\varpi
$$

**Passability margin** of gate $j$ with lateral direction $\ell_j$:

$$
m_j=w_j-r_d-\delta_{\mathrm{trk}}-\Delta_{g_j}-q\sqrt{\ell_j^{\top}\bar\Sigma_{g_j}\ell_j}
$$

**Risk-aware selection** over $J_q$ critic quantiles $\theta_1\le\dots\le\theta_{J_q}$, with hysteresis $\kappa_h$:

$$
\mathrm{CVaR}_{\alpha}=\tfrac{1}{J_q-\lfloor J_q(1-\alpha)\rfloor}\sum_{j\ge\lfloor J_q(1-\alpha)\rfloor}\theta_j,\qquad
\text{switch only if } \mathrm{CVaR}^{\text{new}}\le(1-\kappa_h)\,\mathrm{CVaR}^{\text{incumbent}}
$$

**Certified execution** (second-order barrier $h=\|p\|^2-R^2$ for each obstacle, robustified by the disturbance bound $\bar d$):

$$
2p^{\top}a\;\ge\;2\bar d\|p\|+2p^{\top}\hat a_e-2\|v\|^2-(\alpha_1+\alpha_2)\dot h-\alpha_1\alpha_2h
$$

$$
\nabla\lambda_2^{\top}a\;\ge\;-v^{\top}H_{\lambda_2}v-(\alpha_1+\alpha_2)\nabla\lambda_2^{\top}v-\alpha_1\alpha_2(\lambda_2-\lambda_{\min})+\bar d\sum_i\big\|\partial_{p_i}\lambda_2\big\|-\delta_c
$$

The Hessian–vector product $H_{\lambda_2}v$ is obtained by double backpropagation; the gradient has a closed form that is
unit-tested against autograd.

## Architecture

### Control loop and rates

| Stage | Rate | Modules |
|---|---|---|
| Perception, forecasting, calibration, trigger | every 2nd control step (10 Hz) | `HeteroEncoder` → `MixtureForecaster` → `ConformalCalibrator` → `MarginEngine` → `EventTrigger` |
| Planning | on events | `GuidedDDIMSampler` → `ConvexProjector` → `QuantileCritic` → `RiskAwareSelector` |
| Tracking and filtering | every control step (20 Hz) | `PlanTracker` → `SafetyFilter` |

### Relaxation ladder of the certified filter

```mermaid
stateDiagram-v2
    [*] --> Tier0
    Tier0: Tier 0 — all rows hard
    Tier1: Tier 1 — connectivity row relaxed (penalised slack)
    Tier2: Tier 2 — radii reduced to geometric floor, slack on obstacle rows
    Tier3: Tier 3 — brake (hold)
    Tier0 --> Tier1: QP infeasible
    Tier1 --> Tier2: QP infeasible
    Tier2 --> Tier3: QP infeasible
    Tier1 --> Tier0: feasible again
    Tier2 --> Tier0: feasible again
    Tier3 --> Tier0: feasible again
```

### Planner internals

```mermaid
flowchart TB
    Z["Encoder tokens Z_t"] --> PR["Strategy prior over M codes"]
    PR --> TOP["Top-M_s codes + incumbent"]
    TOP --> SMP["Guided DDIM<br/>CFG · barrier energy J · warm start"]
    SMP --> PRJ["Convex projection<br/>obstacle / post / wall / pair half-spaces<br/>acceleration bound · fixed start"]
    PRJ -->|feasible| CRT["Quantile critic → CVaR"]
    PRJ -->|infeasible| DROP["discard"]
    HOLD["Hold template"] --> CRT
    CRT --> SEL["Selection with hysteresis κ_h"]
    SEL --> OUT["Plan → tracker"]
```

### Training pipeline

```mermaid
flowchart LR
    A["Teacher data<br/>MPPI with privileged futures"] --> B["Stage 1<br/>encoder · forecaster · semantic head"]
    B --> C["Stage 2<br/>codebook · denoiser · critic<br/>encoder frozen, then unfrozen at lower LR"]
    C --> D["Calibration split<br/>score forecaster, initialise ACI windows"]
    D --> E["Stage 3<br/>closed-loop aggregation<br/>policy rollouts labelled by teacher"]
    E --> D
```

## Repository structure

```
sage/
├── config.py, config_io.py     Dataclass configuration; YAML/JSON loading; dotted overrides
├── env/                        Taxonomy (17 classes), scenarios S1–S4, obstacle motion, shifts, dynamics,
│                               confusion classifier, tracker, simulator
├── graph/                      Fixed-slot typed graph builder, augmentation, λ2 and its derivatives
├── models/                     Encoder, semantics, forecaster, VQ codebook, denoiser, critic, text stand-in
├── calibration/                Delayed ACI, semantic groups, directional radii, certified margins
├── planning/                   Context, barrier energy, DDIM sampler, projection, selection, trigger
├── control/                    Cubic-spline tracker, HOCBF-QP safety filter
├── teacher/                    MPPI teacher, shaping cost, bootstrap forecaster
├── agents/                     SAGEAgent · CPMPCAgent · TeacherAgent · factory
├── training/                   Collection (serial/parallel), dataset, trainer, checkpoints, aggregation, pipeline
├── eval/                       Runner, recorder, metrics, statistics, protocols, export, benchmark
├── analysis/                   Sliced calibration, failure attribution, trigger/planning statistics
├── theory/                     Lemma and proposition checkers, complexity measurement
└── viz/                        Episode, calibration and benchmark figures
scripts/                        run_pipeline · evaluate · benchmark · run_experiment · demo · verify_theory ·
                                profile_runtime · gen_config_docs
configs/                        default.yaml · tiny.yaml · experiments/*.yaml
docs/                           architecture · experiments · theory · configuration reference
tests/                          85 unit, integration and smoke tests
```

## Scenarios

| ID | Setting | Obstacles | Notes |
|---|---|---|---|
| **S1** | Gate with aperture $w\in[0.7,1.1]$ m | 2–4 crossing | ≈58 % of gates are oracle-feasible; blockers park in the aperture otherwise |
| **S2** | Corridor of width 3 m | 4–6 crossing | Seen classes only |
| **S3** | Corridor of width 3 m | 4–6 crossing | **Open vocabulary**: five held-out classes (e.g. *thin cable*, *glass panel*, *suspended load*) |
| **S4** | Gate | 2–4 crossing | 1–2 vehicle failures, 20 % extra packet loss, falling vehicles |

Obstacles follow constant-velocity, curved, stop-and-go, random-walk or blocker motion. Gates are modelled as two posts plus an
infinite panel, so a team can only traverse inside the aperture. Class posteriors come from a confusion classifier whose top-1
accuracy follows the taxonomy (≈0.82 seen, ≈0.61 held-out).

## Quick start

### Install

```bash
git clone https://github.com/<your-account>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
make test            # fast unit tests (≈1–2 min on CPU)
make theory          # numerical checks of the lemmas and the safety proposition
```

Requirements: Python ≥ 3.10, PyTorch ≥ 2.2, NumPy, SciPy, Clarabel, OSQP, Matplotlib. A GPU is optional.

### Smoke-scale run (minutes on a laptop CPU)

```bash
python scripts/run_pipeline.py --preset tiny --out runs/tiny \
       --steps collect stage1 stage2 calibrate --scenes 4 --iters 150

python scripts/evaluate.py  --run runs/tiny --methods sage diff_gauss cp_mpc --scenarios S2 --seeds 1
python scripts/benchmark.py --run runs/tiny --protocol ablation \
       --only full isotropic_radius gaussian_region --scenarios S2 --seeds 2 --figures
python scripts/profile_runtime.py --preset tiny
python scripts/demo.py --agent teacher --scenario S1 --seed 3 --out episode.png
```

### Paper-scale schedule

```bash
python scripts/run_pipeline.py --preset full --out runs/full --device cuda --workers 32 --tensorboard
python scripts/benchmark.py   --run runs/full --protocol shift --scenarios S2 S3 --seeds 50 --device cuda
python scripts/run_experiment.py configs/experiments/ablation.yaml --run runs/full --device cuda
```

### Python API

```python
from sage.config_io import load_config
from sage.env.scenarios import SceneGenerator
from sage.models.system import SAGEModels
from sage.agents.factory import make_agent
from sage.eval.runner import run_episode

cfg = load_config(preset="tiny", overrides=["calibration.mode=conformal", "ablation.region=directional"])
models = SAGEModels(cfg)                                   # or SAGEModels.load("runs/tiny/models.pt")
scene = SceneGenerator(cfg).generate("S1", seed=3, num_uav=6)
agent = make_agent("sage", cfg, models)
result = run_episode(cfg, agent, scene, seed=3)
print(result.stats.outcome, result.mean_lambda2, result.coverage.get(15))
```

## Training pipeline

`Pipeline` (see `sage/training/pipeline.py`) is **resumable**: every step reads and writes files in the run directory.

```
runs/<name>/
├── config.json, config.yaml        resolved configuration
├── teacher_data/shard_*.pkl        imitation targets, forecast targets, critic cost samples
├── models.pt                       EMA weights + configuration
├── calibration.pkl                 nonconformity scores per (semantic group, lookahead)
├── ckpt_stage{1,2}.pt              optimizer, EMA and RNG state for checkpoint/resume
├── metrics_*.jsonl                 running means (optionally mirrored to TensorBoard)
└── results/<protocol>/             tables (json/csv/md/tex), paired tests, figures
```

| Stage | Trains | Objective |
|---|---|---|
| 1 | encoder, semantic head, forecaster | $\lambda_{fc}\,\mathrm{NLL}_{\text{mixture}}+\lambda_{sem}\,\mathcal L_{sem}$ |
| 2 | codebook, prior, denoiser, critic | $\mathcal L_{\epsilon}+\lambda_{vq}\mathcal L_{VQ}+\lambda_{\pi}\mathrm{CE}+\lambda_q\mathcal L_{\text{quantile-Huber}}$ |
| 3 | all (lower LR) | closed-loop **aggregation**: execute the learned policy, label visited states with the privileged teacher |

All hyperparameters live in `sage/config.py`; the generated reference is [`docs/configuration.md`](docs/configuration.md).
Override anything from the CLI: `--set planner.cfg_weight=2.0 encoder.d_model=192 calibration.gamma=0.01`.

## Evaluation protocols

Defined in `sage/eval/protocols.py`; every protocol is a list of `Variant(name, overrides, scene, num_uav)`.

| Protocol | Conditions |
|---|---|
| `ablation` | full · no semantic increment · isotropic radius · Gaussian region · no connectivity row · periodic trigger · always replan · single strategy · no projection · no barrier guidance · mean selection · no warm start |
| `shift` | nominal · speed ×1.5 · stop-and-go · noise ×2 · unseen class · speed + noise (injected at `shift.time`) |
| `ood` | speed ×1.4 / ×1.8 · 8 crossing obstacles · narrow gates · random-walk motion · wind ×2 · composite stress |
| `scale` | teams of 3–8 vehicles |
| `robustness` | disturbance ×2…×5 · actuation latency 50–200 ms · observation noise ×2…×4 · packet loss |

Encoder ablations (homogeneous graph, untyped relations, no edge bias/gate, no Fourier features, no memory, no λ₂ token, global
frame) change the architecture and therefore require retraining; they are listed in `encoder_variants()`.

**Metrics.** Success / collision / deadlock shares · time to goal · minimum clearance · mean $\lambda_2$ and share of steps below
$\lambda_{\min}$ · latency (mean, p95, share above the 50 ms period) · gate decision accuracy, false-pass and false-block ·
coverage at $k\in\{5,15,30\}$ · trigger composition · relaxation-tier shares · strategy switches.

**Statistics** (`sage/eval/stats.py`): exact Clopper–Pearson and Wilson intervals, percentile bootstrap, paired bootstrap of
matched seeds, exact McNemar test, Holm–Bonferroni correction, Cohen's h.

**Analyses** (`sage/analysis/`): coverage by motion type / semantic group / seen vs. held-out class and reliability curves,
failure attribution for collisions and deadlocks, trigger composition, candidate-level planning statistics.

## Baselines and agents

| Name | Agent | Description |
|---|---|---|
| `sage` | `SAGEAgent` | Full method (Algorithm 1) |
| `diff_gauss` | `SAGEAgent` with Gaussian regions | Same planner, $2\sigma$ regions instead of calibrated ones |
| `cp_mpc` | `CPMPCAgent` | Constant-velocity forecasts, isotropic adaptive regions, sampling MPC, same certified filter |
| `teacher` | `TeacherAgent` | Privileged MPPI with exact obstacle futures; source of imitation targets |

## Theory checks

`sage/theory/` turns statements of the appendix into executable tests (`python scripts/verify_theory.py`):

- **Delayed ACI lemma** — $-\gamma(1-\epsilon)(d{+}1)<\alpha_t<1+\gamma\epsilon(d{+}1)$ and
  $\big|\tfrac1{T-d}\sum e_t-\epsilon\big|\le\tfrac{1+\gamma(d+1)}{\gamma(T-d)}$ on stationary, shifted, alternating and bursty score sequences.
- **Mixture and directional radius** — variance decomposition $n^\top\bar\Sigma n=\sum_m\pi_m n^\top\Sigma_m n+\mathrm{Var}_m(n^\top\mu_m)$,
  the planar ratio $\rho(n)/\rho_{\mathrm{iso}}=\sqrt{\cos^2\theta+(\lambda_2/\lambda_1)\sin^2\theta}$, sublinearity and Lipschitz bound.
- **Conditional safety** — adversarial closed-loop rollouts (commands steering at the obstacle and at teammates, bounded wind,
  initial states satisfying the barrier conditions) report obstacle and pair violations and the relaxation tiers needed.
- **Complexity** — parameter counts and measured FLOPs of every learned module (`python scripts/profile_runtime.py`).

## Extending the framework

<details>
<summary><b>Add a scenario</b></summary>

Add a `ScenarioSpec` to `SCENARIOS` in `sage/env/scenarios.py` (obstacle counts, speeds, motion mix, gate or corridor geometry,
failures, vocabulary). `SceneGenerator.generate(..., overrides={...})` already supports `num_obstacles`, `speed_scale`, `aperture`
and `motion` for stress tests.
</details>

<details>
<summary><b>Add an evaluation protocol</b></summary>

Write a function returning `List[Variant]` in `sage/eval/protocols.py` and register it in `PROTOCOLS`; it becomes available in
`scripts/benchmark.py --protocol <name>` and in `configs/experiments/*.yaml`.
</details>

<details>
<summary><b>Add an agent or baseline</b></summary>

Subclass `sage.agents.base.Agent` (`reset(scene)`, `act(obs) -> (acceleration, AgentInfo)`) and register it in
`sage/agents/factory.py::make_agent`. The runner, metrics, protocols and recorder work unchanged.
</details>

<details>
<summary><b>Swap the text encoder</b></summary>

`LabelBank.build(dim, encoder=...)` accepts any object with `encode_all() -> (C, D)`. `HFTextEncoder` wraps a CLIP text tower
when `transformers` is installed; the default `AttributeTextEncoder` is deterministic and dependency-free.
</details>

<details>
<summary><b>Change the projection solver</b></summary>

`planner.projection_backend` selects `clarabel` (default, interior point) or `osqp`. Both consume the same sparse QP assembled in
`ConvexProjector._assemble`.
</details>

## Design decisions worth knowing

- **Fixed slots, dense masked attention.** Graph snapshots have a fixed node layout so memory states stay aligned when nodes vanish.
- **World-frame constraints, formation-frame generation.** The frames are related by an isometry, so projection is frame-independent.
- **Calibration delay is explicit.** A $k$-step forecast is scored $2k$ control steps later using the region that was active at issue time.
- **Interior-point projection.** Acceleration bounds make the projection too ill-conditioned for a 20-iteration splitting scheme; infeasible
  candidates are discarded and a hold template is always available.
- **Optional ACI level floor.** `alpha_floor` prevents a burst of delayed misses from pinning the scale at the cap; the default follows the cap rule.
- **Learning-independent certification.** The filter never reads learned outputs other than certified regions.

## Testing

```bash
make test        # 73 fast tests
make test-all    # + 12 simulation/training smoke tests (≈2 min)
```

The suite covers closed-form versus autograd gradients of $\lambda_2$ and Hessian–vector products; radius and support-function
properties; the delayed-ACI lemma and long-run coverage; projection feasibility and idempotence; HOCBF-QP safety against
crossing obstacles, adversarial commands and walls; encoder invariance to inactive nodes and all encoder variants; mixture
moments; critic ordering; sampler masking; scenario ranges and determinism; shift and platform-mismatch hooks; exact intervals and
paired tests; protocol definitions, export, failure attribution and sliced calibration; checkpoint/resume; and per-ablation agent runs.

## Limitations

- Paper-scale schedules (hundreds of thousands of iterations, tens of thousands of teacher scenes) are provided as configuration
  but are not executed in this repository; smoke-scale models do not yet imitate the teacher well.
- The frozen text encoder is replaced by a deterministic attribute-based embedding unless a CLIP tower is plugged in.
- External baselines (MAPPO-GNN, GCBF+, MADiff+CBF, SafeDiffuser) should be taken from their official repositories.
- The simulator uses point-mass quadrotors with bounded wind; aerodynamics, perception pipelines and radio propagation are abstracted.
- Planning at paper-scale model sizes is intended for a GPU; CPU timings from the profiler are indicative only.

## Citation

If you use this code, please cite the accompanying paper (replace with the final reference):

```bibtex
@article{sage_uav,
  title   = {Semantics-Aware, Calibrated and Certified Planning for UAV Teams with a Generative Planner},
  author  = {Your Name and Co-authors},
  journal = {arXiv preprint / venue},
  year    = {2025}
}
```

## License

Add your license file (for example MIT or Apache-2.0) and update the badge above.

## Acknowledgements

The implementation builds on PyTorch, NumPy, SciPy, [Clarabel](https://github.com/oxfordcontrol/Clarabel.rs) and
[OSQP](https://osqp.org/), and follows the standard formulations of adaptive conformal inference, high-order control barrier
functions, denoising diffusion implicit models, vector quantization, and quantile regression.
