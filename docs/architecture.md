# Architecture

## Control loop (Algorithm 1)

```
                      +-------------------------- simulator (20 Hz) ---------------------------+
                      |  QuadNetwork: double integrators, bounded wind, failures, stochastic links |
                      |  obstacle tracks (cv / curved / stop-go / random walk / blocker), gates   |
                      +----------------------------------+--------------------------------------+
                                                         | Observation (noisy states, tracked obstacles,
                                                         |  class posteriors, link graph, message ages)
          every 2nd control step (10 Hz)                 v
  +--------------------------------------------------------------------------------------------+
  | GraphBuilder  ->  HeteroEncoder (L relational attention layers + gated memory + global token) |
  |                    |                                                                         |
  |                    +-> SemanticModule: descriptor [W_s t_bar || u], increment Delta_e          |
  |                    +-> MixtureForecaster -> moment matching -> (mu_bar_k, Sigma_bar_k)         |
  |  ConformalCalibrator: score, delayed ACI per (group, k) -> q_k       <- realized positions     |
  |  MarginEngine: directional radius, certified radius, passability m_j, time-to-violation       |
  |  EventTrigger: breach | time-to-violation | membership | passability | stall | period          |
  +-------------------------------------------+------------------------------------------------+
                                              | trigger fires
                                              v
  +--------------------------------------------------------------------------------------------+
  | Planner: prior over M strategy codes -> top-M_s codes x S samples                           |
  |   GuidedDDIMSampler (CFG + barrier guidance J(tau), warm start from the shifted last plan)  |
  |   ConvexProjector (obstacle / post / wall / pair half-spaces, acceleration bound)           |
  |   QuantileCritic -> CVaR_alpha -> RiskAwareSelector (hysteresis kappa_h), hold fallback     |
  +-------------------------------------------+------------------------------------------------+
                                              | plan (world frame)
          every control step (20 Hz)          v
  +--------------------------------------------------------------------------------------------+
  | PlanTracker (cubic spline + PD)  ->  a_nom  ->  SafetyFilter (HOCBF-QP)                      |
  |   rows: obstacle, pair, static posts, walls, connectivity (grad + Hessian-vector), box       |
  |   tiers: 0 hard  1 relax connectivity  2 floor radii with slack  3 brake                      |
  +--------------------------------------------------------------------------------------------+
```

## Packages

| Package | Responsibility |
|---|---|
| `sage.env` | Taxonomy, scenario generators, obstacle motion, dynamics, classifier, perception, simulator, shift injection |
| `sage.graph` | Typed fixed-slot graph snapshots, augmentation, Laplacian utilities |
| `sage.models` | All learned modules and the `SAGEModels` container |
| `sage.calibration` | Conformal calibration, groups, margins and certified radii |
| `sage.planning` | Context, energy, sampler, projection, selection, trigger |
| `sage.control` | Tracking law and the certified QP filter |
| `sage.teacher` | Privileged MPPI teacher, shared cost, bootstrap forecaster |
| `sage.agents` | `SAGEAgent`, `CPMPCAgent`, `TeacherAgent`, factory |
| `sage.training` | Collection (serial and parallel), dataset, trainer with checkpoint/resume, aggregation, pipeline, diagnostics |
| `sage.eval` | Runner, recorder, metrics, statistics, protocols, export, benchmark |
| `sage.analysis` | Sliced calibration, failure attribution, trigger and planning statistics |
| `sage.theory` | Numerical verification of the lemmas and the safety proposition, FLOP and parameter counting |
| `sage.viz` | Plotting utilities for episodes, calibration and benchmarks |

## Design decisions

* **Fixed slots.** Snapshots have a fixed node layout (`uav | obstacle | gate | zone | goal`) so that memory states stay aligned
  when nodes disappear, and attention is evaluated densely with masks (the graphs have fewer than 20 nodes).
* **Frames.** Plans are generated in the formation frame (origin at the centroid, x-axis toward the goal); projection, energy and
  filter operate in the world frame, which is an isometry of the formation frame, so the projection is frame-independent.
* **Calibration delay.** A k-step forecast is scored `2k` control steps after it is issued; the update uses the region that was
  active at issue time. `ConformalCalibrator` stores the issued mean, covariance and scale for this purpose.
* **Certification independent of learning.** The filter consumes only certified regions and platform constants; the learned planner
  can emit arbitrary plans (Proposition on conditional safety), and `sage.theory.safety` checks this with adversarial commands.
