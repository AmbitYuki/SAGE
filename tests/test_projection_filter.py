import numpy as np

from sage.calibration.margins import EntityForecastSummary, MarginEngine
from sage.config import SAGEConfig
from sage.control.safety_filter import SafetyFilter
from sage.env.scenarios import WallSpec
from sage.planning.context import PlanningContext
from sage.planning.projection import ConvexProjector, plan_margins
from sage.utils.geometry import FormationFrame


def _context(cfg, obstacle_xy=(4.0, 0.0), h=None):
    h = h or cfg.planner.horizon
    mu = np.tile(np.array([[*obstacle_xy, 1.5]]), (1, h, 1)).astype(float)
    sig = np.tile(0.02 * np.eye(3), (1, h, 1, 1))
    frame = FormationFrame(np.array([0.0, 0.0, 1.5]), 0.0)
    return PlanningContext(
        cfg, frame, np.zeros((3, 3)), np.ones(3, dtype=bool), mu, sig, np.full((1, h), 3.0), np.array([0.5]),
        np.zeros((1, h)), np.zeros((0, 3)), np.zeros(0), [], h,
    )


def _straight(h, starts, speed=0.15):
    return np.stack([s + np.arange(h)[:, None] * np.array([speed, 0, 0]) for s in starts])


def test_projection_returns_feasible_plan_and_is_identity_when_feasible():
    cfg = SAGEConfig()
    h = cfg.planner.horizon
    ctx = _context(cfg, obstacle_xy=(40.0, 10.0))
    starts = np.array([[0, 0.8, 1.5], [0, -0.8, 1.5], [-1.0, 0.0, 1.5]])
    plan = _straight(h, starts)
    res = ConvexProjector(cfg).project(plan, ctx, starts)
    assert res.feasible and res.shift < 1e-9


def test_projection_pushes_plan_out_of_obstacle_region():
    cfg = SAGEConfig()
    h = cfg.planner.horizon
    ctx = _context(cfg, obstacle_xy=(3.0, 0.1))
    starts = np.array([[0, 1.2, 1.5], [0, -1.2, 1.5], [-1.0, 0.0, 1.5]])
    plan = _straight(h, starts, speed=0.12)
    before = min(v.min() for v in plan_margins(plan, ctx, cfg.dynamics.d_s).values())
    res = ConvexProjector(cfg).project(plan, ctx, starts)
    assert before < 0
    if res.feasible:
        after = min(v.min() for v in plan_margins(res.plan, ctx, cfg.dynamics.d_s).values())
        assert after >= -1e-3
        assert np.allclose(res.plan[:, 0], starts)


def test_projection_reports_infeasible_when_start_is_inside_region():
    cfg = SAGEConfig()
    h = cfg.planner.horizon
    ctx = _context(cfg, obstacle_xy=(0.2, 0.0))
    starts = np.array([[0, 0.0, 1.5], [0, 2.0, 1.5], [0, -2.0, 1.5]])
    res = ConvexProjector(cfg).project(_straight(h, starts), ctx, starts)
    assert not res.feasible


def _obstacle(y, vy):
    h = 30
    pos = np.array([0.0, y, 1.5])
    return EntityForecastSummary(0, 0, np.tile(pos, (h, 1)), np.tile(0.01 * np.eye(3), (h, 1, 1)), np.full(h + 1, 3.0), 0.5, 0.1,
                                 np.array([0, vy, 0.0]), np.zeros(3), pos)


def test_filter_passes_nominal_command_when_far():
    cfg = SAGEConfig()
    eng = MarginEngine(cfg)
    pos = np.array([[-8, 0, 1.5], [-9, 1.0, 1.5], [-9, -1.0, 1.5]], float)
    vel = np.tile([1.0, 0, 0], (3, 1))
    a_nom = np.tile([0.2, 0, 0], (3, 1))
    res = SafetyFilter(cfg, eng).filter(pos, vel, a_nom, [_obstacle(10.0, 0.0)], np.zeros((0, 3)), np.zeros(0), [])
    assert res.tier == 0 and np.allclose(res.accel, a_nom, atol=1e-4)


def test_filter_keeps_certified_margin_in_closed_loop():
    cfg = SAGEConfig()
    eng = MarginEngine(cfg)
    sf = SafetyFilter(cfg, eng)
    pos = np.array([[-3, 0, 1.5], [-3.7, 0.7, 1.5], [-3.7, -0.7, 1.5]], float)
    vel = np.tile([1.0, 0, 0], (3, 1))
    worst = 1e9
    phys = 0.5 + cfg.dynamics.r_d
    for k in range(160):
        y = 0.4 - 0.2 * 0.05 * k
        obs = _obstacle(y, -0.2)
        a_nom = 1.5 * (np.array([4.0, 0, 1.5]) - pos) * 0.3 - 1.5 * vel
        res = sf.filter(pos, vel, a_nom, [obs], np.zeros((0, 3)), np.zeros(0), [])
        vel = vel + res.accel * 0.05
        pos = pos + vel * 0.05
        worst = min(worst, float(np.min(np.linalg.norm(pos - obs.pos0, axis=1) - phys)))
    assert worst > 0.0


def test_filter_respects_wall_constraint():
    cfg = SAGEConfig()
    eng = MarginEngine(cfg)
    wall = WallSpec(np.array([0.0, 1.5, 1.5]), np.array([0.0, -1.0, 0.0]), -5.0, 5.0)
    pos = np.array([[0.0, 1.0, 1.5], [-1.0, 0.0, 1.5], [-1.0, -0.8, 1.5]])
    vel = np.zeros((3, 3))
    a_nom = np.tile([0.0, 3.0, 0.0], (3, 1))
    res = SafetyFilter(cfg, eng).filter(pos, vel, a_nom, [], np.zeros((0, 3)), np.zeros(0), [wall])
    assert res.accel[0, 1] < a_nom[0, 1]
