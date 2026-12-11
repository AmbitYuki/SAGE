import numpy as np

from sage.analysis.calibration_slices import coverage_by_slice, static_quantiles, worst_slice_gap
from sage.analysis.failures import COLLISION_CAUSES, DEADLOCK_CAUSES, classify_collision, classify_deadlock, failure_breakdown
from sage.eval.export import to_rows, write_csv, write_latex, write_markdown
from sage.eval.metrics import summarize
from sage.eval.protocols import PROTOCOLS, paired_comparison, records_to_table
from sage.eval.runner import EpisodeResult
from sage.env.simulator import EpisodeStats
from sage.training.aggregate import ScoreTable


def _res(success, collision=False, kind="", gate_feasible=None, attempted=False, switches=0, events=None):
    st = EpisodeStats(success=success, collision=collision, collision_kind=kind, t_goal=30.0 if success else float("nan"), steps=1000, gate_attempted=attempted)
    return EpisodeResult("S1", 0, st, 3.0, events or {"periodic": 5}, np.array([90, 5, 0, 0]), [10.0, 20.0, 60.0], gate_feasible, switches)


def test_summary_and_gate_metrics():
    rs = [_res(True, gate_feasible=True, attempted=True), _res(False, gate_feasible=False, attempted=False), _res(False, True, "gate", False, True), _res(False, gate_feasible=True, attempted=False)]
    s = summarize(rs)
    assert s["success"] == 25.0 and s["collision"] == 25.0 and s["deadlock"] == 50.0
    assert s["gate_false_pass"] == 50.0 and s["gate_false_block"] == 50.0 and s["viol_50ms_pct"] > 0


def test_protocol_variant_names_are_unique_and_nonempty():
    for name, f in PROTOCOLS.items():
        names = [v.name for v in f()]
        assert names and len(names) == len(set(names)), name


def test_paired_comparison_ranks_a_worse_variant():
    rng = np.random.default_rng(0)
    good = [_res(bool(rng.random() < 0.95)) for _ in range(60)]
    bad = [_res(bool(rng.random() < 0.6)) for _ in range(60)]
    recs = {("sage", "full", "S1"): good, ("sage", "ablated", "S1"): bad}
    comp = paired_comparison(recs, ("sage", "full"), ["S1"])
    entry = comp["sage:ablated"]["S1"]
    assert entry["delta_success"] < 0 and entry["p_boot"] < 0.05


def test_export_writes_all_formats(tmp_path):
    table = records_to_table({("sage", "full", "S1"): [_res(True)], ("sage", "x", "S1"): [_res(False)]})
    write_csv(table, str(tmp_path / "t.csv"))
    write_markdown(table, str(tmp_path / "t.md"))
    write_latex(table, str(tmp_path / "t.tex"), caption="c", label="l")
    assert len(to_rows(table)) == 2 and "\\begin{tabular}" in (tmp_path / "t.tex").read_text()
    assert (tmp_path / "t.csv").read_text().startswith("method,scenario")


def test_failure_classification_uses_stats():
    assert classify_collision(_res(False, True, "gate"), None) == COLLISION_CAUSES[4]
    assert classify_collision(_res(False, True, "pair"), None) == COLLISION_CAUSES[3]
    assert classify_deadlock(_res(False, gate_feasible=False, attempted=False), None) == DEADLOCK_CAUSES[0]
    assert classify_deadlock(_res(False, gate_feasible=True, attempted=False), None) == DEADLOCK_CAUSES[1]
    assert classify_deadlock(_res(False, switches=12), None) == DEADLOCK_CAUSES[2]
    fb = failure_breakdown([_res(False, True, "wall"), _res(False), _res(True)])
    assert sum(fb["collision"].values()) == 1 and sum(fb["deadlock"].values()) == 1


def test_sliced_coverage_flags_the_shifted_slice():
    rng = np.random.default_rng(0)
    n = 4000
    kind = np.where(rng.random(n) < 0.5, "cv", "stop_go")
    score = np.abs(rng.normal(size=n)) * np.where(kind == "stop_go", 2.5, 1.0)
    tab = ScoreTable(np.full(n, 5), np.zeros(n, int), kind, np.zeros(n, bool), score, np.full(n, "S1"))
    cal = ScoreTable(np.full(n, 5), np.zeros(n, int), np.full(n, "cv"), np.zeros(n, bool), np.abs(rng.normal(size=n)), np.full(n, "S1"))
    q = static_quantiles(cal, 0.02, [5])
    sl = coverage_by_slice(tab, q, 5)
    assert sl["motion:cv"] > 96 and sl["motion:stop_go"] < sl["motion:cv"] - 10
    assert worst_slice_gap(sl, 98.0) > 10
