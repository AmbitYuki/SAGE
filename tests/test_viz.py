import matplotlib

matplotlib.use("Agg")
import numpy as np

from sage.config import SAGEConfig
from sage.env.scenarios import SceneGenerator
from sage.eval.recorder import EpisodeRecord
from sage.viz.episode import plot_timeline


def test_timeline_renders_from_a_synthetic_record(tmp_path):
    cfg = SAGEConfig()
    scene = SceneGenerator(cfg).generate("S2", 1)
    t = np.linspace(0, 10, 200)
    n = scene.num_uav
    rec = EpisodeRecord(
        scene, t, np.zeros((200, n, 3)), np.ones((200, n), bool), np.zeros((200, len(scene.obstacles), 3)), 3 + np.sin(t), np.abs(np.cos(t)) + 0.1,
        np.full(200, 1.0), np.abs(np.sin(2 * t)), (t > 5).astype(int), [(1.0, "init"), (4.0, "time_to_violation")], np.zeros(200), np.zeros(200),
    )
    out = tmp_path / "timeline.png"
    plot_timeline(rec, str(out))
    assert out.exists() and out.stat().st_size > 5000
