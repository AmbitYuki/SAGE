from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from ..eval.runner import EpisodeResult


def trigger_shares(results: Sequence[EpisodeResult]) -> Dict[str, float]:
    """Percentage of planning events per trigger cause over all episodes."""
    total: Dict[str, int] = {}
    for r in results:
        for k, v in r.plan_events.items():
            total[k] = total.get(k, 0) + v
    n = max(sum(total.values()), 1)
    return {k: 100.0 * v / n for k, v in sorted(total.items())}


def trigger_rate(results: Sequence[EpisodeResult], dt: float = 0.05) -> float:
    """Planning events per perception tick (percent), the quantity traded against latency in the paper."""
    ev = sum(sum(r.plan_events.values()) for r in results)
    ticks = sum(max(r.stats.steps // 2, 1) for r in results)
    return 100.0 * ev / ticks
