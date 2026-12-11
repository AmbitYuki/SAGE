from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from ..config import SAGEConfig


@dataclass
class TriggerState:
    last_plan_t: float = -1e9
    members: Set[int] = field(default_factory=set)
    gate_states: Optional[np.ndarray] = None
    slow_since: Optional[float] = None
    last_cause: str = ""


class EventTrigger:
    """Event-triggered replanning of Eq. (trigger): breach, time-to-violation, membership, passability, stall, period."""

    def __init__(self, cfg: SAGEConfig):
        self.cfg = cfg
        self.state = TriggerState()
        self.counts: Dict[str, int] = {}

    def reset(self) -> None:
        self.state = TriggerState()
        self.counts = {}

    def check(
        self,
        t: float,
        breach: bool,
        t_viol: float,
        members: Set[int],
        gate_states: np.ndarray,
        centroid_speed: float,
        plan_exists: bool,
    ) -> str:
        p, st = self.cfg.planner, self.state
        cause = ""
        mode = self.cfg.ablation.trigger
        if not plan_exists:
            cause = "init"
        elif mode == "always":
            cause = "always"
        elif mode == "periodic":
            if t - st.last_plan_t >= p.trigger_period:
                cause = "periodic"
        elif breach:
            cause = "calibration_breach"
        elif t_viol < p.trigger_ttv:
            cause = "time_to_violation"
        elif members != st.members:
            cause = "membership"
        elif st.gate_states is not None and len(gate_states) == len(st.gate_states) and np.any(
            (st.gate_states == 0) != (gate_states == 0)
        ):
            cause = "passability"
        else:
            if centroid_speed < p.stall_speed:
                st.slow_since = t if st.slow_since is None else st.slow_since
                if t - st.slow_since >= p.stall_time:
                    cause = "stall"
            else:
                st.slow_since = None
            if not cause and t - st.last_plan_t >= p.trigger_period:
                cause = "periodic"
        if cause:
            st.last_plan_t = t
            st.members = set(members)
            st.gate_states = gate_states.copy()
            st.slow_since = None
            st.last_cause = cause
            self.counts[cause] = self.counts.get(cause, 0) + 1
        return cause
