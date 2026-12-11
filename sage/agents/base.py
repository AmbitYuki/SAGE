from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..env.simulator import Observation


@dataclass
class AgentInfo:
    plan_event: str = ""
    tier: int = 0
    lam2: float = 0.0
    filter_time: float = 0.0
    plan_time: float = 0.0
    correction: float = 0.0
    strategy: int = -1
    extra: Dict[str, float] = field(default_factory=dict)


class Agent:
    name = "agent"

    def reset(self, scene) -> None:
        raise NotImplementedError

    def act(self, obs: Observation):
        raise NotImplementedError
