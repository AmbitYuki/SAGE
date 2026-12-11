from __future__ import annotations

import pickle
from typing import Dict, Optional, Tuple

import numpy as np

from ..config import SAGEConfig
from ..models.system import SAGEModels
from .base import Agent
from .cpmpc_agent import CPMPCAgent
from .sage_agent import SAGEAgent
from .teacher_agent import TeacherAgent


def load_calibration(path: Optional[str]) -> Optional[Dict[Tuple[int, int], np.ndarray]]:
    if path is None:
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def make_agent(name: str, cfg: SAGEConfig, models: Optional[SAGEModels] = None, calibration=None, device: str = "cpu", alpha_floor: Optional[float] = None) -> Agent:
    """Agents: ``sage`` (full method), ``diff_gauss`` (Gaussian 2-sigma regions instead of calibrated ones), ``cp_mpc`` (conformal MPC baseline), ``teacher``."""
    if name == "teacher":
        return TeacherAgent(cfg)
    if name == "cp_mpc":
        return CPMPCAgent(cfg)
    c = cfg.copy()
    if name == "diff_gauss":
        c.calibration.mode = "gaussian"
    elif name != "sage":
        raise ValueError(f"unknown agent {name}")
    agent = SAGEAgent(c, models, device, alpha_floor=alpha_floor)
    if calibration is not None and c.calibration.mode == "conformal":
        agent.load_calibration(calibration)
    return agent
