from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


@dataclass
class TrainState:
    stage: int
    iteration: int
    model: Dict[str, Any]
    optimizer: Dict[str, Any]
    ema: Dict[str, torch.Tensor]
    rng: Dict[str, Any]


def save_checkpoint(path: str, state: TrainState) -> None:
    tmp = path + ".tmp"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state.__dict__, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, device: str = "cpu") -> Optional[TrainState]:
    if not os.path.exists(path):
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    return TrainState(**blob)


def rng_state(rng: np.random.Generator) -> Dict[str, Any]:
    return {"numpy": rng.bit_generator.state, "torch": torch.get_rng_state()}


def restore_rng(rng: np.random.Generator, state: Dict[str, Any]) -> None:
    rng.bit_generator.state = state["numpy"]
    torch.set_rng_state(state["torch"])
