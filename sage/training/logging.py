from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional


class MetricLogger:
    """JSON-lines logger with running means and an optional TensorBoard mirror."""

    def __init__(self, path: Optional[str] = None, tensorboard_dir: Optional[str] = None, window: int = 50):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.window = window
        self.buffers: Dict[str, list] = defaultdict(list)
        self.t0 = time.time()
        self.writer = None
        if tensorboard_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(tensorboard_dir)
            except Exception:
                self.writer = None

    def update(self, values: Dict[str, float]) -> None:
        for k, v in values.items():
            buf = self.buffers[k]
            buf.append(float(v))
            if len(buf) > self.window:
                buf.pop(0)

    def running(self) -> Dict[str, float]:
        return {k: sum(v) / len(v) for k, v in self.buffers.items() if v}

    def log(self, step: int, stage: int, extra: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        rec = {"step": step, "stage": stage, "sec": time.time() - self.t0, **self.running(), **(extra or {})}
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if self.writer is not None:
            for k, v in rec.items():
                if k not in ("step", "stage", "sec"):
                    self.writer.add_scalar(f"stage{stage}/{k}", v, step)
        return rec

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
