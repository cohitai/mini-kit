"""TensorBoard logging for the training scripts: one run folder per training, under runs/.

    tb = tblog.writer("agent-lora-v6")      # runs/agent-lora-v6-20261214T1530Z/
    tb.scalar("train/loss", 0.42, step)

`make tb` serves runs/ on port 6006 (Tailscale IP on Ehrlich), so the curves are visible from
the Mac while a training runs. Without the tensorboard package this logs nothing and never
fails a training.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUNS = Path(__file__).resolve().parent.parent / "runs"


class Writer:
    def __init__(self, name: str, config: dict[str, Any] | None = None) -> None:
        self.dir = RUNS / f"{name}-{datetime.now(UTC).strftime('%Y%m%dT%H%MZ')}"
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:  # tensorboard not installed: keep training, just don't log
            self._w = None
            print("tensorboard not installed: no curves for this run", flush=True)
            return
        self._w = SummaryWriter(str(self.dir))
        if config:
            self._w.add_text("config", "\n".join(f"    {k}: {v}" for k, v in config.items()))
        print(f"tensorboard: {self.dir.relative_to(RUNS.parent)} (make tb)", flush=True)

    def scalar(self, tag: str, value: float | None, step: int) -> None:
        if self._w is not None and value is not None:
            self._w.add_scalar(tag, value, step)
            self._w.flush()

    def scalars(self, values: dict[str, Any], step: int, prefix: str = "") -> None:
        for k, v in values.items():
            if isinstance(v, int | float) and not isinstance(v, bool):
                self.scalar(f"{prefix}{k}", float(v), step)

    def close(self) -> None:
        if self._w is not None:
            self._w.close()


def writer(name: str, config: dict[str, Any] | None = None) -> Writer:
    return Writer(name, config)
