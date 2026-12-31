"""Persistent ProjectState and cross-device RNG state capture/restore."""

from __future__ import annotations

import random
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class RuntimeSessionRecord:
    """Audit trail entry for every runtime instance that worked on a project."""

    session_id: str
    started_at: str
    env_kind: str
    hostname: str
    accelerator_type: str
    device_name: str
    tier_tag: str
    start_step: int = 0
    end_step: Optional[int] = None
    ended_at: Optional[str] = None
    end_reason: Optional[str] = None


@dataclass
class ProjectState:
    """Complete logical progress state persisted across Colab runtime switches."""

    project_name: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    epoch: int = 0
    global_step: int = 0
    dataloader_cursor: int = 0
    completed: bool = False
    best_metric: Optional[float] = None
    last_metric: Optional[float] = None
    last_runtime_tier: Optional[str] = None
    tuner_state: Dict[str, Any] = field(default_factory=dict)
    custom_data: Dict[str, Any] = field(default_factory=dict)
    metrics_history: List[Dict[str, Any]] = field(default_factory=list)
    runtime_history: List[Dict[str, Any]] = field(default_factory=list)
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def record_metric(self, metric_name: str, value: float, max_history: int = 500) -> None:
        self.last_metric = float(value)
        self.metrics_history.append(
            {
                "step": self.global_step,
                "epoch": self.epoch,
                "name": metric_name,
                "value": float(value),
                "ts": datetime.now(timezone.utc).isoformat(),
            }
        )
        if len(self.metrics_history) > max_history:
            self.metrics_history = self.metrics_history[-max_history:]
        self.touch()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectState":
        return cls(
            project_name=str(data.get("project_name", "default_project")),
            run_id=str(data.get("run_id") or uuid.uuid4().hex[:12]),
            epoch=int(data.get("epoch", 0)),
            global_step=int(data.get("global_step", 0)),
            dataloader_cursor=int(data.get("dataloader_cursor", 0)),
            completed=bool(data.get("completed", False)),
            best_metric=data.get("best_metric"),
            last_metric=data.get("last_metric"),
            last_runtime_tier=data.get("last_runtime_tier"),
            tuner_state=dict(data.get("tuner_state") or {}),
            custom_data=dict(data.get("custom_data") or {}),
            metrics_history=list(data.get("metrics_history") or []),
            runtime_history=list(data.get("runtime_history") or []),
            updated_at=str(data.get("updated_at") or datetime.now(timezone.utc).isoformat()),
        )


def capture_rng_states() -> Dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU & CUDA RNG states for reproducible resume."""
    states: Dict[str, Any] = {"python": random.getstate()}
    try:
        import numpy as np  # type: ignore

        states["numpy"] = np.random.get_state()
    except Exception:
        pass
    try:
        import torch  # type: ignore

        states["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            states["torch_cuda"] = torch.cuda.get_rng_state_all()
    except Exception:
        pass
    return states


def restore_rng_states(states: Optional[Dict[str, Any]]) -> List[str]:
    """Restore RNG states safely even when switching between GPU and CPU runtimes."""
    restored: List[str] = []
    if not states:
        return restored
    try:
        if "python" in states:
            random.setstate(states["python"])
            restored.append("python")
    except Exception:
        pass
    try:
        if "numpy" in states:
            import numpy as np  # type: ignore

            np.random.set_state(states["numpy"])
            restored.append("numpy")
    except Exception:
        pass
    try:
        import torch  # type: ignore

        if "torch_cpu" in states:
            cpu_rng = states["torch_cpu"]
            if hasattr(cpu_rng, "cpu"):
                cpu_rng = cpu_rng.cpu()
            torch.set_rng_state(cpu_rng)
            restored.append("torch_cpu")
        if "torch_cuda" in states and torch.cuda.is_available():
            cuda_states = states["torch_cuda"]
            if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
                restored.append("torch_cuda")
    except Exception:
        pass
    return restored
