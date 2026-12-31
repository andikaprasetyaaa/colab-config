"""Seamless Cross-Runtime Continuity & Auto-Resume Orchestrator.

When Google Colab disconnects, hits the 12h limit, or switches hardware (e.g., T4 -> L4
or GPU -> CPU fallback or Colab Web -> VS Code / Kaggle / Local), this engine restores
the exact last valid checkpoint, reconciles hardware differences, records the handoff in
`runtime_history`, and continues processing from the exact `global_step` & `dataloader_cursor`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, TypeVar

from ..checkpoint.manager import AtomicCheckpointer, CheckpointRecord
from ..checkpoint.state import ProjectState, RuntimeSessionRecord
from ..env.path_bridge import RuntimeEnvironment
from ..guards.vram_guard import DynamicBatchTuner
from ..kernel.selector import AdaptedRuntimePlan, KernelSelector
from .heartbeat import RuntimeHeartbeat

T = TypeVar("T")


@dataclass
class ResumeReport:
    """Detailed summary of how the project resumed or initialized on the current runtime."""

    resumed: bool
    interrupted_previous_session: bool
    runtime_switched: bool
    previous_tier: Optional[str]
    current_tier: str
    resumed_from_checkpoint: Optional[str]
    resumed_step: int
    resumed_epoch: int
    resumed_cursor: int
    session_id: str
    notes: List[str] = field(default_factory=list)


class CrossRuntimeContinuity:
    """Coordinates seamless continuation across dead/replaced Colab runtimes."""

    def __init__(
        self,
        project_name: str,
        checkpointer: AtomicCheckpointer,
        kernel_selector: KernelSelector,
        env: RuntimeEnvironment,
        heartbeat: Optional[RuntimeHeartbeat] = None,
    ) -> None:
        self.project_name = project_name
        self.checkpointer = checkpointer
        self.kernel_selector = kernel_selector
        self.env = env
        self.heartbeat = heartbeat
        self.session_id = uuid.uuid4().hex[:10]

    def resume_or_initialize(
        self,
        effective_batch_size: int = 32,
        model: Optional[Any] = None,
        optimizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        restore_rng: bool = True,
        hardware_override: Optional[Any] = None,
    ) -> Tuple[ProjectState, AdaptedRuntimePlan, DynamicBatchTuner, Dict[str, Any], ResumeReport]:
        """Restore latest valid checkpoint if present, adapt to new runtime hardware, and register session."""
        notes: List[str] = []
        interrupted_prev = False

        if self.heartbeat is not None:
            prev_lease = self.heartbeat.read_previous_lease()
            if prev_lease and prev_lease.get("status") == "running":
                interrupted_prev = True
                notes.append(
                    f"Detected ungraceful termination of previous session "
                    f"'{prev_lease.get('session_id')}' (last beat: {prev_lease.get('updated_at')}). "
                    "Recovering automatically from latest SHA-256 verified checkpoint."
                )

        # Probe current hardware first to know map_location
        initial_plan = self.kernel_selector.select_and_adapt(
            effective_batch_size=effective_batch_size,
            hardware=hardware_override,
        )
        map_loc = "cuda" if initial_plan.device_str == "cuda" else "cpu"

        loaded = self.checkpointer.load_latest_valid(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=map_loc,
            restore_rng=restore_rng,
        )

        extra: Dict[str, Any] = {}
        ckpt_rec: Optional[CheckpointRecord] = None
        if loaded is not None:
            state, extra, ckpt_rec = loaded
            resumed = True
            prev_tier = state.last_runtime_tier
            # Re-run adaptation knowing previous_tier so runtime switch notes are accurate
            plan = self.kernel_selector.select_and_adapt(
                effective_batch_size=effective_batch_size,
                previous_tier=prev_tier,
                hardware=hardware_override,
            )
            notes.extend(plan.advisory_notes)
            if plan.runtime_changed:
                # Re-center tuner for the new runtime hardware!
                tuner = DynamicBatchTuner(
                    effective_batch_size=plan.effective_batch_size,
                    initial_micro_batch_size=plan.micro_batch_size,
                )
                notes.append(
                    f"Cross-runtime handoff succeeded ({prev_tier} -> {plan.hardware.tier_tag}). "
                    f"Continuing from epoch={state.epoch}, step={state.global_step}, cursor={state.dataloader_cursor}."
                )
            else:
                tuner = DynamicBatchTuner(
                    effective_batch_size=plan.effective_batch_size,
                    initial_micro_batch_size=plan.micro_batch_size,
                )
                if state.tuner_state:
                    tuner.load_state_dict(state.tuner_state)
        else:
            resumed = False
            prev_tier = None
            plan = initial_plan
            notes.extend(plan.advisory_notes)
            state = ProjectState(
                project_name=self.project_name,
                last_runtime_tier=plan.hardware.tier_tag,
            )
            tuner = DynamicBatchTuner(
                effective_batch_size=plan.effective_batch_size,
                initial_micro_batch_size=plan.micro_batch_size,
            )

        state.last_runtime_tier = plan.hardware.tier_tag
        state.tuner_state = tuner.state_dict()
        session_entry = RuntimeSessionRecord(
            session_id=self.session_id,
            started_at=datetime.now(timezone.utc).isoformat(),
            env_kind=self.env.kind,
            hostname=self.env.hostname,
            accelerator_type=plan.hardware.accelerator_type,
            device_name=plan.hardware.device_name,
            tier_tag=plan.hardware.tier_tag,
            start_step=state.global_step,
        )
        state.runtime_history.append(session_entry.__dict__)

        report = ResumeReport(
            resumed=resumed,
            interrupted_previous_session=interrupted_prev,
            runtime_switched=plan.runtime_changed,
            previous_tier=prev_tier,
            current_tier=plan.hardware.tier_tag,
            resumed_from_checkpoint=ckpt_rec.filename if ckpt_rec else None,
            resumed_step=state.global_step,
            resumed_epoch=state.epoch,
            resumed_cursor=state.dataloader_cursor,
            session_id=self.session_id,
            notes=notes,
        )
        return state, plan, tuner, extra, report

    @staticmethod
    def iter_resumable(
        items: Sequence[T],
        state: ProjectState,
    ) -> Iterator[Tuple[int, T]]:
        """Iterate over a sequence skipping items already completed before a runtime disconnect.

        Pairs cleanly with `guardian.step_tick(state, cursor=idx + 1)` (no double-increment)
        while preserving crash safety if an exception occurs mid-item.
        """
        start_idx = max(0, int(state.dataloader_cursor))
        for idx in range(start_idx, len(items)):
            yield idx, items[idx]
            if state.dataloader_cursor <= idx:
                state.dataloader_cursor = idx + 1
                state.global_step += 1
