"""Example: Resilient PyTorch training with VRAM OOM Auto-Recovery & Cross-Runtime Auto-Resume.

Run this script twice to observe how a simulated crash/disconnect resumes seamlessly
from the exact last epoch, step, optimizer state, and model weights!
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from colab_guardian import ColabGuardian


def run_resilient_training(
    persistent_dir: str | Path = "./.demo_torch_project",
    total_epochs: int = 4,
    steps_per_epoch: int = 10,
    simulate_disconnect_at_step: int | None = None,
) -> dict:
    with ColabGuardian.quick_start(
        project_name="demo_pytorch_resilient",
        persistent_dir=persistent_dir,
        base_batch_size=32,
        save_every_steps=5,
        save_every_seconds=60.0,
        enable_watchdog=True,
    ) as guardian:
        model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 4))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()

        # Automatically adapts to GPU/CPU and loads latest valid SHA-256 checkpoint!
        state = guardian.resume_or_init(model=model, optimizer=optimizer)
        assert guardian.plan is not None
        device = torch.device(guardian.plan.device_str)
        model.to(device)

        if state.completed:
            print(f"[Demo] Training already completed at step {state.global_step}!")
            return state.to_dict()

        for epoch in range(state.epoch, total_epochs):
            state.epoch = epoch
            start_in_epoch = state.global_step % steps_per_epoch

            for local_step in range(start_in_epoch, steps_per_epoch):
                def _train_step(micro_bs: int, grad_accum: int) -> float:
                    optimizer.zero_grad(set_to_none=True)
                    accum_loss = 0.0
                    for _ in range(grad_accum):
                        x = torch.randn(micro_bs, 16, device=device)
                        y = torch.randint(0, 4, (micro_bs,), device=device)
                        logits = model(x)
                        loss = loss_fn(logits, y) / grad_accum
                        loss.backward()
                        # CRITICAL Colab anti-leak pattern: always .detach().item()!
                        accum_loss += float(loss.detach().item())
                    optimizer.step()
                    return accum_loss

                loss_val = guardian.oom_safe_step(_train_step)
                state.global_step += 1
                state.dataloader_cursor = state.global_step
                guardian.step_tick(state, metric=loss_val)

                if simulate_disconnect_at_step and state.global_step == simulate_disconnect_at_step:
                    guardian.save_checkpoint(state, metric=loss_val, tag="pre_disconnect")
                    print(
                        f"[Demo] Simulated sudden Colab disconnect at epoch={epoch}, "
                        f"step={state.global_step}!"
                    )
                    return state.to_dict()

            state.epoch = epoch + 1
            guardian.save_checkpoint(state, metric=state.last_metric)

        guardian.finish(state, metric=state.last_metric, unassign_runtime=False)
        return state.to_dict()


if __name__ == "__main__":
    print("--- Session 1 (Simulating disconnect at step 12) ---")
    s1 = run_resilient_training(simulate_disconnect_at_step=12)
    print(f"Session 1 stopped at step={s1['global_step']}, epoch={s1['epoch']}\n")

    print("--- Session 2 (New runtime resuming automatically) ---")
    s2 = run_resilient_training(simulate_disconnect_at_step=None)
    print(
        f"Session 2 completed={s2['completed']}, final_step={s2['global_step']}, "
        f"sessions_used={len(s2['runtime_history'])}"
    )
