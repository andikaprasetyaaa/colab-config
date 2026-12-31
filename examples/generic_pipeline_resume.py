"""Example: Generic non-DL workload (scraping / ETL / batch inference) resuming across runtimes."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_guardian import ColabGuardian


def run_batch_pipeline(
    persistent_dir: str | Path = "./.demo_generic_pipeline",
    interrupt_after: int | None = None,
) -> dict:
    items = [f"task_{i:03d}" for i in range(25)]

    with ColabGuardian.quick_start(
        project_name="demo_etl_pipeline",
        persistent_dir=persistent_dir,
        save_every_steps=5,
        enable_watchdog=False,
    ) as guardian:
        state = guardian.resume_or_init()
        processed = state.custom_data.setdefault("processed_items", [])

        count_this_session = 0
        for idx, item in guardian.iter_resumable(items, state):
            processed.append({"idx": idx, "item": item, "ok": True})
            guardian.step_tick(state, cursor=idx + 1)
            count_this_session += 1
            if interrupt_after is not None and count_this_session >= interrupt_after:
                guardian.save_checkpoint(state, tag="handoff")
                print(f"[ETL] Interrupted after {count_this_session} items (cursor={state.dataloader_cursor})")
                return state.to_dict()

        guardian.finish(state)
        return state.to_dict()


if __name__ == "__main__":
    print("--- Runtime #1 (processes first 10 items then disconnects) ---")
    r1 = run_batch_pipeline(interrupt_after=10)
    print("After Runtime #1 cursor:", r1["dataloader_cursor"])

    print("--- Runtime #2 (automatically continues from item #10 to #25) ---")
    r2 = run_batch_pipeline(interrupt_after=None)
    print(
        "After Runtime #2 completed:",
        r2["completed"],
        "total unique processed:",
        len(r2["custom_data"]["processed_items"]),
    )
