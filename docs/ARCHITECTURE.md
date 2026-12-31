# ColabGuardian System Architecture

## 1. Cross-Runtime Continuity Flow ("Disconnect -> Switch Runtime -> Resume Seamlessly")

```mermaid
flowchart TD
    A["Runtime #1 Start (e.g., Tesla T4)"] --> B["ColabGuardian.quick_start()"]
    B --> C["Fix UTF-8 Locale + CUDA Allocator + TF Growth"]
    C --> D["KernelSelector: Probe GPU/TPU/CPU & Adapt Plan"]
    D --> E["Resume or Init from Persistent Manifest"]
    E --> F["Training / Workload Loop + oom_safe_step()"]
    F --> G["Heartbeat Watchdog (VRAM / RAM / Disk / SHM)"]
    F --> H["Atomic Checkpointer: SSD Stage -> SHA-256 -> Drive Replace"]
    G -- "RAM >= 86% or SIGTERM" --> H
    F -- "Disconnect / 12h Limit / GPU Quota" --> X["Runtime #1 Terminated"]
    X --> Y["User Opens Runtime #2 (e.g., L4, CPU, or VS Code)"]
    Y --> Z["Run Same 1-Cell Bootstrap"]
    Z --> Z1["Detect Stale Lease in heartbeat.json"]
    Z1 --> Z2["Stage Latest Verified SHA-256 Checkpoint to SSD (Rollback if Corrupt)"]
    Z2 --> Z3["Re-Adapt Micro-Batch Size & Precision for New Hardware"]
    Z3 --> F
```

## 2. Anti-Restart VRAM OOM Recovery Sequence (`oom_safe_step`)

```mermaid
sequenceDiagram
    participant Loop as Training Loop
    participant VG as VRAMGuard
    participant Tuner as DynamicBatchTuner
    participant GPU as CUDA Runtime

    Loop->>VG: oom_safe_step(step_fn)
    VG->>GPU: run step_fn(micro_bs=32, grad_accum=1)
    GPU--xVG: RuntimeError: CUDA out of memory
    VG->>GPU: gc.collect() + empty_cache() + ipc_collect()
    VG->>Tuner: backoff_on_oom() -> micro_bs=16, grad_accum=2
    VG->>GPU: retry step_fn(micro_bs=16, grad_accum=2)
    GPU-->>VG: Success (effective_batch_size remains 32!)
    VG-->>Loop: Return loss (Runtime never restarts!)
```

## 3. Core Architectural Principles

- **Zero Hard Dependencies**: The core package relies strictly on Python 3.9+ standard library so installing it on a fresh Colab VM never conflicts with pre-installed `numpy`, `torch`, `scipy`, or `pyarrow`.
- **Local SSD Staging First**: All checkpoint writes, archive extractions, and pickle/PyTorch loads occur on fast ephemeral SSD (`/content/.cg_work`) and sync atomically to Google Drive, eliminating `Errno 107` drops and FUSE unpickle hangs (`colabtools#3136`).
- **Defense in Depth**:
  1. *Preventive*: `expandable_segments:True`, TF memory growth, `/dev/shm`-safe workers, `ThrottledCellLogger`, UTF-8 locale fix.
  2. *Reactive*: `oom_safe_step()` backoff, cgroup-aware `RAMGuard` GC + `malloc_trim(0)` + emergency checkpoint, `DriveResilienceManager` `Errno 107` auto-remount.
  3. *Recovery*: Atomic SHA-256 multi-slot checkpointer with automatic corruption rollback + `CrossRuntimeContinuity` across heterogeneous hardware tiers.
