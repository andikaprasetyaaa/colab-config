# Product Requirements Document (PRD): ColabGuardian (`colab-config`)

| Metadata | Value |
|---|---|
| **Product Name** | ColabGuardian (`colab-config`) |
| **Repository** | `https://github.com/andikaprasetyaaa/colab-config` |
| **Version** | `1.0.0` |
| **Status** | Implemented & Verified (`18/18` automated tests passing) |
| **Target Platforms** | Google Colab Web, Official VS Code Colab Extension (`Google.colab`), Kaggle Notebooks, Local Linux/Windows/macOS |
| **License** | MIT |

---

## 1. Executive Summary

Google Colaboratory is the default cloud notebook environment for millions of ML engineers, researchers, and students, yet long-running workloads suffer from severe operational fragility: sudden disconnects, 12h/24h runtime ceilings, CUDA out-of-memory (OOM) crashes, silent Linux system RAM OOM kills, Google Drive FUSE (`Errno 107`) dropouts, conflicting `.ipynb` kernel metadata, slow repeated `pip install` cycles, and browser tab freezes.

**ColabGuardian** solves these failures through a unified, zero-hard-dependency Python library, CLI, ready-to-use notebooks, and a policy-compliant Browser Companion. Rather than attempting unsafe or ToS-violating tricks (such as bypassing CAPTCHAs or abusing quotas), ColabGuardian maximizes runtime longevity from inside the VM and makes runtime replacement completely seamless so multi-hour or multi-day workloads continue across any hardware transition (`A100 -> L4 -> T4 -> TPU -> CPU`) without losing a single step.

---

## 2. Empirical Problem Statement (Backed by 202 Live-Scraped Issues)

To ground requirements in real developer pain rather than assumptions, we built and executed a live community scraper ([community_scraper.py](../colab_guardian/scraper/community_scraper.py)) across public APIs (`googlecolab/colabtools`, `googlecolab/colab-vscode`, and StackOverflow `google-colaboratory`), supplemented by qualitative analysis of `r/GoogleColab` and Hugging Face Forums.

Key empirical findings from **[202 unique real issues](../research/community_insights_summary.md)**:
1. **Kernel Allocation, GPU Quotas & Metadata Conflicts (42 reports)**: Users hit `"No backend with GPU available"`, `"Found no NVIDIA driver"`, and stuck `"Assigning server..."` loops caused by stale `accelerator`/`gpuClass`/`gpuType` tags.
2. **Google Drive FUSE Drops & I/O Bottlenecks (41 reports)**: `OSError: [Errno 107] Transport endpoint is not connected`, `Errno 5: Input/output error`, severe small-file latency, and hung unpickling directly from `/content/drive`.
3. **VS Code Colab Integration Friction (30 reports)**: Blocking browser widgets (`files.upload`), local-vs-`/content` path mismatches, unsupported `google.colab.userdata` calls, and orphaned remote servers burning Compute Units.
4. **Dependency Conflicts & Repeated Reinstalls (22 reports)**: Slow 5–15 minute `pip install` runs after every VM recycle, NumPy 2.x/CUDA binary conflicts, and `NotImplementedError: A UTF-8 locale is required. Got ANSI_X3.4-1968`.
5. **Browser Tab Freezes & Output Flooding (21 reports)**: Chrome Memory Saver suspending background Colab tabs and unbounded `stdout`/`tqdm` DOM bloat triggering *"Aw, Snap!"*.
6. **Sudden Disconnects, Timeouts & Lost Progress (16 high-severity reports)**: Misunderstanding that Colab autosave only saves notebook code—wiping all in-memory state and `/content` files on disconnect.
7. **Silent System RAM & CUDA VRAM OOM Crashes + Checkpoint Corruption**: Linux OOM killer terminating ~12.7 GiB sessions without Python tracebacks, fragmented CUDA allocators crashing T4 jobs, and mid-write disconnects corrupting checkpoints.

---

## 3. Target Personas & User Stories

| Persona | Primary Goal | Key User Stories |
|---|---|---|
| **ML / Deep Learning Engineer** | Train or fine-tune PyTorch/TensorFlow models over 12–48 hours on Colab Free/Pro without restarting from epoch 0. | *As an ML engineer, when my T4 runtime hits CUDA OOM or disconnects after 8 hours, I want micro-batch size to adapt automatically and my next runtime (even on L4 or CPU) to resume at the exact step and optimizer state.* |
| **Data Engineer / Scraper / ETL Builder** | Run long batch processing or API scraping pipelines on Colab without duplicating or skipping items. | *As a data developer, I want an iterator that skips already-processed items automatically after a runtime switch and stages large Drive archives onto local SSD.* |
| **VS Code + Colab Developer** | Develop locally in VS Code while targeting remote Colab GPUs without metadata lockups or path errors. | *As a VS Code user, I want one CLI command to sanitize broken `.ipynb` GPU metadata and automatic path resolution that works identically locally and on remote `/content`.* |
| **Research Lead / Maintainer** | Track emerging Google Colab platform bugs and standardize resilient notebook templates for a team. | *As a maintainer, I want a live community issue scraper and diagnostic CLI (`doctor`) that audits runtime health in seconds.* |

---

## 4. Functional Requirements

### FR-1: Automated Kernel Selection & `.ipynb` Metadata Governance
- **FR-1.1**: Detect active runtime hardware (GPU tier `H100`/`A100`/`L4`/`V100`/`T4`/`RTX`, TPU, CPU, VRAM, RAM, Disk, CUDA version, driver version) and execute a pre-flight CUDA tensor allocation smoke test.
- **FR-1.2**: Audit `.ipynb` files for conflicting or stale `kernelspec`, `accelerator`, `gpuClass`, `colab.gpuType`, and `machine_shape` fields.
- **FR-1.3**: Provide clean preset profiles (`a100_highram`, `l4_highram`, `v100_standard`, `t4_standard`, `gpu_any`, `tpu_v2`, `cpu_highram`, `cpu_standard`, `vscode_clean`) and automated step-down fallback (`fallback_notebook_kernel()`).
- **FR-1.4**: Automatically compute `device_str`, mixed precision (`bf16`/`fp16`/`fp32`), `micro_batch_size`, `grad_accum_steps`, `pin_memory`, and `num_workers` adapted to whatever hardware is currently attached while maintaining constant `effective_batch_size`.
- **FR-1.5**: Provide opt-in `release_colab_runtime()` (`google.colab.runtime.unassign()`) on completion to prevent idle Compute Unit drain.

### FR-2: Atomic Checkpointing & Cross-Runtime Continuity
- **FR-2.1**: Persist unified `ProjectState` (`epoch`, `global_step`, `dataloader_cursor`, `best_metric`, `tuner_state`, `custom_data`, `metrics_history`, `runtime_history`) alongside model, optimizer, scheduler, scaler, and RNG states (Python, NumPy, PyTorch CPU/CUDA).
- **FR-2.2**: Write checkpoints to local SSD staging first, compute SHA-256 checksums, sync atomically via `.tmp` + `fsync` + `os.replace`, and record metadata in `manifest.json`.
- **FR-2.3**: On resume (`load_latest_valid()`), stage from Drive to local SSD first (preventing Drive unpickle hangs), verify SHA-256, and automatically roll back to earlier verified slots if the latest file is truncated or corrupted.
- **FR-2.4**: Support step-based and wall-clock time-based checkpoint intervals, checkpoint rotation (`keep_last`, `keep_best`), optional secondary mirrors (`gs://`, `s3://`), and graceful `SIGTERM`/`SIGINT`/`atexit` emergency saves.
- **FR-2.5**: Provide `iter_resumable(items, state)` + `step_tick(..., cursor=idx+1)` for exact-once continuation of non-DL batch pipelines across runtime deaths.

### FR-3: Proactive VRAM, System RAM, Disk, `/dev/shm` & Cell Output Guards
- **FR-3.1 (VRAM)**: Configure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and TensorFlow memory growth; monitor utilization/fragmentation; detect retained autograd graph tensor leaks; wrap steps in `oom_safe_step()` with `DynamicBatchTuner` automatic backoff.
- **FR-3.2 (System RAM)**: Read Linux cgroup v1/v2 container limits (with `psutil`, `/proc/meminfo`, and Windows `GlobalMemoryStatusEx` fallbacks); run GC + glibc `malloc_trim(0)`; trigger emergency checkpointing before OOM kills; provide Pandas `downcast_dataframe()`.
- **FR-3.3 (Disk)**: Monitor disk free space, automatically clean safe temporary/pip caches on pressure, and rotate old checkpoints.
- **FR-3.4 (`/dev/shm`)**: Inspect `/dev/shm` capacity and CPU core count to calculate Colab-safe PyTorch `DataLoader` kwargs.
- **FR-3.5 (Output & Locale)**: Rate-limit stdout into a bounded ring buffer (`ThrottledCellLogger`) while writing full logs to persistent files, and auto-patch Colab's `ANSI_X3.4-1968` UTF-8 locale bug.

### FR-4: Google Drive FUSE Resilience & Fast Environment Provisioning
- **FR-4.1**: Detect `Errno 107` (`ENOTCONN`), `Errno 5` (`EIO`), and `Errno 116` (`ESTALE`) on filesystem calls and automatically retry with `drive.mount(..., force_remount=True)` and exponential backoff.
- **FR-4.2**: Provide local SSD staging (`stage_file_to_local`, `stage_and_extract_archive`) for `.zip` and `.tar.*` datasets.
- **FR-4.3**: Maintain a persistent Drive Wheelhouse Cache (`DependencyManager`) with automatic core binary constraint pinning (`numpy`, `torch`, `tensorflow`) and `-q` quiet installation.
- **FR-4.4**: Resolve secrets safely (`google.colab.userdata -> os.environ -> .env`) via `SecretVault` with automatic secret redaction across all logs and webhooks.

### FR-5: Background Watchdog, Multi-Channel Alerts & Browser Companion
- **FR-5.1**: Run a lightweight daemon `RuntimeHeartbeat` updating `heartbeat.json` with live telemetry and lease status (`running` vs `stopped_cleanly` vs `completed`).
- **FR-5.2**: Dispatch rate-limited alerts to Discord, Telegram, generic Webhooks, and local JSONL audit logs for critical lifecycle events (`SESSION_STARTED`, `SESSION_RESUMED`, `OOM_RECOVERED`, `RAM_CRITICAL`, `EMERGENCY_CHECKPOINT`, `TRAINING_COMPLETE`).
- **FR-5.3**: Ship a policy-compliant Tampermonkey userscript and Chrome Extension (Manifest V3) providing a live status HUD, desktop/webhook alerts on disconnects, RAM crashes, GPU limits, or human verification prompts (CAPTCHA), plus 1-click Auto-Resume bootstrap copy.

### FR-6: Live Community Issue Scraper & CLI
- **FR-6.1**: Provide a documented-API-only community scraper (`GitHub REST`, `StackExchange REST`, `Reddit public JSON` with graceful fallback) that classifies issues against the 12-category taxonomy and generates JSON + Markdown reports.
- **FR-6.2**: Expose a clean CLI (`colab-guardian`) with subcommands: `doctor`, `catalog`, `kernel` (`audit`, `set`, `fallback`, `repair-vscode`), `scrape`, and `init-config`.

---

## 5. Non-Functional Requirements

| Category | Requirement |
|---|---|
| **Zero Core Dependency Footprint** | Core `colab_guardian` must install and run using only Python 3.9+ standard library so it never triggers `pip`/NumPy/CUDA conflicts inside Colab. Optional integrations (`torch`, `tensorflow`, `psutil`, `pandas`) degrade gracefully when absent. |
| **Data Integrity** | Zero silent checkpoint corruption: 100% of restored checkpoints verified via SHA-256 with deterministic rollback to previous verified slots. |
| **Cross-Platform Portability** | Must operate seamlessly on Linux (Colab/Kaggle), Windows, and macOS with full unit test pass rate. |
| **Security & Policy Compliance** | Never print or log secret values (`SecretVault.redact()`). Strictly prohibited from bypassing CAPTCHAs, anti-bot gates, authentication controls, or platform rate limits. |
| **Low Runtime Overhead** | Watchdog heartbeat overhead `< 0.5%` CPU and `< 15 MB` RAM; stdout rate-limiting caps DOM growth to `<= 200` lines. |

---

## 6. Success Metrics & Verification Criteria

| Metric | Target | Current Verified Result |
|---|---|---|
| Automated test pass rate | `100%` across all unit & integration tests | **18/18 tests passing (`OK`)** |
| Cross-runtime handoff accuracy | `0` duplicate items, `0` skipped items across simulated T4 crash -> CPU resume | **Verified (`step=10 -> 20`, `25/25` unique items)** |
| Checkpoint corruption recovery | Automatic rollback to prior valid SHA-256 slot | **Verified via forced corruption test** |
| VRAM OOM survival rate | Recover without kernel crash by halving `micro_batch_size` (`32 -> 16 -> 8`) | **Verified (`grad_accum: 1 -> 4`, constant effective BS=32)** |
| Drive `Errno 107` resilience | Auto-remount and retry until atomic write succeeds | **Verified via injected `ENOTCONN` test** |
| Live community coverage | >= 100 real scraped issues mapped to solutions | **202 unique real issues collected & classified** |

---

## 7. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Google Colab Terms of Service enforcement on aggressive browser automation | Account GPU cooldown or suspension | Browser Companion is strictly observability + user alerting; never attempts CAPTCHA bypass or fake activity clicks. |
| Google Drive storage quota exhaustion | Checkpoint sync failure | Automatic checkpoint rotation (`keep_last=2`, `keep_best=1`), local staging cleanup, and optional GCS/S3 mirror backend. |
| Reddit unauthenticated JSON `403` rate blocking | Missing Reddit items in automated scrape runs | Scraper catches `HTTPError` gracefully, logs source status transparently without anti-bot bypass, and continues with GitHub + StackOverflow APIs. |
| PyTorch/CUDA version mismatch on fresh VMs | `torch.cuda.is_available() == False` despite NVIDIA GPU | `HardwareDetector` detects `nvidia-smi` vs PyTorch CUDA mismatch and falls back safely to CPU with explicit remediation guidance. |

---

## 8. Release Roadmap

- **v1.0.0 (Current — Released)**: Full core engine, 12-class netizen problem solver, atomic SHA-256 cross-runtime auto-resume, VRAM/RAM/Disk/SHM/Output/Drive guards, CLI, Browser Companion (Userscript + Chrome Extension MV3), live scraper (202 issues), 2 Colab notebooks, 3 runnable demos, and 18 automated tests.
- **v1.1.0 (Planned)**: Native Hugging Face Hub checkpoint mirror backend, Weights & Biases / TensorBoard metric sync bridge, and GitHub Actions CI workflow for automated weekly community issue scraping.
