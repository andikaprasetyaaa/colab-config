<p align="center">
  <img src="assets/banner.gif" alt="ColabGuardian (colab-config) — Automated Kernel Selection, VRAM/RAM Guards & Cross-Runtime Auto-Resume" width="100%" />
</p>

<p align="center">
  <strong>Automated Kernel Selection, Anti-OOM VRAM/RAM/Disk/Drive Protection &amp; Seamless Cross-Runtime Auto-Resume for Google Colab</strong>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+" /></a>
  <a href="#quick-installation"><img src="https://img.shields.io/badge/core%20dependencies-zero-10B981" alt="Zero Core Dependencies" /></a>
  <a href="docs/PRD.md"><img src="https://img.shields.io/badge/PRD-English%20Spec-F9AB00" alt="Product Requirements Document" /></a>
  <a href="research/community_insights_summary.md"><img src="https://img.shields.io/badge/researched%20issues-202%20live%20scraped-38BDF8" alt="202 Live Scraped Community Issues" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748B" alt="MIT License" /></a>
</p>

---

**ColabGuardian** (`andikaprasetyaaa/colab-config`) is a production-grade resilience toolkit engineered directly from **202+ real-world Google Colab issues** scraped from GitHub (`googlecolab/colabtools`, `googlecolab/colab-vscode`), StackOverflow (`google-colaboratory`), Reddit (`r/GoogleColab`), and Hugging Face Forums.

It keeps your Colab runtime healthy so it doesn't silently crash or restart—and whenever a Colab VM inevitably disconnects, hits a 12h/24h limit, or switches hardware (`A100 -> L4 -> T4 -> CPU`), your project resumes automatically on the new runtime from the **exact last step, epoch, optimizer state, and dataloader cursor** with zero progress lost.

---

## Core Capabilities

### 1. Automated Kernel Selection & Hardware Adaptation (`colab_guardian.kernel`)
- **Notebook Metadata Automation**: Audits, repairs, and rewrites `.ipynb` metadata (`kernelspec`, `accelerator`, `gpuClass`, `colab.gpuType`, `machine_shape`) for Google Colab Web and the official VS Code Colab extension (resolves stuck `"Assigning server..."` loops).
- **Priority Fallback Chain**: Steps down cleanly (`A100 -> L4 -> V100 -> T4 -> gpu_any -> TPU -> CPU`) when GPU quotas or regional capacity run out.
- **Pre-Flight CUDA Health Probe**: Detects broken NVIDIA drivers (`RuntimeError: Found no NVIDIA driver`) before heavy model initialization.
- **Dynamic Hyperparameter Adaptation**: Automatically adjusts `device`, `precision` (`bf16`/`fp16`/`fp32`), `micro_batch_size`, and `grad_accum_steps` so your **effective batch size stays constant** across runtime switches.
- **Quota Conservation**: Opt-in `auto_unassign_on_finish` calls `google.colab.runtime.unassign()` once training completes so Compute Units are never burned while idle.

### 2. Seamless Cross-Runtime Auto-Resume (`colab_guardian.checkpoint`, `colab_guardian.runtime`)
- **Zero-Loss Continuity**: Persists `epoch`, `global_step`, `dataloader_cursor`, model/optimizer/scheduler/scaler states, RNG states (Python/NumPy/PyTorch CPU+CUDA), and arbitrary `custom_data`.
- **Atomic SHA-256 Checkpointing & Corruption Rollback**: Writes to fast local SSD staging -> `fsync` -> computes SHA-256 -> atomic `.tmp` + `os.replace` to Google Drive / persistent storage (+ optional GCS/S3 mirror). If a disconnect corrupts the latest checkpoint mid-sync, `load_latest_valid()` automatically rolls back to the last verified slot.
- **Crash & Lease Detection**: Background `RuntimeHeartbeat` maintains `heartbeat.json` so a replacement runtime immediately detects an ungraceful prior crash and logs the full hardware handoff in `state.runtime_history`.
- **Graceful Shutdown Hooks**: Traps `SIGTERM`, `SIGINT`, and `atexit` to trigger emergency checkpoints before termination.

### 3. Anti-Restart Resource Guards (`colab_guardian.guards`)
- **VRAM Guard & OOM Auto-Recovery**: Configures `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, enables TensorFlow `set_memory_growth(True)`, scans for retained autograd tensor leaks, and provides `oom_safe_step()` + `DynamicBatchTuner` to halve `micro_batch_size` and double `grad_accum_steps` automatically on CUDA OOM—**without crashing or restarting the kernel**.
- **Cgroup-Aware System RAM Guard**: Reads actual Linux container cgroup limits (~12.7 GiB on free Colab), runs GC + glibc `malloc_trim(0)`, triggers emergency checkpoints at 86% RAM before the Linux OOM killer terminates the session (*"Your session crashed after using all available RAM"*), and includes `downcast_dataframe()`.
- **Disk & `/dev/shm` Guards**: Prevents `Errno 28: No space left on device` via safe cache cleanup and checkpoint rotation (`keep_last`, `keep_best`), and prevents PyTorch DataLoader `Bus error` via `/dev/shm`-aware `recommended_dataloader_kwargs()`.
- **Cell Output Throttling & UTF-8 Locale Fix**: Prevents Chrome *"Aw, Snap!"* DOM freezes with `ThrottledCellLogger`, and automatically patches Colab's `NotImplementedError: A UTF-8 locale is required. Got ANSI_X3.4-1968` (`colabtools#3409`).

### 4. Google Drive FUSE Resilience & Fast Re-Setup (`colab_guardian.storage`, `colab_guardian.env`)
- **Errno 107 / Errno 5 Auto-Remount**: Catches `OSError: [Errno 107] Transport endpoint is not connected` and retries `drive.mount(..., force_remount=True)` with exponential backoff.
- **Local SSD Staging**: Copies and extracts dataset archives (`.zip`/`.tar.gz`) and stages checkpoints/pickles onto `/content/.cg_work` SSD for 10x+ faster I/O and immunity to Drive pickle hangs (`colabtools#3136`).
- **Drive Wheelhouse Cache**: Caches `.whl` files in persistent storage for multi-second package reinstalls on fresh runtimes while pinning core Colab binaries (`numpy`, `torch`, `tensorflow`) against breaking pip conflicts.
- **Unified SecretVault & Alerts**: Resolves secrets via `google.colab.userdata` -> env vars -> `.env` with automatic log redaction, and sends Discord, Telegram, or generic Webhook alerts.

### 5. Compliant Browser Companion (`browser_companion/`)
- Includes both a **Tampermonkey/Violentmonkey Userscript** and a **Chrome Extension (Manifest V3)** with a floating live HUD, desktop + webhook alerts on disconnect / RAM crash / GPU quota limit / human verification (CAPTCHA), Chrome Memory Saver whitelist guidance, and 1-click Auto-Resume snippet copy.
- **Strictly Policy-Compliant**: Never bypasses CAPTCHAs or anti-bot mechanisms—immediately notifies the user to resolve human verification safely without risking account cooldowns or bans.

### 6. Live Community Issue Scraper (`colab_guardian.scraper`)
- Continuously fetches real issues from public APIs (GitHub `googlecolab/colabtools`, `googlecolab/colab-vscode`, StackOverflow `google-colaboratory`, and Reddit `r/GoogleColab` with graceful fallback), classifies them across 12 root-cause categories, and exports JSON + Markdown reports.

---

## Repository Structure

```text
colab-config/
├── assets/
│   └── banner.gif                         # Animated repository banner
├── pyproject.toml                         # Packaging & `colab-guardian` CLI entrypoint
├── README.md                              # Project overview & quickstart
├── LICENSE                                # MIT License
├── colab_guardian/                        # Zero-hard-dependency Python package
│   ├── config.py                          # Typed dataclass configuration
│   ├── cli.py                             # CLI: doctor, kernel, scrape, catalog, init-config
│   ├── kernel/                            # Hardware probe, .ipynb metadata fixer, KernelSelector
│   ├── guards/                            # VRAM, RAM, Disk, /dev/shm, Output & UTF-8 guards
│   ├── storage/                           # Drive Errno 107 auto-remount, SSD staging, GCS/S3 mirror
│   ├── checkpoint/                        # ProjectState, RNG capture/restore, AtomicCheckpointer
│   ├── runtime/                           # Heartbeat watchdog, CrossRuntimeContinuity, ColabGuardian
│   ├── env/                               # PathBridge (Web/VS Code/Kaggle/Local), Wheelhouse, SecretVault
│   ├── notify/                            # Discord, Telegram, Webhook & JSONL event logger
│   └── scraper/                           # 12-class taxonomy, public API scraper & report analyzer
├── browser_companion/                     # Tampermonkey userscript + Chrome Extension (Manifest V3)
├── notebooks/                             # Ready-to-run Google Colab `.ipynb` notebooks
├── examples/                              # PyTorch resilient training, ETL resume & kernel switch demos
├── scripts/                               # Live scraper runner, banner generator & Colab shell bootstrap
├── research/                              # 202 live-scraped community issues & Markdown analysis
├── docs/                                  # PRD, Netizen Problem Catalog, Architecture & VS Code/Chrome Guide
└── tests/                                 # 18 automated unit & integration tests
```

---

## Quick Installation

### Inside Google Colab (1-Line Install from GitHub)
```bash
!pip install -q "git+https://github.com/andikaprasetyaaa/colab-config.git"
```

### Local Development
```bash
git clone https://github.com/andikaprasetyaaa/colab-config.git
cd colab-config
pip install -e ".[monitoring,torch,dev]"
```

---

## Quickstart: Resilient Auto-Resume Training

```python
import torch
import torch.nn as nn
from colab_guardian import ColabGuardian

with ColabGuardian.quick_start(
    project_name="llm_finetune_v1",
    base_batch_size=32,
    save_every_steps=50,
    save_every_seconds=240.0,
) as guardian:
    model = nn.Linear(64, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Restores latest SHA-256 verified checkpoint & adapts to current GPU/CPU automatically
    state = guardian.resume_or_init(model=model, optimizer=optimizer)
    device = torch.device(guardian.plan.device_str)
    model.to(device)

    for step in range(state.global_step, 1000):
        def train_step(micro_bs: int, grad_accum: int) -> float:
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for _ in range(grad_accum):
                x = torch.randn(micro_bs, 64, device=device)
                loss = model(x).pow(2).mean() / grad_accum
                loss.backward()
                total_loss += float(loss.detach().item())
            optimizer.step()
            return total_loss

        # Automatically shrinks micro_bs & increases grad_accum on CUDA OOM without crashing!
        loss_val = guardian.oom_safe_step(train_step)
        state.global_step = step + 1
        state.dataloader_cursor = state.global_step
        guardian.step_tick(state, metric=loss_val)

    guardian.finish(state, metric=state.last_metric, unassign_runtime=False)
```

---

## CLI Reference (`colab-guardian`)

```bash
# 1. Full runtime health diagnostics (Hardware, CUDA, VRAM, cgroup RAM, Disk, /dev/shm, Drive, Deps)
python -m colab_guardian.cli doctor

# 2. Display all 12 cataloged community problem classes and their built-in solutions
python -m colab_guardian.cli catalog

# 3. Audit, switch, fallback, or repair `.ipynb` kernel/accelerator metadata
python -m colab_guardian.cli kernel audit notebooks/01_ColabGuardian_Quickstart_AutoResume.ipynb
python -m colab_guardian.cli kernel set my_notebook.ipynb --profile t4_standard
python -m colab_guardian.cli kernel fallback my_notebook.ipynb --from-profile a100_highram
python -m colab_guardian.cli kernel repair-vscode my_notebook.ipynb

# 4. Run live public community scraper (GitHub + StackOverflow + Reddit)
python -m colab_guardian.cli scrape
```

---

## Documentation

- **[Product Requirements Document (PRD)](docs/PRD.md)** — Full product specification, functional/non-functional requirements, personas, KPIs, and risk matrix.
- **[Community Problems & Engineered Solutions Catalog](docs/NETIZEN_PROBLEMS_AND_SOLUTIONS.md)** — Every real Colab complaint mapped 1-to-1 to implemented modules.
- **[Live Scraped Community Insights (202 Issues)](research/community_insights_summary.md)** — Empirical frequency rankings and issue links.
- **[System Architecture](docs/ARCHITECTURE.md)** — Flowcharts and sequence diagrams for cross-runtime continuity and OOM recovery.
- **[VS Code Colab, Chrome Memory Saver & Browser Companion Guide](docs/VSCODE_AND_CHROME_SETUP.md)** — Setup walkthrough for IDE and browser reliability.
