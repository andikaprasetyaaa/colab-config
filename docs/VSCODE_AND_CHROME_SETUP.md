# VS Code Colab Extension, Chrome Memory Saver & Browser Companion Guide

## 1. Prevent Chrome from Suspending Colab Tabs (Chrome Memory Saver)

One of the most frequent causes of dropped Colab WebSockets and broken live cell outputs is Chrome's **Memory Saver** discarding unfocused tabs.

**One-time setup:**
1. Open Chrome and navigate to `chrome://settings/performance`.
2. Under **Memory Saver**, click **Add** next to *"Always keep these sites active"*.
3. Enter `https://colab.research.google.com` and click **Add**.
4. Ensure third-party cookies are permitted for Google authentication domains (`accounts.google.com` / `googleusercontent.com`) to prevent *"Credential propagation was unsuccessful"* during `drive.mount()`.

---

## 2. Install the Compliant Browser Companion (HUD & Instant Alerts)

`ColabGuardian` ships two browser companion options under `browser_companion/`:

### Option A — Tampermonkey / Violentmonkey Userscript
1. Install **Tampermonkey** or **Violentmonkey** in Chrome, Edge, or Firefox.
2. Create a new userscript and paste the contents of [colab_guardian_companion.user.js](../browser_companion/colab_guardian_companion.user.js).
3. Open Google Colab — a sleek HUD appears in the bottom-right corner:
   - Monitors live runtime status, RAM crashes, GPU quota limits, disconnects, and human verification prompts (CAPTCHA).
   - Click **Alert Webhook** to add an optional Discord/Webhook URL for instant mobile/desktop alerts.
   - Click **Copy Resume Cell** to copy the 1-cell Auto-Resume bootstrap snippet.

### Option B — Chrome Extension (Manifest V3, Load Unpacked)
1. Open `chrome://extensions/` in Chrome or Edge.
2. Enable **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select `browser_companion/chrome_extension/`.

---

## 3. Troubleshooting the Official VS Code Google Colab Extension (`googlecolab/colab-vscode`)

### A. Stuck on `"Assigning server..."` or `"No backend with GPU available"`
Hardcoded `gpuType: "A100"` or conflicting `gpuClass` keys inside `.ipynb` metadata often stall server assignment. Repair the notebook with:
```bash
python -m colab_guardian.cli kernel repair-vscode path/to/notebook.ipynb
```
Then reload the notebook in VS Code and pick **Select Kernel -> Colab -> Auto Connect** or **New Colab Server**.

### B. Local Machine Paths vs. Remote `/content` Mismatches & Blocking Widgets
Never hardcode local OS paths or call blocking browser widgets (`files.upload()`) inside a remote VS Code kernel. Use `PathBridge`:
```python
from colab_guardian import ColabGuardian

guardian = ColabGuardian.quick_start("my_project")
print("Detected environment:", guardian.paths.env.kind)  # "colab_vscode" | "colab_web" | "local"
data_file = guardian.paths.resolve("dataset.parquet", persistent=True)
```

### C. Avoid Orphaned Remote Servers Burning Compute Units
When finished, remove unused servers via the VS Code Command Palette (**Colab: Remove Server**) or pass `unassign_runtime=True` to `guardian.finish(state, unassign_runtime=True)`.
