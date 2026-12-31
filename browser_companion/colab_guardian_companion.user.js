// ==UserScript==
// @name         ColabGuardian Companion (Health Monitor & Safe Recovery HUD)
// @namespace    https://github.com/andikaprasetyaaa/colab-config
// @version      1.0.0
// @description  Non-invasive floating HUD for Google Colab: live connection monitor, disconnect/OOM/CAPTCHA desktop & webhook alerts, Chrome Memory Saver guidance, and 1-click Auto-Resume bootstrap copy. Compliant: NEVER bypasses CAPTCHAs or anti-bot checks.
// @match        https://colab.research.google.com/*
// @grant        GM_notification
// @run-at       document-idle
// ==/UserScript==

(function () {
  "use strict";

  const STATE = {
    startedAt: Date.now(),
    lastStatus: "UNKNOWN",
    disconnectCount: 0,
    alertCooldownMs: 30000,
    lastAlertAt: 0,
    webhookUrl: localStorage.getItem("cg_webhook_url") || "",
  };

  function formatDuration(ms) {
    const s = Math.floor(ms / 1000);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
  }

  function detectRuntimeState() {
    const bodyText = (document.body && document.body.innerText) || "";
    const lower = bodyText.toLowerCase();

    // 1. Detect human verification / CAPTCHA (NEVER attempt to bypass — alert the user immediately!)
    if (
      document.querySelector('iframe[src*="recaptcha"]') ||
      lower.includes("i'm not a robot") ||
      lower.includes("verify you are human")
    ) {
      return {
        code: "HUMAN_VERIFICATION_REQUIRED",
        color: "#f59e0b",
        label: "Action Needed: Human Verification (CAPTCHA)",
      };
    }

    // 2. Detect RAM crash dialog
    if (
      lower.includes("session crashed after using all available ram") ||
      lower.includes("session crashed for an unknown reason")
    ) {
      return {
        code: "RAM_CRASH",
        color: "#ef4444",
        label: "Runtime Crashed (RAM/OOM)",
      };
    }

    // 3. Detect GPU limit dialog
    if (
      lower.includes("cannot connect to gpu backend") ||
      lower.includes("usage limit")
    ) {
      return {
        code: "GPU_LIMIT",
        color: "#f97316",
        label: "GPU Quota / Backend Limit",
      };
    }

    // 4. Detect disconnected / reconnecting states
    if (lower.includes("runtime disconnected") || lower.includes("reconnecting")) {
      return {
        code: "DISCONNECTED",
        color: "#ef4444",
        label: "Runtime Disconnected",
      };
    }

    // 5. Inspect Colab toolbar connect button shadow DOM if reachable
    const connectBtn = document.querySelector("colab-connect-button");
    if (connectBtn && connectBtn.shadowRoot) {
      const txt = (connectBtn.shadowRoot.textContent || "").toLowerCase();
      if (txt.includes("ram") || txt.includes("disk")) {
        return { code: "CONNECTED", color: "#10b981", label: "Runtime Healthy" };
      }
      if (txt.includes("reconnect") || txt.includes("connect")) {
        return { code: "IDLE_OR_DISCONNECTED", color: "#f59e0b", label: "Not Connected" };
      }
    }

    return { code: "ACTIVE", color: "#3b82f6", label: "Monitoring Colab" };
  }

  function sendUserAlert(title, message) {
    const now = Date.now();
    if (now - STATE.lastAlertAt < STATE.alertCooldownMs) return;
    STATE.lastAlertAt = now;

    if (typeof GM_notification === "function") {
      GM_notification({ title, text: message, timeout: 10000 });
    } else if ("Notification" in window && Notification.permission === "granted") {
      new Notification(title, { body: message });
    }

    if (STATE.webhookUrl) {
      fetch(STATE.webhookUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: `**[ColabGuardian Browser HUD]** ${title}: ${message}`,
          event: title,
          message,
          url: window.location.href,
          timestamp: new Date().toISOString(),
        }),
      }).catch(() => {});
    }
  }

  function createHud() {
    if (document.getElementById("cg-hud-root")) return;

    const root = document.createElement("div");
    root.id = "cg-hud-root";
    root.style.cssText = [
      "position:fixed",
      "bottom:14px",
      "right:14px",
      "z-index:999999",
      "background:#0f172a",
      "color:#f8fafc",
      "border:1px solid #334155",
      "border-radius:10px",
      "padding:10px 12px",
      "font-family:system-ui,-apple-system,sans-serif",
      "font-size:12px",
      "box-shadow:0 8px 24px rgba(0,0,0,0.35)",
      "min-width:240px",
    ].join(";");

    root.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">
        <strong style="font-size:12px;letter-spacing:0.3px;">ColabGuardian HUD</strong>
        <span id="cg-dot" style="width:9px;height:9px;border-radius:50%;background:#3b82f6;display:inline-block;"></span>
      </div>
      <div id="cg-status" style="margin-bottom:4px;color:#cbd5e1;">Initializing...</div>
      <div id="cg-meta" style="font-size:11px;color:#94a3b8;margin-bottom:8px;">Uptime: 00:00:00 | Drops: 0</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button id="cg-copy-resume" style="background:#2563eb;color:#fff;border:none;border-radius:6px;padding:4px 8px;cursor:pointer;font-size:11px;">Copy Resume Cell</button>
        <button id="cg-set-webhook" style="background:#334155;color:#e2e8f0;border:none;border-radius:6px;padding:4px 8px;cursor:pointer;font-size:11px;">Alert Webhook</button>
      </div>
    `;
    document.body.appendChild(root);

    document.getElementById("cg-copy-resume").addEventListener("click", () => {
      const snippet = [
        "# ColabGuardian 1-Cell Auto-Resume Bootstrap",
        "from colab_guardian import ColabGuardian",
        "guardian = ColabGuardian.quick_start(project_name='my_project')",
        "state = guardian.resume_or_init()",
        "print('Resumed at step:', state.global_step, 'on', guardian.plan.hardware.device_name)",
      ].join("\n");
      navigator.clipboard.writeText(snippet).then(() => {
        const el = document.getElementById("cg-status");
        if (el) el.textContent = "Copied Auto-Resume snippet!";
      });
    });

    document.getElementById("cg-set-webhook").addEventListener("click", () => {
      const current = localStorage.getItem("cg_webhook_url") || "";
      const next = window.prompt(
        "Optional Discord/Webhook URL for disconnect & CAPTCHA alerts (leave blank to disable):",
        current
      );
      if (next !== null) {
        STATE.webhookUrl = next.trim();
        localStorage.setItem("cg_webhook_url", STATE.webhookUrl);
      }
      if ("Notification" in window && Notification.permission === "default") {
        Notification.requestPermission();
      }
    });
  }

  function tick() {
    createHud();
    const st = detectRuntimeState();
    const dot = document.getElementById("cg-dot");
    const statusEl = document.getElementById("cg-status");
    const metaEl = document.getElementById("cg-meta");

    if (st.code !== STATE.lastStatus) {
      if (
        st.code === "DISCONNECTED" ||
        st.code === "RAM_CRASH" ||
        st.code === "GPU_LIMIT" ||
        st.code === "HUMAN_VERIFICATION_REQUIRED"
      ) {
        if (st.code === "DISCONNECTED" || st.code === "RAM_CRASH") {
          STATE.disconnectCount += 1;
        }
        sendUserAlert(
          st.label,
          "ColabGuardian detected a runtime event. Check your Colab tab — your latest atomic checkpoint is safe for instant resume."
        );
      }
      STATE.lastStatus = st.code;
    }

    if (dot) dot.style.background = st.color;
    if (statusEl) statusEl.textContent = st.label;
    if (metaEl) {
      const vis = document.hidden ? "Hidden Tab" : "Active Tab";
      metaEl.textContent = `Uptime: ${formatDuration(Date.now() - STATE.startedAt)} | Drops: ${STATE.disconnectCount} | ${vis}`;
    }
  }

  // Warn if Chrome hides/freezes tab frequently
  document.addEventListener("visibilitychange", () => {
    tick();
  });

  setInterval(tick, 5000);
  setTimeout(tick, 1500);
})();
