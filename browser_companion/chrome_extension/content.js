// ColabGuardian Chrome Extension Content Script (Compliant Observability & Recovery HUD)
(function () {
  "use strict";

  let lastState = "INIT";

  function inspectPage() {
    const text = ((document.body && document.body.innerText) || "").toLowerCase();
    if (
      document.querySelector('iframe[src*="recaptcha"]') ||
      text.includes("verify you are human") ||
      text.includes("i'm not a robot")
    ) {
      return { code: "HUMAN_VERIFICATION", title: "Colab Needs Human Verification", critical: true };
    }
    if (text.includes("session crashed after using all available ram")) {
      return { code: "RAM_CRASH", title: "Colab Session Crashed (RAM Full)", critical: true };
    }
    if (text.includes("cannot connect to gpu backend") || text.includes("usage limit")) {
      return { code: "GPU_LIMIT", title: "Colab GPU Quota / Capacity Limit", critical: true };
    }
    if (text.includes("runtime disconnected")) {
      return { code: "DISCONNECTED", title: "Colab Runtime Disconnected", critical: true };
    }
    return { code: "HEALTHY", title: "Colab Active", critical: false };
  }

  function poll() {
    const current = inspectPage();
    if (current.code !== lastState) {
      lastState = current.code;
      chrome.storage.local.set({
        cg_last_status: current.code,
        cg_last_title: current.title,
        cg_updated_at: new Date().toISOString(),
      });
      if (current.critical) {
        chrome.runtime.sendMessage({
          type: "CG_ALERT",
          title: current.title,
          message: "Open your Colab tab to inspect or reconnect. ColabGuardian checkpoints allow instant resume.",
        });
      }
    }
  }

  setInterval(poll, 5000);
  setTimeout(poll, 1500);
})();
