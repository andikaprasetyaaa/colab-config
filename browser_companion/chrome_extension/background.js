// ColabGuardian Manifest V3 background service worker for desktop alerts
chrome.runtime.onMessage.addListener((msg) => {
  if (msg && msg.type === "CG_ALERT") {
    chrome.notifications.create({
      type: "basic",
      iconUrl: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
      title: msg.title || "ColabGuardian Alert",
      message: msg.message || "A Google Colab runtime event requires your attention.",
      priority: 2,
    });
  }
});
