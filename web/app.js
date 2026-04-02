const el = (id) => document.getElementById(id);

const logBox = el("logBox");
const serverStatus = el("serverStatus");
const runStatus = el("runStatus");

function appendLines(lines) {
  for (const line of lines) {
    const div = document.createElement("div");
    div.textContent = line;
    logBox.appendChild(div);
  }
  logBox.scrollTop = logBox.scrollHeight;
}

function setText(node, text) {
  node.textContent = text;
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: opts.body instanceof FormData ? undefined : { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

// Live stream (SSE)
let es = null;
function startStream() {
  if (es) return;
  es = new EventSource("/api/logs/stream");
  es.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "hello") {
      setText(serverStatus, "online");
      return;
    }
    if (msg.type === "status") {
      if (!msg.running) setText(runStatus, msg.exitCode == null ? "idle" : `done (code ${msg.exitCode})`);
      else setText(runStatus, "running");
      if (Array.isArray(msg.tail) && msg.tail.length) appendLines(msg.tail);
    }
  };
  es.onerror = () => {
    setText(serverStatus, "offline");
    setText(runStatus, "unknown");
    es?.close();
    es = null;
    setTimeout(startStream, 1500);
  };
}

el("clearBtn").addEventListener("click", () => {
  logBox.innerHTML = "";
});

// Upload
el("uploadBtn").addEventListener("click", async () => {
  const file = el("datasetZip").files?.[0];
  const msg = el("uploadMsg");
  msg.textContent = "";
  if (!file) {
    msg.textContent = "Pick a .zip file first.";
    return;
  }
  const fd = new FormData();
  fd.append("datasetZip", file);
  fd.append("datasetDir", el("datasetDir").value.trim());
  try {
    el("uploadBtn").disabled = true;
    msg.textContent = "Uploading and extracting…";
    const res = await api("/api/upload", { method: "POST", body: fd });
    msg.textContent = `Done. Extracted to: ${res.extractedTo}`;
  } catch (e) {
    msg.textContent = `Upload failed: ${e.message}`;
  } finally {
    el("uploadBtn").disabled = false;
  }
});

// Run
el("runBtn").addEventListener("click", async () => {
  try {
    el("runBtn").disabled = true;
    const payload = {
      datasetDir: el("datasetDir").value.trim(),
      epochs: Number(el("epochs").value),
      batchSize: Number(el("batchSize").value),
      learningRate: Number(el("learningRate").value),
      weightDecay: Number(el("weightDecay").value),
      freezeBackbone: el("freezeBackbone").checked,
    };
    await api("/api/run", { method: "POST", body: JSON.stringify(payload) });
  } catch (e) {
    appendLines([`[UI] Run failed: ${e.message}`]);
  } finally {
    el("runBtn").disabled = false;
  }
});

// Stop
el("stopBtn").addEventListener("click", async () => {
  try {
    el("stopBtn").disabled = true;
    await api("/api/stop", { method: "POST", body: "{}" });
  } catch (e) {
    appendLines([`[UI] Stop failed: ${e.message}`]);
  } finally {
    el("stopBtn").disabled = false;
  }
});

startStream();

