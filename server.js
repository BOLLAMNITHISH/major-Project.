const express = require("express");
const path = require("path");
const { spawn } = require("child_process");
const fs = require("fs");
const multer = require("multer");
const unzipper = require("unzipper");

const app = express();
app.use(express.json({ limit: "2mb" }));

const PROJECT_ROOT = __dirname;
const DATASET_DIR_DEFAULT = path.join(PROJECT_ROOT, "brain_tumor_mri_dataset");
const ARTIFACTS_PHASE4 = path.join(PROJECT_ROOT, "artifacts_phase4");
const ARTIFACTS_PHASE5 = path.join(PROJECT_ROOT, "artifacts_phase5");

// Serve UI + artifacts
app.use("/", express.static(path.join(PROJECT_ROOT, "web")));
app.use("/artifacts_phase4", express.static(ARTIFACTS_PHASE4));
app.use("/artifacts_phase5", express.static(ARTIFACTS_PHASE5));

// Upload (zip) -> extract into dataset dir
const upload = multer({ dest: path.join(PROJECT_ROOT, "_uploads") });
app.post("/api/upload", upload.single("datasetZip"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No file uploaded." });

    const targetDir = req.body?.datasetDir
      ? path.resolve(PROJECT_ROOT, req.body.datasetDir)
      : DATASET_DIR_DEFAULT;

    fs.mkdirSync(targetDir, { recursive: true });

    await fs
      .createReadStream(req.file.path)
      .pipe(unzipper.Extract({ path: targetDir }))
      .promise();

    fs.unlink(req.file.path, () => {});
    return res.json({ ok: true, extractedTo: targetDir });
  } catch (e) {
    return res.status(500).json({ error: String(e?.message || e) });
  }
});

// Single running job (simple + reliable)
let currentJob = null; // { proc, startedAt, lines: string[], exitCode, args }

function pushLine(line) {
  if (!currentJob) return;
  currentJob.lines.push(line);
  if (currentJob.lines.length > 5000) currentJob.lines.shift();
}

app.get("/api/status", (req, res) => {
  if (!currentJob) return res.json({ running: false });
  return res.json({
    running: currentJob.exitCode === null,
    startedAt: currentJob.startedAt,
    exitCode: currentJob.exitCode,
    args: currentJob.args,
    lastLines: currentJob.lines.slice(-50),
  });
});

app.post("/api/stop", (req, res) => {
  if (!currentJob || !currentJob.proc) return res.json({ ok: true, stopped: false });
  try {
    currentJob.proc.kill("SIGTERM");
    return res.json({ ok: true, stopped: true });
  } catch (e) {
    return res.status(500).json({ ok: false, error: String(e?.message || e) });
  }
});

app.get("/api/logs/stream", (req, res) => {
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders();

  const send = (msg) => res.write(`data: ${JSON.stringify(msg)}\n\n`);
  send({ type: "hello", ts: Date.now() });

  const interval = setInterval(() => {
    if (!currentJob) return send({ type: "status", running: false });
    send({
      type: "status",
      running: currentJob.exitCode === null,
      exitCode: currentJob.exitCode,
      tail: currentJob.lines.slice(-20),
    });
  }, 1000);

  req.on("close", () => clearInterval(interval));
});

app.post("/api/run", (req, res) => {
  if (currentJob && currentJob.exitCode === null) {
    return res.status(409).json({ error: "A run is already in progress." });
  }

  const datasetDir = req.body?.datasetDir || "brain_tumor_mri_dataset";
  const epochs = Number(req.body?.epochs ?? 20);
  const batchSize = Number(req.body?.batchSize ?? 16);
  const lr = Number(req.body?.learningRate ?? 1e-4);
  const wd = Number(req.body?.weightDecay ?? 1e-4);
  const freezeBackbone = Boolean(req.body?.freezeBackbone ?? false);

  const scriptPath = path.join(PROJECT_ROOT, "brain_tumor_pipeline.py");
  const args = [
    scriptPath,
    "--dataset_dir",
    datasetDir,
    "--epochs",
    String(epochs),
    "--batch_size",
    String(batchSize),
    "--learning_rate",
    String(lr),
    "--weight_decay",
    String(wd),
  ];
  if (freezeBackbone) args.push("--freeze_backbone");

  currentJob = {
    proc: null,
    startedAt: new Date().toISOString(),
    lines: [],
    exitCode: null,
    args: { datasetDir, epochs, batchSize, learningRate: lr, weightDecay: wd, freezeBackbone },
  };

  pushLine(`[UI] Starting pipeline: python ${args.map((a) => JSON.stringify(a)).join(" ")}`);

  const proc = spawn("python", args, {
    cwd: PROJECT_ROOT,
    env: process.env,
    windowsHide: true,
  });
  currentJob.proc = proc;

  proc.stdout.on("data", (buf) => pushLine(buf.toString("utf8").trimEnd()));
  proc.stderr.on("data", (buf) => pushLine(buf.toString("utf8").trimEnd()));

  proc.on("close", (code) => {
    pushLine(`[UI] Pipeline exited with code ${code}`);
    currentJob.exitCode = code;
  });

  return res.json({ ok: true, startedAt: currentJob.startedAt, args: currentJob.args });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`UI server running on http://localhost:${PORT}`);
  console.log(`Dataset default: ${DATASET_DIR_DEFAULT}`);
});

