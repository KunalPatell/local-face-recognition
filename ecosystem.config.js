const runner = process.env.PYTHON_BIN || process.env.UV_BIN || "uv";
const pythonArgs = (args) =>
  process.env.PYTHON_BIN
    ? args
    : ["run", "--with-requirements", "requirements.txt", "python", ...args];

// Cap BLAS/OpenMP thread pools so InsightFace (onnxruntime) and YOLO (torch)
// don't each grab every core and peg the CPU. Set before Python starts, which
// is the most reliable point. Keep this in sync with MAX_INFERENCE_THREADS in
// config.py (raise for beefier servers, e.g. half the physical cores).
const INFERENCE_THREADS = process.env.INFERENCE_THREADS || "2";

const env = {
  FLASK_ENV: "production",
  PYTHONPATH: __dirname,
  PYTHONUNBUFFERED: "1",
  OMP_NUM_THREADS: INFERENCE_THREADS,
  OPENBLAS_NUM_THREADS: INFERENCE_THREADS,
  MKL_NUM_THREADS: INFERENCE_THREADS,
  NUMEXPR_NUM_THREADS: INFERENCE_THREADS,
  VECLIB_MAXIMUM_THREADS: INFERENCE_THREADS,
};

module.exports = {
  apps: [
    {
      name: "local-face-stream",
      cwd: __dirname,
      script: runner,
      args: pythonArgs(["-m", "src.flask_stream", "901"]),
      interpreter: "none",
      exec_mode: "fork",
      instances: 1,
      autorestart: true,
      watch: false,
      restart_delay: 5000,
      max_memory_restart: "1500M",
      time: true,
      env,
    },
    {
      name: "attendance-dashboard",
      cwd: __dirname,
      script: runner,
      args: pythonArgs(["dashboard.py"]),
      interpreter: "none",
      exec_mode: "fork",
      instances: 1,
      autorestart: true,
      watch: false,
      restart_delay: 5000,
      max_memory_restart: "512M",
      time: true,
      env,
    },
  ],
};
