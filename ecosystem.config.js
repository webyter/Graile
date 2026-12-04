// PM2 process definitions.
//
// Graile has no long-running HTTP service yet (the FastAPI layer and the React
// dashboard land in the next round), so the only long-lived process PM2 can
// supervise today is a training run. Training is restartable by construction:
// every checkpoint carries the full optimiser, scheduler and RNG state, so
// `graile train resume` continues exactly where it stopped.
//
// Usage:
//   GRAILE_APP_NAME=mini GRAILE_CONFIG=configs/mini.yaml \
//   GRAILE_DATASET=tinystories-valid npx pm2 start ecosystem.config.js
//
// When the API exists it will be added here as a second app with
// `script: ".venv/bin/uvicorn"` and `args: "graile.api.app:app"`.
const config = {
  apps: [
    {
      name: process.env.GRAILE_APP_NAME || "graile-train",
      script: ".venv/bin/graile",
      interpreter: "none",
      args: [
        "train",
        "pretrain",
        "--config",
        process.env.GRAILE_CONFIG || "configs/mini.yaml",
        "--dataset",
        process.env.GRAILE_DATASET || "tinystories-valid",
        "--run-name",
        process.env.GRAILE_APP_NAME || "mini",
      ].join(" "),
      cwd: __dirname,
      autorestart: false,
      max_restarts: 3,
      kill_timeout: 30000,
      out_file: "logs/pm2-out.log",
      error_file: "logs/pm2-error.log",
      merge_logs: true,
      time: true,
      env: {
        GRAILE_LOG_LEVEL: process.env.GRAILE_LOG_LEVEL || "info",
        OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || "4",
      },
    },
  ],
};

module.exports = config;
