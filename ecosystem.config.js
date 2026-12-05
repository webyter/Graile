// PM2 process definitions.
//
// Two long-lived processes are possible: a training run and the local service.
// Training is restartable by construction: every checkpoint carries the full
// optimiser, scheduler and RNG state, so `graile train resume` continues
// exactly where it stopped. The service is only started when
// GRAILE_WITH_API=1, because it needs a password set first:
//
//   graile serve --set-password
//   GRAILE_WITH_API=1 npx pm2 start ecosystem.config.js
//
// Usage for training alone:
//   GRAILE_APP_NAME=mini GRAILE_CONFIG=configs/mini.yaml \
//   GRAILE_DATASET=tinystories-valid npx pm2 start ecosystem.config.js
const apps = [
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
];

if (process.env.GRAILE_WITH_API === "1") {
  apps.push({
    name: "graile-api",
    script: ".venv/bin/graile",
    interpreter: "none",
    args: ["serve", "--port", process.env.GRAILE_PORT || "8765"].join(" "),
    cwd: __dirname,
    autorestart: true,
    max_restarts: 10,
    restart_delay: 5000,
    kill_timeout: 10000,
    out_file: "logs/api-out.log",
    error_file: "logs/api-error.log",
    merge_logs: true,
    time: true,
    env: {
      GRAILE_LOG_LEVEL: process.env.GRAILE_LOG_LEVEL || "info",
      OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || "4",
      GRAILE_CHAT_BACKEND: process.env.GRAILE_CHAT_BACKEND || "graile",
      GRAILE_PRETRAINED_MODEL_ID: process.env.GRAILE_PRETRAINED_MODEL_ID || "",
      GRAILE_PRETRAINED_REVISION: process.env.GRAILE_PRETRAINED_REVISION || "",
    },
  });
}

const config = { apps };

module.exports = config;
