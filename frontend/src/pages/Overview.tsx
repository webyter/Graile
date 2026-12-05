import { useState } from "react";
import { api, type Overview } from "../api";
import { Sparkline } from "../components/Sparkline";
import { formatBytes, formatCount, formatWhen, useApi } from "../hooks";

type OverviewPageProps = {
  onNavigate: (page: "Chat" | "Training" | "Datasets" | "Lab") => void;
};

export function OverviewPage({ onNavigate }: OverviewPageProps) {
  const { data, error, loading, reload } = useApi(() => api.overview(), []);
  const intelligence = useApi(() => api.intelligence(), []);
  const [checking, setChecking] = useState(false);
  const [checkProblem, setCheckProblem] = useState<string | null>(null);

  if (loading && !data) {
    return (
      <div className="empty-panel">
        <span className="loading-spinner" />
        <p>Loading your workspace…</p>
      </div>
    );
  }
  if (!data) {
    return (
      <div className="empty-panel empty-error">
        <span className="empty-icon">!</span>
        <h2>Couldn’t load the overview</h2>
        <p>{error ?? "The service did not return workspace data."}</p>
        <button className="button button-secondary" onClick={reload}>
          Try again
        </button>
      </div>
    );
  }

  const latestRun = data.runs[0];
  const hardware = data.hardware;
  const cpu = hardwareValue(hardware, "cpu_model");
  const ram = hardwareValue(hardware, "ram_total_gb");
  const gpuList = hardwareValue(hardware, "gpus");
  const gpu = Array.isArray(gpuList) && gpuList.length > 0 ? gpuList.join(", ") : "CPU";
  const history = intelligence.data?.history ?? [];
  const latest = intelligence.data?.latest ?? data.intelligence;
  const previous = history.length >= 2 ? history[history.length - 2] : null;
  const delta =
    latest && previous ? latest.overall.accuracy - previous.overall.accuracy : null;

  const steps = [
    {
      label: "Prepare a dataset",
      detail: "Turn local text into training and validation shards.",
      done: data.datasets.length > 0,
      page: "Datasets" as const,
    },
    {
      label: "Train a checkpoint",
      detail: "Run pretraining on this machine and save checkpoints.",
      done: data.runs_total > 0,
      page: "Training" as const,
    },
    {
      label: "Index local knowledge",
      detail: "Add notes or documents so chat can retrieve passages.",
      done: data.knowledge.documents > 0,
      page: "Datasets" as const,
    },
    {
      label: "Start a conversation",
      detail: "Open chat and talk to your active checkpoint.",
      done: data.conversations > 0,
      page: "Chat" as const,
    },
  ];
  const completed = steps.filter((step) => step.done).length;

  const runCheck = async () => {
    setChecking(true);
    setCheckProblem(null);
    try {
      await api.runIntelligence();
      intelligence.reload();
      reload();
    } catch (problem) {
      setCheckProblem(problem instanceof Error ? problem.message : String(problem));
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="overview-stack">
      <section className="welcome-panel welcome-panel-simple">
        <div className="welcome-copy">
          <div className="welcome-kicker">
            <span className="status-dot" />
            LOCAL WORKSPACE
          </div>
          <h2>Graile</h2>
          <p>Train, evaluate, and chat with your model on this machine.</p>
          <div className="welcome-actions">
            <button className="button button-lime" onClick={() => onNavigate("Chat")}>
              Open chat
            </button>
            <button
              className="button button-outline-light"
              onClick={() => onNavigate("Training")}
            >
              View runs
            </button>
          </div>
        </div>

        <div className="welcome-model">
          <div className="model-card-label">
            <span className="status-dot" />
            ACTIVE MODEL
          </div>
          <strong>{latestRun?.name ?? "No model trained yet"}</strong>
          <div className="model-card-meta">
            {latestRun ? (
              <>
                <span className={`badge ${latestRun.status}`}>{latestRun.status}</span>
                <span>{formatCount(latestRun.steps)} steps</span>
              </>
            ) : (
              <span>Train a model to start chatting</span>
            )}
          </div>
        </div>
      </section>

      <section className="metric-grid" aria-label="Workspace statistics">
        <MetricCard
          label="Runs"
          value={formatCount(data.runs_total)}
          detail={latestRun ? `Latest: ${latestRun.status}` : "No runs yet"}
        />
        <MetricCard
          label="Datasets"
          value={formatCount(data.datasets.length)}
          detail={`${formatBytes(data.datasets.reduce((sum, item) => sum + item.bytes, 0))} prepared`}
        />
        <MetricCard
          label="Knowledge"
          value={formatCount(data.knowledge.documents)}
          detail={`${formatCount(data.knowledge.chunks)} passages`}
        />
        <MetricCard
          label="Chats"
          value={formatCount(data.conversations)}
          detail={`${formatCount(data.memories)} memories`}
        />
      </section>

      {completed < steps.length ? (
        <section className="panel quick-start-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">GET STARTED</span>
              <h2>Next steps</h2>
            </div>
            <span className="badge">
              {completed}/{steps.length}
            </span>
          </div>
          <div className="quick-steps">
            {steps.map((step, index) => (
              <button
                type="button"
                key={step.label}
                className={`quick-step ${step.done ? "done" : ""}`}
                onClick={() => onNavigate(step.page)}
              >
                <span className="quick-step-index" aria-hidden="true">
                  {step.done ? "✓" : index + 1}
                </span>
                <span className="quick-step-copy">
                  <strong>{step.label}</strong>
                  <span>{step.detail}</span>
                </span>
              </button>
            ))}
          </div>
        </section>
      ) : null}

      <section className="panel intelligence-panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">INTELLIGENCE</span>
            <h2>Fixed-probe score</h2>
          </div>
          <button
            className="button button-quiet"
            onClick={() => void runCheck()}
            disabled={checking}
          >
            {checking ? "Checking…" : "Run check"}
          </button>
        </div>
        {latest ? (
          <div className="intelligence-grid">
            <div className="intelligence-score">
              <span className="intelligence-label">OVERALL</span>
              <strong>{(latest.overall.accuracy * 100).toFixed(0)}%</strong>
              <span className="intelligence-detail">
                {latest.overall.correct}/{latest.overall.tasks} correct
              </span>
              {delta !== null ? (
                <span className={`intelligence-delta ${delta >= 0 ? "up" : "down"}`}>
                  {delta >= 0 ? "▲" : "▼"} {Math.abs(delta * 100).toFixed(1)} pts
                </span>
              ) : null}
              <span className="intelligence-model">
                {latest.run ?? "active checkpoint"} · {formatWhen(latest.recorded_at)}
              </span>
            </div>
            <div className="intelligence-sets">
              {Object.entries(latest.sets).map(([name, set]) => (
                <div className="intelligence-set" key={name}>
                  <div className="intelligence-set-top">
                    <span>{name}</span>
                    <strong>
                      {set.correct}/{set.tasks}
                    </strong>
                  </div>
                  <div className="meter" aria-hidden="true">
                    <span style={{ width: `${set.accuracy * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
            <div className="intelligence-trend">
              <Sparkline
                values={history.map((record) => record.overall.accuracy)}
                label="overall"
              />
            </div>
          </div>
        ) : (
          <div className="inline-empty">
            <div className="empty-icon">◎</div>
            <div>
              <strong>No intelligence check yet</strong>
              <p>Run the fixed probes to score the active checkpoint.</p>
            </div>
          </div>
        )}
        {checkProblem ? <p className="error">{checkProblem}</p> : null}
        {intelligence.error ? <p className="error">{intelligence.error}</p> : null}
      </section>

      <div className="overview-grid">
        <section className="panel data-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">RUNS</span>
              <h2>Recent training</h2>
            </div>
            <button className="button button-quiet" onClick={reload}>
              Refresh
            </button>
          </div>

          {data.runs.length === 0 ? (
            <div className="inline-empty">
              <div className="empty-icon">↗</div>
              <div>
                <strong>No runs yet</strong>
                <p>Start training from the command line, then track progress here.</p>
              </div>
            </div>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Status</th>
                    <th>Steps</th>
                    <th>Best val loss</th>
                    <th>Updated</th>
                  </tr>
                </thead>
                <tbody>
                  {data.runs.slice(0, 5).map((run) => (
                    <tr key={run.name}>
                      <td>
                        <strong>{run.name}</strong>
                      </td>
                      <td>
                        <span className={`badge ${run.status}`}>{run.status}</span>
                      </td>
                      <td>{formatCount(run.steps)}</td>
                      <td>
                        {run.best_val_loss === null ? "—" : run.best_val_loss.toFixed(4)}
                      </td>
                      <td className="table-muted">{formatWhen(run.updated_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {error ? <p className="error">{error}</p> : null}
          <button className="text-link" onClick={() => onNavigate("Training")}>
            View all runs <span aria-hidden="true">→</span>
          </button>
        </section>

        <section className="panel runtime-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">MACHINE</span>
              <h2>Runtime</h2>
            </div>
          </div>
          <div className="runtime-feature">
            <div className="runtime-icon">
              <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="5" y="5" width="14" height="14" rx="2" />
                <path d="M9 9h6v6H9zM9 1v4m6-4v4M9 19v4m6-4v4M1 9h4m-4 6h4m14-6h4m-4 6h4" />
              </svg>
            </div>
            <div>
              <span>PROCESSOR</span>
              <strong>{cpu}</strong>
            </div>
          </div>
          <div className="runtime-specs">
            <div>
              <span>MEMORY</span>
              <strong>{ram === "—" ? "—" : `${ram} GB`}</strong>
            </div>
            <div>
              <span>ACCELERATOR</span>
              <strong>{gpu}</strong>
            </div>
            <div>
              <span>DATASETS</span>
              <strong>{formatCount(data.datasets.length)}</strong>
            </div>
          </div>
          <div className="runtime-note">
            <span className="status-dot" />
            Everything runs locally
          </div>
        </section>
      </div>
    </div>
  );
}

function MetricCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <article className="metric-card">
      <div className="metric-topline">
        <span>{label}</span>
      </div>
      <strong className="metric-value">{value}</strong>
      <span className="metric-detail">{detail}</span>
    </article>
  );
}

function hardwareValue(hardware: Overview["hardware"], key: string): string | string[] {
  const value = hardware?.[key];
  if (Array.isArray(value)) {
    return value.map(String);
  }
  if (typeof value === "number") {
    return value.toLocaleString(undefined, { maximumFractionDigits: 1 });
  }
  return typeof value === "string" && value ? value : "—";
}
