import { useEffect, useState } from "react";
import {
  api,
  type MetricRecord,
  type RunDetail,
  type RunSummary,
} from "../api";
import { CopyButton } from "../components/CopyButton";
import { Sparkline } from "../components/Sparkline";
import { formatBytes, formatCount, formatWhen, useApi } from "../hooks";

export function TrainingPage() {
  const runs = useApi<RunSummary[]>(() => api.runs(), []);
  const feedback = useApi(() => api.feedbackStatus(), []);
  const [selected, setSelected] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [exportingFeedback, setExportingFeedback] = useState(false);
  const [feedbackNotice, setFeedbackNotice] = useState<string | null>(null);
  const [feedbackProblem, setFeedbackProblem] = useState<string | null>(null);

  useEffect(() => {
    if (!selected && runs.data && runs.data.length > 0) {
      setSelected(runs.data[0].name);
    }
  }, [runs.data, selected]);

  const detail = useApi<RunDetail | null>(
    () => (selected ? api.run(selected) : Promise.resolve(null)),
    [selected],
  );
  const metrics = useApi<MetricRecord[]>(
    () => (selected ? api.metrics(selected, 400) : Promise.resolve([])),
    [selected],
  );

  const selectedRun = (runs.data ?? []).find((run) => run.name === selected) ?? null;
  const live = selectedRun?.status === "running" || selectedRun?.status === "pausing" || selectedRun?.status === "stopping";

  useEffect(() => {
    if (!live) {
      return;
    }
    const id = window.setInterval(() => {
      runs.reload();
      detail.reload();
      metrics.reload();
    }, 10000);
    return () => window.clearInterval(id);
  }, [live, selected]);

  const records = metrics.data ?? [];
  const steps = records.filter(
    (record) => record.event === "step" && typeof record.loss === "number",
  );
  const evaluations = records.filter(
    (record) => record.event === "eval" && typeof record.val_loss === "number",
  );
  const startingCheckpoint = detail.data?.checkpoints.slice(-1)[0]?.path;
  const preferenceCommand =
    selected && startingCheckpoint
      ? `graile train preference --pairs datasets/processed/feedback-preferences.jsonl --checkpoint "${startingCheckpoint}" --steps 40 --run-name ${selected}-preferences`
      : null;

  const control = async (action: "pause" | "stop") => {
    if (!selected) {
      return;
    }
    try {
      const result = await api.control(selected, action);
      setNotice(
        `requested ${result.action} for ${result.run}; it applies at the next step boundary`,
      );
      setProblem(null);
      runs.reload();
      detail.reload();
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  const exportFeedback = async () => {
    setExportingFeedback(true);
    setFeedbackProblem(null);
    try {
      await api.downloadPreferences();
      setFeedbackNotice("Preference pairs downloaded as JSONL.");
    } catch (error) {
      setFeedbackProblem(error instanceof Error ? error.message : String(error));
    } finally {
      setExportingFeedback(false);
    }
  };

  return (
    <>
      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">RUNS</span>
            <h2>Training runs</h2>
          </div>
          <div className="row">
            {live ? <span className="badge running">live</span> : null}
            <button
              className="button button-quiet"
              onClick={() => {
                runs.reload();
                detail.reload();
                metrics.reload();
              }}
            >
              Refresh
            </button>
          </div>
        </div>
        {runs.loading && !runs.data ? <p className="muted">Loading runs…</p> : null}
        {runs.data && runs.data.length === 0 ? (
          <p className="muted">
            No runs yet. Start with <code>./train.sh --offline PATH</code> or{" "}
            <code>./train.sh --online SOURCE --confirm</code>.
          </p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>run</th>
                  <th>state</th>
                  <th>steps</th>
                  <th>tokens</th>
                  <th>best val loss</th>
                  <th>when</th>
                </tr>
              </thead>
              <tbody>
                {(runs.data ?? []).map((run) => (
                  <tr
                    key={run.name}
                    className={run.name === selected ? "selected" : undefined}
                    onClick={() => setSelected(run.name)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        setSelected(run.name);
                      }
                    }}
                    tabIndex={0}
                    aria-selected={run.name === selected}
                  >
                    <td>
                      {run.name === selected ? "▸ " : ""}
                      {run.name}
                    </td>
                    <td>
                      <span className={`badge ${run.status}`}>{run.status}</span>
                    </td>
                    <td>{formatCount(run.steps)}</td>
                    <td>{formatCount(run.tokens_seen)}</td>
                    <td>{run.best_val_loss === null ? "—" : run.best_val_loss.toFixed(4)}</td>
                    <td className="muted">{formatWhen(run.updated_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {runs.error ? <p className="error">{runs.error}</p> : null}
      </div>

      {selected ? (
        <div className="panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">SELECTED RUN</span>
              <h2>{selected}</h2>
            </div>
            <div className="row">
              <button
                className="button button-quiet"
                onClick={() => void control("pause")}
                disabled={detail.data?.status === "pausing" || detail.data?.status === "paused"}
                title="Pause at the next step boundary"
              >
                Pause
              </button>
              <button
                className="button button-quiet"
                onClick={() => void control("stop")}
                disabled={detail.data?.status === "stopping" || detail.data?.status === "stopped"}
                title="Stop at the next step boundary"
              >
                Stop
              </button>
            </div>
          </div>
          {notice ? <p className="notice info">{notice}</p> : null}
          {problem ? <p className="notice error">{problem}</p> : null}
          <div className="grid">
            <div className="stat">
              <div className="value">{formatCount(detail.data?.steps ?? 0)}</div>
              <div className="label">steps</div>
            </div>
            <div className="stat">
              <div className="value">{formatCount(detail.data?.tokens_seen ?? 0)}</div>
              <div className="label">tokens seen</div>
            </div>
            <div className="stat">
              <div className="value">
                {detail.data?.best_val_loss === null || detail.data?.best_val_loss === undefined
                  ? "—"
                  : detail.data.best_val_loss.toFixed(4)}
              </div>
              <div className="label">best val loss</div>
            </div>
            <div className="stat">
              <div className="value">{formatCount(detail.data?.checkpoints.length ?? 0)}</div>
              <div className="label">checkpoints</div>
            </div>
          </div>

          <h3>Training loss (last {steps.length} steps)</h3>
          <Sparkline
            values={steps.map((record) => Number(record.loss ?? 0))}
            label="loss"
          />

          <h3>Held-out loss</h3>
          <Sparkline
            values={evaluations.map((record) => Number(record.val_loss ?? 0))}
            label="val loss"
          />

          <h3>Checkpoints on disk</h3>
          {(detail.data?.checkpoints.length ?? 0) === 0 ? (
            <p className="muted">No checkpoint written yet.</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>name</th>
                    <th>step</th>
                    <th>tokens</th>
                    <th>val loss</th>
                    <th>size</th>
                    <th>sha256</th>
                  </tr>
                </thead>
                <tbody>
                  {(detail.data?.checkpoints ?? []).map((checkpoint) => (
                    <tr key={checkpoint.name}>
                      <td>{checkpoint.name}</td>
                      <td>{formatCount(checkpoint.step)}</td>
                      <td>{formatCount(checkpoint.tokens_seen)}</td>
                      <td>
                        {checkpoint.val_loss === null ? "—" : checkpoint.val_loss.toFixed(4)}
                      </td>
                      <td className="muted">{formatBytes(checkpoint.size_bytes)}</td>
                      <td className="muted">{checkpoint.sha256.slice(0, 12)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {detail.error ? <p className="error">{detail.error}</p> : null}
        </div>
      ) : null}

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">METRICS</span>
            <h2>Recent records</h2>
          </div>
        </div>
        {records.length === 0 ? (
          <p className="muted">No metrics yet for this run.</p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>event</th>
                  <th>step</th>
                  <th>loss</th>
                  <th>tokens/s</th>
                  <th>wall time</th>
                </tr>
              </thead>
              <tbody>
                {records
                  .slice(-20)
                  .reverse()
                  .map((record, index) => (
                    <tr key={`${record.event}-${record.wall_time}-${index}`}>
                      <td>{record.event}</td>
                      <td>{record.step ?? "—"}</td>
                      <td>
                        {typeof record.loss === "number" ? record.loss.toFixed(4) : "—"}
                      </td>
                      <td>
                        {typeof record.tokens_per_second === "number"
                          ? record.tokens_per_second.toFixed(1)
                          : "—"}
                      </td>
                      <td className="muted">{formatWhen(record.wall_time)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">FEEDBACK</span>
            <h2>Learn from ratings</h2>
          </div>
        </div>
        <p className="muted">
          Rate replies in Chat. Matching likes/unlikes become DPO pairs for an optional preference-tuning run.
        </p>
        <div className="row">
          <span className="muted">
            {formatCount(feedback.data?.likes ?? 0)} likes ·{" "}
            {formatCount(feedback.data?.unlikes ?? 0)} unlikes ·{" "}
            {formatCount(feedback.data?.pairs_ready ?? 0)} pairs ready
          </span>
          <button
            className="button button-primary"
            onClick={() => void exportFeedback()}
            disabled={exportingFeedback || !feedback.data?.pairs_ready}
          >
            {exportingFeedback ? "Exporting…" : "Download JSONL"}
          </button>
          <button className="button button-quiet" onClick={() => feedback.reload()}>
            Refresh
          </button>
        </div>
        {feedbackNotice ? <p className="notice success">{feedbackNotice}</p> : null}
        {feedbackProblem ? <p className="notice error">{feedbackProblem}</p> : null}
        {feedback.error ? <p className="notice error">{feedback.error}</p> : null}
        {preferenceCommand ? (
          <div className="command-block">
            <pre>{preferenceCommand}</pre>
            <div className="form-actions">
              <CopyButton text={preferenceCommand} label="Copy command" />
            </div>
          </div>
        ) : (
          <p className="muted" style={{ marginTop: 12 }}>Select a run with a checkpoint to generate a fine-tuning command.</p>
        )}
      </div>
    </>
  );
}
