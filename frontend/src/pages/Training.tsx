import { useEffect, useState } from "react";
import {
  api,
  type MetricRecord,
  type RunDetail,
  type RunSummary,
} from "../api";
import { Sparkline } from "../components/Sparkline";
import { formatBytes, formatCount, formatWhen, useApi } from "../hooks";

export function TrainingPage() {
  const runs = useApi<RunSummary[]>(() => api.runs(), []);
  const [selected, setSelected] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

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

  const records = metrics.data ?? [];
  const steps = records.filter(
    (record) => record.event === "step" && typeof record.loss === "number",
  );
  const evaluations = records.filter(
    (record) => record.event === "eval" && typeof record.val_loss === "number",
  );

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

  return (
    <>
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2>Runs</h2>
          <button
            className="ghost"
            onClick={() => {
              runs.reload();
              detail.reload();
              metrics.reload();
            }}
          >
            Refresh
          </button>
        </div>
        {runs.loading && !runs.data ? <p className="muted">reading runs…</p> : null}
        {runs.data && runs.data.length === 0 ? (
          <p className="muted">
            No run yet. <code>graile train pretrain --config configs/smoke.yaml --dataset smoke</code>
          </p>
        ) : (
          <table>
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
                  onClick={() => setSelected(run.name)}
                  style={{ cursor: "pointer" }}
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
        )}
        {runs.error ? <p className="error">{runs.error}</p> : null}
      </div>

      {selected ? (
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <h2>{selected}</h2>
            <div className="row">
              <button
                className="ghost"
                onClick={() => void control("pause")}
                disabled={detail.data?.status === "pausing"}
              >
                Pause
              </button>
              <button
                className="ghost"
                onClick={() => void control("stop")}
                disabled={detail.data?.status === "stopping"}
              >
                Stop
              </button>
            </div>
          </div>
          {notice ? <p className="muted">{notice}</p> : null}
          {problem ? <p className="error">{problem}</p> : null}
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
            <table>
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
          )}
          {detail.error ? <p className="error">{detail.error}</p> : null}
        </div>
      ) : null}

      <div className="panel">
        <h2>Recent records</h2>
        {records.length === 0 ? (
          <p className="muted">No metric recorded for this run yet.</p>
        ) : (
          <table>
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
        )}
      </div>
    </>
  );
}
