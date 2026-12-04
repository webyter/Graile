import { api } from "../api";
import { formatBytes, formatCount, formatWhen, useApi } from "../hooks";

export function OverviewPage() {
  const { data, error, loading, reload } = useApi(() => api.overview(), []);

  if (loading && !data) {
    return <p className="muted">reading the local database…</p>;
  }
  if (!data) {
    return <p className="error">{error ?? "no overview"}</p>;
  }

  return (
    <>
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2>This machine</h2>
          <button className="ghost" onClick={reload}>
            Refresh
          </button>
        </div>
        <div className="grid">
          <Stat label="training runs" value={formatCount(data.runs_total)} />
          <Stat label="datasets" value={formatCount(data.datasets.length)} />
          <Stat label="indexed documents" value={formatCount(data.knowledge.documents)} />
          <Stat label="passages" value={formatCount(data.knowledge.chunks)} />
          <Stat label="memories" value={formatCount(data.memories)} />
          <Stat label="conversations" value={formatCount(data.conversations)} />
        </div>
        {error ? <p className="error">{error}</p> : null}
      </div>

      <div className="panel">
        <h2>Runs</h2>
        {data.runs.length === 0 ? (
          <p className="muted">
            No run has written metrics yet. Start one with
            <code> graile train pretrain --config configs/smoke.yaml --dataset smoke </code>
            and this table fills with its real numbers.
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
                <th>updated</th>
              </tr>
            </thead>
            <tbody>
              {data.runs.map((run) => (
                <tr key={run.name}>
                  <td>{run.name}</td>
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
      </div>

      <div className="panel">
        <h2>Evaluations</h2>
        {data.evaluations.length === 0 ? (
          <p className="muted">
            No report yet. <code>graile evaluate --run mini --dataset …</code> writes one.
          </p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>report</th>
                <th>dataset</th>
                <th>step</th>
                <th>val loss</th>
                <th>when</th>
              </tr>
            </thead>
            <tbody>
              {data.evaluations.map((evaluation) => (
                <tr key={evaluation.name}>
                  <td>{evaluation.name}</td>
                  <td className="muted">
                    {evaluation.dataset ?? "—"}/{evaluation.split ?? "—"}
                  </td>
                  <td>{evaluation.step ?? "—"}</td>
                  <td>
                    {typeof evaluation.val_loss === "number"
                      ? evaluation.val_loss.toFixed(4)
                      : "—"}
                  </td>
                  <td className="muted">{formatWhen(evaluation.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="panel">
        <h2>Data</h2>
        {data.datasets.length === 0 ? (
          <p className="muted">No prepared dataset yet.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>dataset</th>
                <th>documents</th>
                <th>text</th>
                <th>splits</th>
              </tr>
            </thead>
            <tbody>
              {data.datasets.map((dataset) => (
                <tr key={dataset.name}>
                  <td>{dataset.name}</td>
                  <td>{formatCount(dataset.documents)}</td>
                  <td>{formatBytes(dataset.bytes)}</td>
                  <td className="muted">
                    {Object.entries(dataset.splits)
                      .map(([split, count]) => `${split} ${count}`)
                      .join(", ") || "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="panel">
        <h2>Hardware</h2>
        {data.hardware ? (
          <table>
            <tbody>
              {Object.entries(data.hardware).map(([key, value]) => (
                <tr key={key}>
                  <th>{key.replace(/_/g, " ")}</th>
                  <td className="muted">{describe(value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="muted">
            Nothing measured yet. <code>graile hardware detect</code> records what this
            machine is.
          </p>
        )}
      </div>
    </>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <div className="value">{value}</div>
      <div className="label">{label}</div>
    </div>
  );
}

function describe(value: unknown): string {
  if (value === null || value === undefined) {
    return "—";
  }
  if (Array.isArray(value)) {
    return value.join(", ") || "—";
  }
  if (typeof value === "object") {
    return JSON.stringify(value);
  }
  return String(value);
}
