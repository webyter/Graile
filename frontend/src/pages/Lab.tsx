import { useState } from "react";
import { api, type EvaluationSummary, type IntelligenceRecord, type PresetRow } from "../api";
import { Sparkline } from "../components/Sparkline";
import { formatWhen, useApi } from "../hooks";

export function LabPage() {
  const presets = useApi<PresetRow[]>(() => api.presets(), []);
  const hardware = useApi(() => api.hardware(), []);
  const evaluations = useApi<EvaluationSummary[]>(() => api.evaluations(), []);
  const intelligence = useApi(() => api.intelligence(), []);
  const [report, setReport] = useState<Record<string, unknown> | null>(null);
  const [reportName, setReportName] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [checkProblem, setCheckProblem] = useState<string | null>(null);

  const history: IntelligenceRecord[] = intelligence.data?.history ?? [];
  const latest = intelligence.data?.latest ?? null;
  const previous = history.length >= 2 ? history[history.length - 2] : null;
  const delta = latest && previous ? latest.overall.accuracy - previous.overall.accuracy : null;

  const runCheck = async () => {
    setChecking(true);
    setCheckProblem(null);
    try {
      await api.runIntelligence();
      intelligence.reload();
    } catch (error) {
      setCheckProblem(error instanceof Error ? error.message : String(error));
    } finally {
      setChecking(false);
    }
  };

  const openReport = async (name: string) => {
    try {
      setReport(await api.evaluation(name));
      setReportName(name);
      setProblem(null);
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  return (
    <>
      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">INTELLIGENCE</span>
            <h2>Fixed-probe history</h2>
          </div>
          <button
            className="button button-quiet"
            onClick={() => void runCheck()}
            disabled={checking}
          >
            {checking ? "Checking…" : "Run check"}
          </button>
        </div>
        <p className="muted">
          Same fixed probes every time. Useful for comparing checkpoints, not as a general benchmark.
        </p>
        {latest ? (
          <>
            <div className="intelligence-score" style={{ marginTop: 14 }}>
              <span className="intelligence-label">LATEST OVERALL</span>
              <strong>{(latest.overall.accuracy * 100).toFixed(0)}%</strong>
              <span className="intelligence-detail">
                {latest.overall.correct} / {latest.overall.tasks} probes ·{" "}
                {latest.run ?? "active checkpoint"} · {formatWhen(latest.recorded_at)}
              </span>
              {delta !== null ? (
                <span className={`intelligence-delta ${delta >= 0 ? "up" : "down"}`}>
                  {delta >= 0 ? "▲" : "▼"} {Math.abs(delta * 100).toFixed(1)} pts since
                  previous check
                </span>
              ) : null}
            </div>
            <Sparkline
              values={history.map((record) => record.overall.accuracy)}
              label="overall accuracy"
            />
            <div className="table-scroll">
              <table className="data-table" style={{ marginTop: 10 }}>
                <thead>
                  <tr>
                    <th>when</th>
                    <th>run</th>
                    <th>overall</th>
                    {Object.keys(latest.sets).map((name) => (
                      <th key={name}>{name}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {[...history].reverse().map((record, index) => (
                    <tr key={`${record.recorded_at}-${index}`}>
                      <td className="table-muted">{formatWhen(record.recorded_at)}</td>
                      <td>{record.run ?? "—"}</td>
                      <td>
                        <strong>{(record.overall.accuracy * 100).toFixed(0)}%</strong>
                      </td>
                      {Object.keys(latest.sets).map((name) => (
                        <td key={name} className="table-muted">
                          {record.sets[name]
                            ? `${(record.sets[name].accuracy * 100).toFixed(0)}%`
                            : "—"}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="inline-empty">
            <div className="empty-icon">◎</div>
            <div>
              <strong>No check recorded yet</strong>
              <p>Run a check to score the active checkpoint on the fixed probes.</p>
            </div>
          </div>
        )}
        {checkProblem ? <p className="error">{checkProblem}</p> : null}
        {intelligence.error ? <p className="error">{intelligence.error}</p> : null}
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">PRESETS</span>
            <h2>Model size presets</h2>
          </div>
        </div>
        <p className="muted">Reference configurations. The small presets are the practical ones on a laptop.</p>
        <div className="table-scroll">
          <table className="data-table" style={{ marginTop: 10 }}>
            <thead>
              <tr>
                <th>preset</th>
                <th>parameters</th>
                <th>layers</th>
                <th>d model</th>
                <th>heads</th>
                <th>context</th>
                <th>vocab</th>
              </tr>
            </thead>
            <tbody>
              {(presets.data ?? []).map((preset) => (
                <tr key={preset.preset}>
                  <td>{preset.preset}</td>
                  <td>{preset.params}</td>
                  <td>{preset.layers}</td>
                  <td>{preset.d_model}</td>
                  <td>
                    {preset.heads}/{preset.kv_heads}
                  </td>
                  <td>{preset.context}</td>
                  <td>{preset.vocab}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {presets.error ? <p className="error">{presets.error}</p> : null}
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">HARDWARE</span>
            <h2>Measured hardware</h2>
          </div>
        </div>
        {hardware.data?.profile ? (
          <div className="table-scroll">
            <table className="data-table">
              <tbody>
                {Object.entries(hardware.data.profile).map(([key, value]) => (
                  <tr key={key}>
                    <th>{key.replace(/_/g, " ")}</th>
                    <td className="muted">{describe(value)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted">
            Nothing measured yet. <code>graile hardware detect</code> then
            <code> graile hardware benchmark</code> record real numbers.
          </p>
        )}
        <h3>Measured benchmarks</h3>
        {(hardware.data?.benchmarks ?? []).length === 0 ? (
          <p className="muted">No benchmark file yet.</p>
        ) : (
          <pre>{JSON.stringify(hardware.data?.benchmarks, null, 2)}</pre>
        )}
        {hardware.error ? <p className="error">{hardware.error}</p> : null}
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">EVALUATIONS</span>
            <h2>Evaluation reports</h2>
          </div>
        </div>
        {(evaluations.data ?? []).length === 0 ? (
          <p className="muted">
            No evaluation reports are available. Evaluate a trained run against a prepared dataset.
          </p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>report</th>
                  <th>model</th>
                  <th>step</th>
                  <th>val loss</th>
                  <th>perplexity</th>
                </tr>
              </thead>
              <tbody>
                {(evaluations.data ?? []).map((evaluation) => (
                  <tr
                    key={evaluation.name}
                    className={evaluation.name === reportName ? "selected" : undefined}
                    onClick={() => void openReport(evaluation.name)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        void openReport(evaluation.name);
                      }
                    }}
                    tabIndex={0}
                  >
                    <td>
                      {evaluation.name === reportName ? "▸ " : ""}
                      {evaluation.name}
                    </td>
                    <td className="muted">{evaluation.model ?? "—"}</td>
                    <td>{evaluation.step ?? "—"}</td>
                    <td>
                      {typeof evaluation.val_loss === "number"
                        ? evaluation.val_loss.toFixed(4)
                        : "—"}
                    </td>
                    <td>
                      {typeof evaluation.val_perplexity === "number"
                        ? evaluation.val_perplexity.toFixed(2)
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {problem ? <p className="error">{problem}</p> : null}
        {report ? <pre style={{ marginTop: 12 }}>{JSON.stringify(report, null, 2)}</pre> : null}
        {evaluations.error ? <p className="error">{evaluations.error}</p> : null}
      </div>
    </>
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
