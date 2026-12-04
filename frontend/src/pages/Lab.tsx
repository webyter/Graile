import { useState } from "react";
import { api, type EvaluationSummary, type PresetRow } from "../api";
import { useApi } from "../hooks";

export function LabPage() {
  const presets = useApi<PresetRow[]>(() => api.presets(), []);
  const hardware = useApi(() => api.hardware(), []);
  const evaluations = useApi<EvaluationSummary[]>(() => api.evaluations(), []);
  const [report, setReport] = useState<Record<string, unknown> | null>(null);
  const [reportName, setReportName] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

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
        <h2>Size presets</h2>
        <p className="muted">
          Configuration targets from <code>graile presets</code>. Only the small
          ones are trained on a laptop.
        </p>
        <table style={{ marginTop: 10 }}>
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
        {presets.error ? <p className="error">{presets.error}</p> : null}
      </div>

      <div className="panel">
        <h2>Hardware</h2>
        {hardware.data?.profile ? (
          <table>
            <tbody>
              {Object.entries(hardware.data.profile).map(([key, value]) => (
                <tr key={key}>
                  <th>{key.replace(/_/g, " ")}</th>
                  <td className="muted">{describe(value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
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
        <h2>Evaluation reports</h2>
        {(evaluations.data ?? []).length === 0 ? (
          <p className="muted">
            No report yet. <code>graile evaluate --run mini --dataset …</code>
          </p>
        ) : (
          <table>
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
                  onClick={() => void openReport(evaluation.name)}
                  style={{ cursor: "pointer" }}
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
