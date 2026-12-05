import { useState } from "react";
import { api, type SystemInfo } from "../api";
import { formatBytes, formatCount, useApi } from "../hooks";

export function SystemPage() {
  const system = useApi<SystemInfo>(() => api.system(), []);
  const [notice, setNotice] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  const backup = async () => {
    try {
      const written = await api.backup();
      setNotice(`backup written: ${written.path} (${formatBytes(written.bytes)})`);
      setProblem(null);
      system.reload();
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  if (!system.data) {
    return <p className="error">{system.error ?? "Loading system state…"}</p>;
  }

  const info = system.data;
  return (
    <>
      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">RUNTIME</span>
            <h2>This install</h2>
          </div>
          <button className="button button-quiet" onClick={() => system.reload()}>
            Refresh
          </button>
        </div>
        <div className="table-scroll">
          <table className="data-table">
            <tbody>
              <Row label="Graile" value={info.version} />
              <Row label="Python" value={info.python} />
              <Row label="Torch" value={info.torch} />
              <Row label="threads" value={String(info.threads)} />
              <Row label="CUDA" value={info.cuda ? "available" : "not available"} />
              <Row label="MPS" value={info.mps ? "available" : "not available"} />
              <Row label="home" value={info.home} />
              <Row label="dashboard built" value={info.dashboard_built ? "yes" : "no"} />
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">STORAGE</span>
            <h2>Database</h2>
          </div>
          <button className="button button-primary" onClick={() => void backup()}>
            Back up now
          </button>
        </div>
        <p className="muted">
          {info.database.path} · {formatBytes(info.database.bytes)}
        </p>
        <div className="table-scroll">
          <table className="data-table" style={{ marginTop: 10 }}>
            <thead>
              <tr>
                <th>table</th>
                <th>rows</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(info.database.counts).map(([table, rows]) => (
                <tr key={table}>
                  <td>{table}</td>
                  <td>{formatCount(rows)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {notice ? <p className="notice success">{notice}</p> : null}
        {problem ? <p className="notice error">{problem}</p> : null}
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">MODEL</span>
            <h2>Loaded checkpoint</h2>
          </div>
        </div>
        {info.model.loaded ? (
          <div className="table-scroll">
            <table className="data-table">
              <tbody>
                <Row label="run" value={info.model.run} />
                <Row label="step" value={String(info.model.step)} />
                <Row label="checkpoint" value={info.model.checkpoint} />
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted">No checkpoint loaded. The first chat request loads one.</p>
        )}
      </div>
    </>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <tr>
      <th>{label}</th>
      <td className="muted">{value}</td>
    </tr>
  );
}
