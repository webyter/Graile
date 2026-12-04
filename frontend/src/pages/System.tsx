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
    return <p className="error">{system.error ?? "reading system state…"}</p>;
  }

  const info = system.data;
  return (
    <>
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2>This install</h2>
          <button className="ghost" onClick={() => system.reload()}>
            Refresh
          </button>
        </div>
        <table>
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

      <div className="panel">
        <h2>Database</h2>
        <p className="muted">
          {info.database.path} · {formatBytes(info.database.bytes)}
        </p>
        <table style={{ marginTop: 10 }}>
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
        <div className="row" style={{ marginTop: 12 }}>
          <button className="action" onClick={() => void backup()}>
            Back up now
          </button>
        </div>
        {notice ? <p className="muted">{notice}</p> : null}
        {problem ? <p className="error">{problem}</p> : null}
        <p className="muted" style={{ marginTop: 10 }}>
          A backup is <code>VACUUM INTO</code>: one consistent copy, safe to take
          while training writes.
        </p>
      </div>

      <div className="panel">
        <h2>Model in memory</h2>
        {info.model.loaded ? (
          <table>
            <tbody>
              <Row label="run" value={info.model.run} />
              <Row label="step" value={String(info.model.step)} />
              <Row label="checkpoint" value={info.model.checkpoint} />
            </tbody>
          </table>
        ) : (
          <p className="muted">
            No checkpoint is loaded. The first chat request loads one and keeps it
            in memory.
          </p>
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
