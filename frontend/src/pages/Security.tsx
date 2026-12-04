import { useState } from "react";
import type { FormEvent } from "react";
import { api, type SecurityInfo } from "../api";
import { formatBytes, useApi } from "../hooks";

export function SecurityPage() {
  const security = useApi<SecurityInfo>(() => api.security(), []);
  const [current, setCurrent] = useState("");
  const [replacement, setReplacement] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  const change = async (event: FormEvent) => {
    event.preventDefault();
    try {
      await api.changePassword(current, replacement);
      setCurrent("");
      setReplacement("");
      setProblem(null);
      setNotice("password changed. Every session was invalidated; sign in again.");
    } catch (error) {
      setNotice(null);
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  if (!security.data) {
    return <p className="error">{security.error ?? "reading security state…"}</p>;
  }

  const info = security.data;
  return (
    <>
      <div className="panel">
        <h2>Access</h2>
        <table>
          <tbody>
            <Row label="bind" value={`${info.bind} (loopback only)`} />
            <Row label="password" value={info.password_set ? "set (Argon2id)" : "not set"} />
            <Row
              label="auth required"
              value={info.auth_required ? "yes" : "no (--no-auth)"}
            />
            <Row label="live sessions" value={String(info.sessions)} />
            <Row label="cookie" value={`HttpOnly, SameSite=${info.cookies.same_site}`} />
            <Row label="TLS" value={info.cookies.tls ? "yes" : "no (loopback http)"} />
            <Row label="CSRF" value={info.csrf} />
          </tbody>
        </table>
      </div>

      <div className="panel">
        <h2>Rate limits</h2>
        <table>
          <tbody>
            <Row
              label="sign in"
              value={`${info.login_limit.attempts} attempts per ${Math.round(
                info.login_limit.window_s / 60,
              )} minutes per client`}
            />
            <Row
              label="writes"
              value={`${info.write_limit.attempts} requests per ${info.write_limit.window_s}s`}
            />
          </tbody>
        </table>
      </div>

      <div className="panel">
        <h2>Change the password</h2>
        <form onSubmit={change}>
          <div className="row">
            <input
              type="password"
              placeholder="current password"
              value={current}
              onChange={(event) => setCurrent(event.target.value)}
            />
            <input
              type="password"
              placeholder="new password (10+ characters)"
              value={replacement}
              onChange={(event) => setReplacement(event.target.value)}
            />
          </div>
          <div className="row" style={{ marginTop: 10 }}>
            <button
              className="action"
              type="submit"
              disabled={!current || replacement.length < 10}
            >
              Change password
            </button>
          </div>
        </form>
        {notice ? <p className="muted">{notice}</p> : null}
        {problem ? <p className="error">{problem}</p> : null}
      </div>

      <div className="panel">
        <h2>Backups</h2>
        {info.backups.length === 0 ? (
          <p className="muted">
            No backup yet. The System page has a “Back up now” button, or run
            <code> graile backup</code>.
          </p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>file</th>
                <th>size</th>
              </tr>
            </thead>
            <tbody>
              {info.backups.map((backup) => (
                <tr key={backup.name}>
                  <td>{backup.name}</td>
                  <td className="muted">{formatBytes(backup.bytes)}</td>
                </tr>
              ))}
            </tbody>
          </table>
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
