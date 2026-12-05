import { useState } from "react";
import type { FormEvent } from "react";
import { api, type SecurityInfo } from "../api";
import { formatBytes, useApi } from "../hooks";

export function SecurityPage() {
  const security = useApi<SecurityInfo>(() => api.security(), []);
  const [current, setCurrent] = useState("");
  const [replacement, setReplacement] = useState("");
  const [confirm, setConfirm] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  const change = async (event: FormEvent) => {
    event.preventDefault();
    if (replacement !== confirm) {
      setNotice(null);
      setProblem("The new password and confirmation do not match.");
      return;
    }
    try {
      await api.changePassword(current, replacement);
      setCurrent("");
      setReplacement("");
      setConfirm("");
      setProblem(null);
      setNotice("Password changed. Every session was invalidated; sign in again.");
    } catch (error) {
      setNotice(null);
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  if (!security.data) {
    return <p className="error">{security.error ?? "Loading security state…"}</p>;
  }

  const info = security.data;
  return (
    <>
      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">ACCESS</span>
            <h2>Access</h2>
          </div>
        </div>
        <div className="table-scroll">
          <table className="data-table">
            <tbody>
              <Row
                label="bind"
                value={
                  info.bind === "127.0.0.1" || info.bind === "localhost" || info.bind === "::1"
                    ? `${info.bind} (loopback)`
                    : `${info.bind} (remote)`
                }
              />
              <Row label="password" value={info.password_set ? "set (Argon2id)" : "not set"} />
              <Row
                label="auth required"
                value={info.auth_required ? "yes" : "no (--no-auth)"}
              />
              <Row label="live sessions" value={String(info.sessions)} />
              <Row label="cookie" value={`HttpOnly, SameSite=${info.cookies.same_site}`} />
              <Row label="TLS" value={info.cookies.tls ? "enabled" : "disabled"} />
              <Row label="CSRF" value={info.csrf} />
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">LIMITS</span>
            <h2>Rate limits</h2>
          </div>
        </div>
        <div className="table-scroll">
          <table className="data-table">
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
      </div>

      <div className="panel">
        <h2>Change the password</h2>
        <p className="muted">Use at least 10 characters. Changing the password signs out every active session.</p>
        <form onSubmit={change}>
          <div className="form-row">
            <label className="field-label" htmlFor="current-password">CURRENT PASSWORD</label>
            <input
              id="current-password"
              type="password"
              autoComplete="current-password"
              aria-label="Current password"
              value={current}
              onChange={(event) => setCurrent(event.target.value)}
            />
          </div>
          <div className="form-row">
            <label className="field-label" htmlFor="new-password">NEW PASSWORD</label>
            <input
              id="new-password"
              type="password"
              autoComplete="new-password"
              aria-label="New password (at least 10 characters)"
              value={replacement}
              onChange={(event) => setReplacement(event.target.value)}
            />
          </div>
          <div className="form-row">
            <label className="field-label" htmlFor="confirm-password">CONFIRM NEW PASSWORD</label>
            <input
              id="confirm-password"
              type="password"
              autoComplete="new-password"
              aria-label="Confirm new password"
              value={confirm}
              onChange={(event) => setConfirm(event.target.value)}
            />
          </div>
          <div className="form-actions">
            <button
              className="button button-primary"
              type="submit"
              disabled={!current || replacement.length < 10 || confirm.length < 10}
            >
              Change password
            </button>
            <span className="field-hint">Minimum 10 characters.</span>
          </div>
        </form>
        {notice ? <p className="notice success">{notice}</p> : null}
        {problem ? <p className="notice error">{problem}</p> : null}
      </div>

      <div className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">BACKUPS</span>
            <h2>Backups</h2>
          </div>
        </div>
        {info.backups.length === 0 ? (
          <p className="muted">No backups yet. Use “Back up now” on the System page.</p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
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
          </div>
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
