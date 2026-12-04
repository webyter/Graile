import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";
import { api, setCsrfToken, type AuthSession } from "./api";
import { ChatPage } from "./pages/Chat";
import { DatasetsPage } from "./pages/Datasets";
import { LabPage } from "./pages/Lab";
import { OverviewPage } from "./pages/Overview";
import { SecurityPage } from "./pages/Security";
import { SystemPage } from "./pages/System";
import { TrainingPage } from "./pages/Training";

const PAGES = [
  "Overview",
  "Chat",
  "Training",
  "Datasets",
  "Lab",
  "System",
  "Security",
] as const;
type Page = (typeof PAGES)[number];

export function App() {
  const [session, setSession] = useState<AuthSession | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [checking, setChecking] = useState(true);
  const [page, setPage] = useState<Page>("Overview");

  const refreshSession = useCallback(async () => {
    try {
      const current = await api.session();
      setCsrfToken(current.csrf);
      setSession(current);
      setProblem(null);
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    void refreshSession();
  }, [refreshSession]);

  if (checking) {
    return (
      <div className="shell">
        <p className="muted">checking the local service…</p>
      </div>
    );
  }

  if (!session) {
    return (
      <div className="shell">
        <p className="error">{problem ?? "the service did not answer"}</p>
      </div>
    );
  }

  if (session.auth_required && !session.authenticated) {
    return <Login session={session} onSignedIn={refreshSession} />;
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <div className="brand">Graile</div>
          <div className="muted">a local model, your data, no network</div>
        </div>
        <div className="row">
          {session.auth_required ? (
            <button
              className="ghost"
              onClick={async () => {
                await api.logout();
                await refreshSession();
              }}
            >
              Sign out
            </button>
          ) : (
            <span className="badge">no password (--no-auth)</span>
          )}
        </div>
      </header>
      <nav className="tabs">
        {PAGES.map((name) => (
          <button
            key={name}
            className={name === page ? "active" : ""}
            onClick={() => setPage(name)}
          >
            {name}
          </button>
        ))}
      </nav>
      {page === "Overview" ? <OverviewPage /> : null}
      {page === "Chat" ? <ChatPage /> : null}
      {page === "Training" ? <TrainingPage /> : null}
      {page === "Datasets" ? <DatasetsPage /> : null}
      {page === "Lab" ? <LabPage /> : null}
      {page === "System" ? <SystemPage /> : null}
      {page === "Security" ? <SecurityPage /> : null}
    </div>
  );
}

function Login({
  session,
  onSignedIn,
}: {
  session: AuthSession;
  onSignedIn: () => Promise<void>;
}) {
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    try {
      await api.login(password);
      setPassword("");
      await onSignedIn();
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="shell">
      <div className="panel login">
        <h2>Graile</h2>
        {session.password_set ? (
          <form onSubmit={submit}>
            <p className="muted">Enter the service password set on this machine.</p>
            <input
              type="password"
              autoFocus
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="service password"
            />
            <div className="row" style={{ marginTop: 12 }}>
              <button className="action" type="submit" disabled={busy || !password}>
                {busy ? "checking…" : "Unlock"}
              </button>
            </div>
            {error ? <p className="error">{error}</p> : null}
          </form>
        ) : (
          <p className="muted">
            No service password is set yet. Run
            <code> graile serve --set-password </code>
            in a terminal on this machine, then reload this page.
          </p>
        )}
      </div>
    </div>
  );
}
