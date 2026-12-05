import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";
import { api, setCsrfToken, type AuthSession } from "./api";
import { BrandMark } from "./components/BrandMark";
import { ChatPage } from "./pages/Chat";
import { DatasetsPage } from "./pages/Datasets";
import { LabPage } from "./pages/Lab";
import { OverviewPage } from "./pages/Overview";
import { SecurityPage } from "./pages/Security";
import { SystemPage } from "./pages/System";
import { TrainingPage } from "./pages/Training";

const NAVIGATION = [
  {
    label: "Workspace",
    pages: ["Overview", "Chat", "Training", "Datasets", "Lab"],
  },
  { label: "Environment", pages: ["System", "Security"] },
] as const;

type Page = (typeof NAVIGATION)[number]["pages"][number];

const ALL_PAGES: Page[] = NAVIGATION.flatMap((group) => [...group.pages]);

function pageFromHash(): Page {
  const requested = window.location.hash.replace(/^#/, "").toLowerCase();
  return ALL_PAGES.find((name) => name.toLowerCase() === requested) ?? "Overview";
}

type Theme = "light" | "dark";

function initialTheme(): Theme {
  try {
    const stored = window.localStorage.getItem("graile-theme");
    if (stored === "light" || stored === "dark") {
      return stored;
    }
  } catch {
    // Storage can be unavailable in hardened browser modes; fall back to the OS.
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

const PAGE_COPY: Record<Page, { title: string; description: string }> = {
  Overview: {
    title: "Overview",
    description: "Your local model, data, and recent activity.",
  },
  Chat: {
    title: "Chat",
    description: "Talk to a checkpoint running on this machine.",
  },
  Training: {
    title: "Training",
    description: "Runs, metrics, checkpoints, and feedback.",
  },
  Datasets: {
    title: "Datasets",
    description: "Prepared training data and your retrieval index.",
  },
  Lab: {
    title: "Lab",
    description: "Presets, hardware, and evaluation reports.",
  },
  System: {
    title: "System",
    description: "Runtime, storage, and backups.",
  },
  Security: {
    title: "Security",
    description: "Password, sessions, and access settings.",
  },
};

const ICONS: Record<Page, React.ReactNode> = {
  Overview: (
    <>
      <rect x="3.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="3.5" y="13.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="13.5" width="7" height="7" rx="1.5" />
    </>
  ),
  Chat: (
    <path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5H6l-3 2 1-4.1A7.5 7.5 0 1 1 20 11.5Z" />
  ),
  Training: (
    <>
      <path d="M4 19V5" />
      <path d="M4 19h17" />
      <path d="m7 15 4-4 3 2 5-6" />
      <path d="M16 7h3v3" />
    </>
  ),
  Datasets: (
    <>
      <path d="M4 6.5 12 3l8 3.5-8 3.5L4 6.5Z" />
      <path d="m4 12 8 3.5 8-3.5" />
      <path d="m4 17.5 8 3.5 8-3.5" />
    </>
  ),
  Lab: (
    <>
      <path d="M9 3h6" />
      <path d="M10 3v6l-5.5 9.2A2 2 0 0 0 6.2 21h11.6a2 2 0 0 0 1.7-2.8L14 9V3" />
      <path d="M8 15h8" />
    </>
  ),
  System: (
    <>
      <path d="M4 7h9" />
      <path d="M17 7h3" />
      <path d="M4 17h3" />
      <path d="M11 17h9" />
      <circle cx="15" cy="7" r="2" />
      <circle cx="9" cy="17" r="2" />
    </>
  ),
  Security: (
    <path d="M12 3 20 6v5c0 5.2-3.4 8.6-8 10-4.6-1.4-8-4.8-8-10V6l8-3Z" />
  ),
};

export function App() {
  const [session, setSession] = useState<AuthSession | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [checking, setChecking] = useState(true);
  const [page, setPage] = useState<Page>(pageFromHash);
  const [theme, setTheme] = useState<Theme>(initialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem("graile-theme", theme);
    } catch {
      // The theme still applies for this session without persistence.
    }
  }, [theme]);

  useEffect(() => {
    document.title = `${page} · Graile`;
    if (window.location.hash !== `#${page.toLowerCase()}`) {
      window.location.hash = page.toLowerCase();
    }
  }, [page]);

  useEffect(() => {
    const onHashChange = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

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
      <div className="loading-screen">
        <BrandMark className="loading-mark" />
        <span>Connecting to your workspace</span>
      </div>
    );
  }

  if (!session) {
    return (
      <div className="connection-screen">
        <div className="connection-card">
          <BrandMark />
          <span className="eyebrow">GRAILE / CONNECTION</span>
          <h1>Workspace unavailable</h1>
          <p>{problem ?? "The local service did not answer."}</p>
          <button className="button button-primary" onClick={() => void refreshSession()}>
            Try again
          </button>
        </div>
      </div>
    );
  }

  if (session.auth_required && !session.authenticated) {
    return <Login session={session} onSignedIn={refreshSession} />;
  }

  const secure = window.location.protocol === "https:";

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <aside className="sidebar">
        <div className="brand-lockup">
          <BrandMark />
          <div className="brand-copy">
            <strong>graile</strong>
            <span>LOCAL MODEL STUDIO</span>
          </div>
        </div>

        <div className="sidebar-label">NAVIGATION</div>
        <nav className="side-nav" aria-label="Main navigation">
          {NAVIGATION.map((group) => (
            <div className="nav-group" key={group.label}>
              <span className="nav-group-label">{group.label}</span>
              {group.pages.map((name) => (
                <button
                  type="button"
                  key={name}
                  className={`nav-item ${name === page ? "selected" : ""}`}
                  onClick={() => setPage(name)}
                  aria-current={name === page ? "page" : undefined}
                  title={name}
                >
                  <NavIcon page={name} />
                  <span>{name}</span>
                  {name === page ? <span className="nav-indicator" /> : null}
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="runtime-card">
            <span className="status-dot" />
            <div>
              <strong>Engine online</strong>
              <span>Private workspace</span>
            </div>
            <span className="runtime-pulse" />
          </div>
          <div className="profile-row">
            <div className="profile-avatar">G</div>
            <div className="profile-copy">
              <strong>Local operator</strong>
              <span>{secure ? "Encrypted connection" : "Local connection"}</span>
            </div>
            {session.auth_required ? (
              <button
                type="button"
                className="icon-button signout-button"
                aria-label="Sign out"
                title="Sign out"
                onClick={async () => {
                  await api.logout();
                  await refreshSession();
                }}
              >
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M10 17l5-5-5-5" />
                  <path d="M15 12H3" />
                  <path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6" />
                </svg>
              </button>
            ) : null}
          </div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>Graile</span>
            <span className="breadcrumb-divider">/</span>
            <strong>{page}</strong>
          </div>
          <div className="topbar-actions">
            <button
              type="button"
              className="top-signout theme-toggle"
              aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            >
              {theme === "dark" ? (
                <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <circle cx="12" cy="12" r="4.2" />
                  <path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.2 5.2l1.6 1.6M17.2 17.2l1.6 1.6M18.8 5.2l-1.6 1.6M6.8 17.2l-1.6 1.6" />
                </svg>
              ) : (
                <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path d="M20.2 14.2A8.4 8.4 0 0 1 9.8 3.8 8.5 8.5 0 1 0 20.2 14.2Z" />
                </svg>
              )}
            </button>
            <span className="connection-pill">
              <span className="status-dot" />
              {secure ? "SECURE SESSION" : "LOCAL SESSION"}
            </span>
            {session.auth_required ? (
              <button
                type="button"
                className="top-signout"
                onClick={async () => {
                  await api.logout();
                  await refreshSession();
                }}
              >
                <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path d="M10 17l5-5-5-5" />
                  <path d="M15 12H3" />
                  <path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6" />
                </svg>
                Sign out
              </button>
            ) : null}
          </div>
        </header>

        <main className="main-content" id="main-content" tabIndex={-1}>
          <section className="page-heading">
            <div>
              <span className="eyebrow">{page.toUpperCase()}</span>
              <h1>{PAGE_COPY[page].title}</h1>
              <p>{PAGE_COPY[page].description}</p>
            </div>
          </section>

          <div className="page-content">
            {page === "Overview" ? (
              <OverviewPage onNavigate={(target) => setPage(target)} />
            ) : null}
            {page === "Chat" ? <ChatPage /> : null}
            {page === "Training" ? <TrainingPage /> : null}
            {page === "Datasets" ? <DatasetsPage /> : null}
            {page === "Lab" ? <LabPage /> : null}
            {page === "System" ? <SystemPage /> : null}
            {page === "Security" ? <SecurityPage /> : null}
          </div>
          <footer className="page-footer">
            <span>Graile · local only</span>
            <span>{secure ? "Encrypted session" : "Local session"}</span>
          </footer>
        </main>
      </div>
    </div>
  );
}

function NavIcon({ page }: { page: Page }) {
  return (
    <svg className="nav-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      {ICONS[page]}
    </svg>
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
    setError(null);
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
    <main className="login-screen">
      <section className="login-visual">
        <div className="login-visual-top">
          <div className="brand-lockup">
            <BrandMark />
            <div className="brand-copy">
              <strong>graile</strong>
              <span>LOCAL MODEL STUDIO</span>
            </div>
          </div>
          <span className="login-local-tag">
            <span className="status-dot" />
            YOUR MACHINE · YOUR MODEL
          </span>
        </div>
        <div className="login-message">
          <span className="eyebrow">PRIVATE BY DESIGN</span>
          <h1>
            Intelligence
            <br />
            <em>that stays yours.</em>
          </h1>
          <p>
            Train from scratch. Keep your data close. Build a model that belongs
            to your machine.
          </p>
        </div>
        <div className="login-orbit" aria-hidden="true">
          <div className="orbit-ring orbit-ring-one" />
          <div className="orbit-ring orbit-ring-two" />
          <div className="orbit-ring orbit-ring-three" />
          <div className="orbit-core">G</div>
          <span className="orbit-label">LOCAL / OFFLINE</span>
        </div>
        <div className="login-visual-footer">
          <span>GRAILE LM</span>
          <span>RUNS ON YOUR HARDWARE</span>
        </div>
      </section>

      <section className="login-main">
        <div className="login-card">
          <div className="login-card-icon">
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M5 11V8a7 7 0 0 1 14 0v3" />
              <rect x="3.5" y="11" width="17" height="10" rx="2.5" />
              <circle cx="12" cy="16" r="1" />
            </svg>
          </div>
          <span className="eyebrow">WELCOME BACK</span>
          <h2>Unlock your workspace</h2>
          {session.password_set ? (
            <form onSubmit={submit}>
              <p className="login-hint">
                Enter the service password configured for this Graile instance.
              </p>
              <label className="field-label" htmlFor="service-password">
                SERVICE PASSWORD
              </label>
              <input
                id="service-password"
                type="password"
                autoFocus
                autoComplete="current-password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
              />
              <button
                className="button button-primary login-submit"
                type="submit"
                disabled={busy || !password}
              >
                {busy ? "Unlocking…" : "Unlock workspace"}
                {!busy ? <span aria-hidden="true">→</span> : null}
              </button>
              {error ? <p className="error login-error">{error}</p> : null}
            </form>
          ) : (
            <p className="login-hint">
              No service password is set yet. Run
              <code> graile serve --set-password </code>
              in a terminal on this machine, then reload this page.
            </p>
          )}
          <div className="login-footnote">
            <span className="status-dot" />
            END-TO-END SESSION · ARGON2ID PROTECTED
          </div>
        </div>
        <div className="login-copyright">GRAILE / YOUR WORKSPACE</div>
      </section>
    </main>
  );
}
