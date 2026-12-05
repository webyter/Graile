// Typed client for the local Graile API.
//
// The service is same-origin, so the session cookie travels with every
// request and no CORS is involved. Writes carry the session's CSRF token in
// X-CSRF-Token, which is the only piece of auth state this module keeps.

export interface AuthSession {
  authenticated: boolean;
  auth_required: boolean;
  password_set: boolean;
  csrf: string | null;
  expires_at?: number | null;
}

export interface RunSummary {
  name: string;
  directory: string;
  status: string;
  preset: string;
  started_at: number | null;
  updated_at: number | null;
  steps: number;
  tokens_seen: number;
  best_val_loss: number | null;
  notes: string;
}

export interface CheckpointInfo {
  name: string;
  path: string;
  step: number;
  tokens_seen: number;
  val_loss: number | null;
  size_bytes: number;
  sha256: string;
  created_at: number;
}

export interface MetricRecord {
  event: string;
  step?: number;
  loss?: number;
  val_loss?: number;
  tokens_seen?: number;
  tokens_per_second?: number;
  learning_rate?: number;
  wall_time: number;
}

export interface RunDetail extends RunSummary {
  checkpoints: CheckpointInfo[];
  metrics: MetricRecord[];
}

export interface DatasetSummary {
  name: string;
  documents: number;
  bytes: number;
  splits: Record<string, number>;
  created_at: number | null;
  path: string;
}

export interface EvaluationSummary {
  name: string;
  model?: string;
  dataset?: string;
  split?: string;
  step?: number;
  val_loss?: number | null;
  val_perplexity?: number | null;
  created_at?: number;
}

export interface IntelligenceSet {
  correct: number;
  tasks: number;
  accuracy: number;
}

export interface IntelligenceRecord {
  recorded_at: number;
  checkpoint: string | null;
  run: string | null;
  task_set: string;
  overall: IntelligenceSet;
  sets: Record<string, IntelligenceSet>;
}

export interface IntelligenceHistory {
  history: IntelligenceRecord[];
  latest: IntelligenceRecord | null;
}

export interface KnowledgeStats {
  documents: number;
  document_bytes: number;
  chunks: number;
  mean_chunk_terms: number;
  unique_terms: number;
  chunk_chars: number;
}

export interface DocumentSummary {
  id: number;
  path: string;
  title: string;
  bytes: number;
  chunks: number;
  digest: string;
  indexed_at: number;
}

export interface SearchHit {
  chunk_id: number;
  document_id: number;
  path: string;
  title: string;
  ordinal: number;
  text: string;
  score: number;
}

export interface Memory {
  id: number;
  text: string;
  kind: string;
  importance: number;
  source: string;
  created_at: number;
  used_at: number | null;
  uses: number;
  score?: number;
}

export interface ConversationSummary {
  id: number;
  title: string;
  model: string;
  created_at: number;
  updated_at: number;
  messages: number;
}

export interface ChatMessage {
  id?: number;
  role: string;
  content: string;
  rating?: -1 | 1 | null;
  tokens?: number;
  created_at?: number;
}

export interface Conversation {
  id: number;
  title: string;
  model: string;
  created_at: number;
  updated_at: number;
  messages: ChatMessage[];
}

export interface FeedbackStatus {
  likes: number;
  unlikes: number;
  pairs_ready: number;
}

export interface ChatModelInfo {
  run: string;
  step: number;
  best_val_loss: number | null;
  checkpoints: number;
}

export interface ChatModels {
  models: ChatModelInfo[];
  loaded: boolean;
  run: string;
  step: number;
}

export interface ContextItem {
  kind: string;
  source: string;
  title: string;
  text: string;
  score: number;
}

export interface SystemInfo {
  version: string;
  python: string;
  torch: string;
  cuda: boolean;
  mps: boolean;
  threads: number;
  home: string;
  database: { path: string; bytes: number; counts: Record<string, number> };
  dashboard_built: boolean;
  auth: { required: boolean; password_set: boolean; sessions: number };
  hardware: Record<string, unknown> | null;
  model: { loaded: boolean; run: string; checkpoint: string; step: number };
}

export interface SecurityInfo {
  auth_required: boolean;
  password_set: boolean;
  sessions: number;
  login_limit: { attempts: number; window_s: number };
  write_limit: { attempts: number; window_s: number };
  bind: string;
  cookies: { http_only: boolean; same_site: string; tls: boolean };
  csrf: string;
  backups: { name: string; bytes: number }[];
}

export interface Overview {
  version: string;
  runs: RunSummary[];
  runs_total: number;
  datasets: DatasetSummary[];
  evaluations: EvaluationSummary[];
  intelligence: IntelligenceRecord | null;
  knowledge: KnowledgeStats;
  memories: number;
  conversations: number;
  hardware: Record<string, unknown> | null;
  dashboard_built: boolean;
}

export interface PresetRow {
  preset: string;
  params: string;
  layers: number;
  d_model: number;
  heads: number;
  kv_heads: number;
  context: number;
  vocab: number;
}

interface ChatRequest {
  message: string;
  conversation_id: number | null;
  max_new_tokens: number;
  temperature: number;
  use_context: boolean;
  run: string | null;
}

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

let csrfToken: string | null = null;

export function setCsrfToken(token: string | null): void {
  csrfToken = token;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  const headers = new Headers(init.headers);
  if (init.body !== undefined) {
    headers.set("Content-Type", "application/json");
  }
  if (csrfToken && method !== "GET" && method !== "HEAD") {
    headers.set("X-CSRF-Token", csrfToken);
  }
  const response = await fetch(path, {
    ...init,
    method,
    headers,
    credentials: "same-origin",
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: unknown };
      if (typeof payload.detail === "string") {
        detail = payload.detail;
      }
    } catch {
      // Not JSON: keep the status line.
    }
    throw new ApiError(response.status, detail);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export const api = {
  session: () => request<AuthSession>("/api/auth/session"),

  login: async (password: string) => {
    const session = await request<{ csrf: string; expires_at: number }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ password }),
    });
    setCsrfToken(session.csrf);
    return session;
  },

  logout: async () => {
    const result = await request<{ signed_out: boolean }>("/api/auth/logout", {
      method: "POST",
    });
    setCsrfToken(null);
    return result;
  },

  changePassword: (current_password: string, new_password: string) =>
    request<{ changed: boolean }>("/api/auth/password", {
      method: "POST",
      body: JSON.stringify({ current_password, new_password }),
    }),

  overview: () => request<Overview>("/api/overview"),
  system: () => request<SystemInfo>("/api/system"),
  security: () => request<SecurityInfo>("/api/security"),
  presets: () => request<PresetRow[]>("/api/presets"),
  hardware: () => request<{ profile: Record<string, unknown> | null; benchmarks: unknown[] }>(
    "/api/hardware",
  ),
  backup: (name?: string) =>
    request<{ path: string; bytes: number }>("/api/maintenance/backup", {
      method: "POST",
      body: JSON.stringify({ name: name ?? null }),
    }),

  runs: () => request<RunSummary[]>("/api/runs"),
  run: (name: string) => request<RunDetail>(`/api/runs/${encodeURIComponent(name)}`),
  metrics: (name: string, limit = 400) =>
    request<MetricRecord[]>(`/api/runs/${encodeURIComponent(name)}/metrics?limit=${limit}`),
  control: (name: string, action: "pause" | "stop") =>
    request<{ run: string; action: string }>(`/api/runs/${encodeURIComponent(name)}/control`, {
      method: "POST",
      body: JSON.stringify({ action }),
    }),

  datasets: () => request<DatasetSummary[]>("/api/datasets"),
  dataset: (name: string) => request<Record<string, unknown>>(`/api/datasets/${encodeURIComponent(name)}`),
  evaluations: () => request<EvaluationSummary[]>("/api/evaluations"),
  evaluation: (name: string) =>
    request<Record<string, unknown>>(`/api/evaluations/${encodeURIComponent(name)}`),
  intelligence: () => request<IntelligenceHistory>("/api/intelligence"),
  runIntelligence: () =>
    request<{ record: IntelligenceRecord; history: IntelligenceRecord[] }>(
      "/api/intelligence/run",
      { method: "POST" },
    ),

  conversations: () => request<ConversationSummary[]>("/api/conversations"),
  conversation: (id: number) => request<Conversation>(`/api/conversations/${id}`),
  createConversation: (title = "") =>
    request<Conversation>("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ title }),
    }),
  deleteConversation: (id: number) =>
    request<{ deleted: number }>(`/api/conversations/${id}`, { method: "DELETE" }),
  chatModels: () => request<ChatModels>("/api/chat/models"),
  feedbackStatus: () => request<FeedbackStatus>("/api/feedback/status"),
  rateReply: (body: {
    conversation_id: number;
    assistant_message_id: number;
    rating: -1 | 1;
  }) =>
    request<{ id: number; rating: -1 | 1 }>("/api/feedback/ratings", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  downloadPreferences: async () => {
    const response = await fetch("/api/feedback/export", { credentials: "same-origin" });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const payload = (await response.json()) as { detail?: unknown };
        if (typeof payload.detail === "string") {
          detail = payload.detail;
        }
      } catch {
        // Keep the status line when the error body is not JSON.
      }
      throw new ApiError(response.status, detail);
    }

    const url = URL.createObjectURL(await response.blob());
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "graile-preferences.jsonl";
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  },

  memories: (query = "") =>
    request<Memory[]>(`/api/memory?limit=100${query ? `&query=${encodeURIComponent(query)}` : ""}`),
  remember: (text: string, kind: string, importance: number) =>
    request<Memory>("/api/memory", {
      method: "POST",
      body: JSON.stringify({ text, kind, importance }),
    }),
  forget: (id: number) => request<{ deleted: number }>(`/api/memory/${id}`, { method: "DELETE" }),

  knowledge: () =>
    request<{ stats: KnowledgeStats; documents: DocumentSummary[] }>("/api/knowledge"),
  ingest: (paths: string[]) =>
    request<{ documents: DocumentSummary[]; seconds: number; stats: KnowledgeStats }>(
      "/api/knowledge/ingest",
      { method: "POST", body: JSON.stringify({ paths }) },
    ),
  searchKnowledge: (query: string) =>
    request<SearchHit[]>(`/api/knowledge/search?limit=6&q=${encodeURIComponent(query)}`),
  forgetDocument: (id: number) =>
    request<{ deleted: number }>(`/api/knowledge/documents/${id}`, { method: "DELETE" }),
};

export interface StreamEvent {
  name: string;
  data: Record<string, unknown>;
}

// A POST with a streaming response: fetch can set the CSRF header and send
// the body, which EventSource cannot, and the stream is parsed here rather
// than by the browser so a failed request reports its status.
export async function streamChat(
  body: ChatRequest,
  onEvent: (event: StreamEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const headers = new Headers({ "Content-Type": "application/json" });
  if (csrfToken) {
    headers.set("X-CSRF-Token", csrfToken);
  }
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    headers,
    credentials: "same-origin",
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: unknown };
      if (typeof payload.detail === "string") {
        detail = payload.detail;
      }
    } catch {
      // keep the status line
    }
    throw new ApiError(response.status, detail);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    for (;;) {
      const boundary = buffer.indexOf("\n\n");
      if (boundary < 0) {
        break;
      }
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      let name = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          name = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          data += line.slice(5).trim();
        }
      }
      if (!data) {
        continue;
      }
      try {
        onEvent({ name, data: JSON.parse(data) as Record<string, unknown> });
      } catch {
        onEvent({ name, data: { raw: data } });
      }
    }
  }
}
