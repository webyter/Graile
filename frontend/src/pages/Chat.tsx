import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  streamChat,
  type ChatMessage,
  type ContextItem,
  type ConversationSummary,
  type Memory,
} from "../api";
import { formatWhen, useApi } from "../hooks";

export function ChatPage() {
  const conversations = useApi<ConversationSummary[]>(() => api.conversations(), []);
  const models = useApi(() => api.chatModels(), []);
  const [conversationId, setConversationId] = useState<number | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [streaming, setStreaming] = useState("");
  const [context, setContext] = useState<ContextItem[]>([]);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [run, setRun] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!run && models.data && models.data.models.length > 0) {
      setRun(models.data.models[0].run);
    }
  }, [models.data, run]);

  const open = useCallback(async (id: number) => {
    setConversationId(id);
    setStreaming("");
    setProblem(null);
    try {
      const conversation = await api.conversation(id);
      setMessages(conversation.messages);
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  }, []);

  const startNew = () => {
    abort.current?.abort();
    setConversationId(null);
    setMessages([]);
    setStreaming("");
    setContext([]);
    setProblem(null);
  };

  const send = async () => {
    const message = draft.trim();
    if (!message || busy) {
      return;
    }
    setDraft("");
    setBusy(true);
    setStreaming("");
    setProblem(null);
    setMessages((previous) => [...previous, { role: "user", content: message }]);
    const controller = new AbortController();
    abort.current = controller;
    let reply = "";
    try {
      await streamChat(
        {
          message,
          conversation_id: conversationId,
          max_new_tokens: 160,
          temperature: 0.8,
          use_context: true,
          run,
        },
        (event) => {
          if (event.name === "conversation") {
            const id = Number(event.data.conversation_id);
            if (Number.isFinite(id)) {
              setConversationId(id);
            }
          } else if (event.name === "context") {
            const items = event.data.items;
            setContext(Array.isArray(items) ? (items as ContextItem[]) : []);
          } else if (event.name === "token") {
            reply += String(event.data.text ?? "");
            setStreaming(reply);
          } else if (event.name === "error") {
            setProblem(String(event.data.message ?? "generation failed"));
          } else if (event.name === "done") {
            const text = String(event.data.text ?? reply);
            setMessages((previous) => [...previous, { role: "assistant", content: text }]);
            setStreaming("");
          }
        },
        controller.signal,
      );
    } catch (error) {
      if (!controller.signal.aborted) {
        setProblem(error instanceof Error ? error.message : String(error));
      }
    } finally {
      setBusy(false);
      abort.current = null;
      conversations.reload();
    }
  };

  return (
    <>
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2>Conversations</h2>
          <div className="row">
            <select
              value={run ?? ""}
              onChange={(event) => setRun(event.target.value || null)}
              style={{ width: 190 }}
            >
              <option value="">default checkpoint</option>
              {(models.data?.models ?? []).map((model) => (
                <option key={model.run} value={model.run}>
                  {model.run} (step {model.step})
                </option>
              ))}
            </select>
            <button className="ghost" onClick={startNew}>
              New chat
            </button>
          </div>
        </div>
        {models.data && models.data.models.length === 0 ? (
          <p className="muted">
            No trained checkpoint yet: chat needs weights. Run the smoke training
            first (<code>./scripts/smoke_train.sh</code>), then reload.
          </p>
        ) : null}
        <div className="list" style={{ marginTop: 10 }}>
          {(conversations.data ?? []).map((conversation) => (
            <button
              key={conversation.id}
              className={conversation.id === conversationId ? "active" : ""}
              onClick={() => void open(conversation.id)}
            >
              {conversation.title || `conversation ${conversation.id}`}
              <span className="muted"> · {conversation.messages} messages</span>
              <span className="muted"> · {formatWhen(conversation.updated_at)}</span>
            </button>
          ))}
          {(conversations.data ?? []).length === 0 ? (
            <span className="muted">No conversation yet.</span>
          ) : null}
        </div>
      </div>

      <div className="panel">
        <h2>Chat</h2>
        <div className="chat-log">
          {messages.map((message, index) => (
            <div key={message.id ?? `${message.role}-${index}`} className={`bubble ${message.role}`}>
              <span className="role">{message.role}</span>
              {message.content}
            </div>
          ))}
          {streaming ? (
            <div className="bubble assistant">
              <span className="role">assistant</span>
              {streaming}
            </div>
          ) : null}
          {messages.length === 0 && !streaming ? (
            <p className="muted">
              Straight generation from your checkpoint, with passages and memories
              from this machine added before the prompt.
            </p>
          ) : null}
        </div>
        {problem ? <p className="error">{problem}</p> : null}
        <div style={{ marginTop: 12 }}>
          <textarea
            value={draft}
            placeholder="Ask, or just start a sentence…"
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                void send();
              }
            }}
          />
          <div className="row" style={{ marginTop: 8 }}>
            <button className="action" onClick={() => void send()} disabled={busy || !draft.trim()}>
              {busy ? "generating…" : "Send"}
            </button>
            {busy ? (
              <button className="ghost" onClick={() => abort.current?.abort()}>
                Stop
              </button>
            ) : null}
            <span className="muted">{draft.length} characters</span>
          </div>
        </div>
      </div>

      {context.length > 0 ? (
        <div className="panel">
          <h2>Retrieved context</h2>
          <table>
            <thead>
              <tr>
                <th>kind</th>
                <th>source</th>
                <th>score</th>
                <th>text</th>
              </tr>
            </thead>
            <tbody>
              {context.map((item, index) => (
                <tr key={`${item.kind}-${index}`}>
                  <td>
                    <span className="badge">{item.kind}</span>
                  </td>
                  <td className="muted">{item.source}</td>
                  <td>{item.score.toFixed(3)}</td>
                  <td className="muted">{item.text.slice(0, 220)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      <MemoryPanel />
    </>
  );
}

function MemoryPanel() {
  const [query, setQuery] = useState("");
  const [text, setText] = useState("");
  const [importance, setImportance] = useState(0.6);
  const [problem, setProblem] = useState<string | null>(null);
  const memories = useApi<Memory[]>(() => api.memories(query), [query]);

  const remember = async () => {
    if (!text.trim()) {
      return;
    }
    try {
      await api.remember(text.trim(), "note", importance);
      setText("");
      setProblem(null);
      memories.reload();
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  const forget = async (id: number) => {
    try {
      await api.forget(id);
      memories.reload();
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  return (
    <div className="panel">
      <h2>Memory</h2>
      <p className="muted">
        Recalled by word overlap, importance and recency, then added to the chat
        prompt as context.
      </p>
      <div className="row" style={{ marginTop: 10 }}>
        <input
          value={query}
          placeholder="recall by words (empty lists everything)"
          onChange={(event) => setQuery(event.target.value)}
          style={{ flex: 1 }}
        />
      </div>
      <div style={{ marginTop: 10 }}>
        <input
          value={text}
          placeholder="remember something"
          onChange={(event) => setText(event.target.value)}
        />
        <div className="row" style={{ marginTop: 8 }}>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={importance}
            onChange={(event) => setImportance(Number(event.target.value))}
            style={{ maxWidth: 160 }}
          />
          <span className="muted">importance {importance.toFixed(2)}</span>
          <button className="action" onClick={() => void remember()} disabled={!text.trim()}>
            Remember
          </button>
        </div>
      </div>
      {problem ? <p className="error">{problem}</p> : null}
      {(memories.data ?? []).length === 0 ? (
        <p className="muted">Nothing stored yet.</p>
      ) : (
        <table style={{ marginTop: 10 }}>
          <thead>
            <tr>
              <th>memory</th>
              <th>kind</th>
              <th>score</th>
              <th>used</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {(memories.data ?? []).map((memory) => (
              <tr key={memory.id}>
                <td>{memory.text}</td>
                <td className="muted">{memory.kind}</td>
                <td>{typeof memory.score === "number" ? memory.score.toFixed(3) : "—"}</td>
                <td className="muted">{memory.uses}×</td>
                <td>
                  <button className="ghost" onClick={() => void forget(memory.id)}>
                    Forget
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
