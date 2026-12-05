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
  const [feedbackNotice, setFeedbackNotice] = useState<string | null>(null);
  const [ratingId, setRatingId] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [run, setRun] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const logRef = useRef<HTMLDivElement | null>(null);
  const composerRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const log = logRef.current;
    if (log) {
      log.scrollTop = log.scrollHeight;
    }
  }, [messages, streaming]);

  const focusComposer = () => {
    window.requestAnimationFrame(() => composerRef.current?.focus());
  };

  useEffect(() => {
    if (!run && models.data && models.data.models.length > 0) {
      setRun(models.data.models[0].run);
    }
  }, [models.data, run]);

  const open = useCallback(async (id: number) => {
    setConversationId(id);
    setStreaming("");
    setProblem(null);
    setFeedbackNotice(null);
    setRatingId(null);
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
    setFeedbackNotice(null);
    setRatingId(null);
    focusComposer();
  };

  const removeConversation = async (id: number) => {
    if (!window.confirm("Delete this conversation? Its messages will be removed from this workspace.")) {
      return;
    }
    try {
      await api.deleteConversation(id);
      if (conversationId === id) {
        startNew();
      }
      conversations.reload();
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    }
  };

  const rateReply = async (messageId: number, rating: -1 | 1) => {
    if (conversationId === null) {
      return;
    }
    setRatingId(messageId);
    setProblem(null);
    try {
      const saved = await api.rateReply({
        conversation_id: conversationId,
        assistant_message_id: messageId,
        rating,
      });
      setMessages((previous) =>
        previous.map((message) =>
          message.id === messageId ? { ...message, rating: saved.rating } : message,
        ),
      );
      setFeedbackNotice("Rating saved. Matching likes and unlikes become DPO training pairs.");
    } catch (error) {
      setProblem(error instanceof Error ? error.message : String(error));
    } finally {
      setRatingId(null);
    }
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
            const assistantMessage: ChatMessage = { role: "assistant", content: text };
            const assistantId = Number(event.data.assistant_message_id);
            if (Number.isSafeInteger(assistantId) && assistantId > 0) {
              assistantMessage.id = assistantId;
            }
            setMessages((previous) => [...previous, assistantMessage]);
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

  const hasModels = (models.data?.models.length ?? 0) > 0;
  const starters = [
    "What can you help with?",
    "Summarize the notes I indexed.",
    "Explain what this model was trained on.",
    "Write a short Python function that reverses a list.",
  ];

  return (
    <>
      <div className="chat-layout">
        <aside className="chat-sidebar">
          <div className="chat-sidebar-head">
            <h2>Conversations</h2>
            <button className="chat-new" type="button" onClick={startNew}>
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 5v14M5 12h14" />
              </svg>
              New
            </button>
          </div>
          {(conversations.data ?? []).length === 0 ? (
            <div className="chat-sidebar-empty">
              No conversation yet. Send the first message to start one.
            </div>
          ) : (
            <div className="conversation-list">
              {(conversations.data ?? []).map((conversation) => (
                <div className="conversation-row" key={conversation.id}>
                  <button
                    type="button"
                    className={`conversation ${conversation.id === conversationId ? "selected" : ""}`}
                    onClick={() => void open(conversation.id)}
                  >
                    <span className="conversation-title">
                      {conversation.title || `Conversation ${conversation.id}`}
                    </span>
                    <span className="conversation-meta">
                      {conversation.messages} messages · {formatWhen(conversation.updated_at)}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="conversation-delete"
                    aria-label={`Delete ${conversation.title || `conversation ${conversation.id}`}`}
                    title="Delete conversation"
                    onClick={() => void removeConversation(conversation.id)}
                  >
                    <svg viewBox="0 0 24 24" aria-hidden="true">
                      <path d="M6 7h12" />
                      <path d="M9 7V5h6v2" />
                      <path d="M8 7l1 12h6l1-12" />
                    </svg>
                  </button>
                </div>
              ))}
            </div>
          )}
        </aside>

        <section className="chat-main">
          <div className="chat-main-head">
            <div className="chat-model">
              <span className="model-card-label">MODEL</span>
              <select
                value={run ?? ""}
                onChange={(event) => setRun(event.target.value || null)}
                aria-label="Checkpoint used for this conversation"
              >
                <option value="">default checkpoint</option>
                {(models.data?.models ?? []).map((model) => (
                  <option key={model.run} value={model.run}>
                    {model.run} (step {model.step})
                  </option>
                ))}
              </select>
            </div>
            <span className="chat-status">
              <span className="status-dot" />
              {busy ? "generating" : "ready"}
            </span>
          </div>

          <div className="chat-log" ref={logRef}>
            {messages.length === 0 && !streaming ? (
              <div className="chat-empty">
                <span className="chat-empty-mark">G</span>
                <strong>
                  {hasModels ? "Start a conversation" : "No checkpoint yet"}
                </strong>
                <p>
                  {hasModels
                    ? "Your checkpoint runs on this machine. Passages and memories from your workspace are added before the prompt."
                    : "Train a model on your corpus before starting a conversation. Once a checkpoint exists it appears in the model picker above."}
                </p>
                {hasModels ? (
                  <div className="prompt-chips" aria-label="Suggested prompts">
                    {starters.map((starter) => (
                      <button
                        key={starter}
                        type="button"
                        className="prompt-chip"
                        onClick={() => {
                          setDraft(starter);
                          focusComposer();
                        }}
                      >
                        {starter}
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>
            ) : null}

            {messages.map((message, index) => (
              <div
                key={message.id ?? `${message.role}-${index}`}
                className={`chat-message ${message.role}`}
              >
                <div className={`bubble ${message.role}`}>
                  <span className="role">{message.role}</span>
                  {message.content}
                </div>
                {message.role === "assistant" && typeof message.id === "number" ? (
                  <div className="message-feedback">
                    <button
                      className={message.rating === 1 ? "rating selected" : "rating"}
                      aria-label="Like this reply"
                      aria-pressed={message.rating === 1}
                      disabled={ratingId === message.id}
                      onClick={() => void rateReply(message.id!, 1)}
                    >
                      Like
                    </button>
                    <button
                      className={message.rating === -1 ? "rating selected" : "rating"}
                      aria-label="Unlike this reply"
                      aria-pressed={message.rating === -1}
                      disabled={ratingId === message.id}
                      onClick={() => void rateReply(message.id!, -1)}
                    >
                      Unlike
                    </button>
                  </div>
                ) : null}
              </div>
            ))}

            {streaming ? (
              <div className="chat-message assistant">
                <div className="bubble assistant">
                  <span className="role">assistant</span>
                  {streaming}
                </div>
              </div>
            ) : null}
          </div>

          {problem ? <p className="chat-notice error">{problem}</p> : null}
          {feedbackNotice ? <p className="chat-notice">{feedbackNotice}</p> : null}

          <div className="composer">
            <textarea
              ref={composerRef}
              aria-label="Message to model"
              placeholder={hasModels ? "Ask your checkpoint anything…" : "Train a checkpoint to start chatting"}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  void send();
                }
              }}
            />
            <div className="composer-actions">
              <button
                className="button button-primary"
                type="button"
                onClick={() => void send()}
                disabled={busy || !draft.trim()}
              >
                {busy ? "Generating…" : "Send"}
              </button>
              {busy ? (
                <button
                  className="button button-quiet"
                  type="button"
                  onClick={() => abort.current?.abort()}
                >
                  Stop
                </button>
              ) : null}
              <span className="composer-hint">
                <kbd>Enter</kbd> to send · <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line
              </span>
            </div>
          </div>
        </section>
      </div>

      <div className="chat-extras">
        <div className="panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">CONTEXT</span>
              <h2>Retrieved passages</h2>
            </div>
            <span className="badge">{context.length}</span>
          </div>
          {context.length === 0 ? (
            <p className="muted">Passages used for the last reply will appear here.</p>
          ) : (
            <div className="context-list">
              {context.map((item, index) => (
                <div className="context-item" key={`${item.kind}-${index}`}>
                  <span className="badge">{item.kind}</span>
                  <p>{item.text.slice(0, 320)}</p>
                  <span className="context-source">
                    {item.source}
                    <br />
                    {item.score.toFixed(3)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <MemoryPanel />
      </div>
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
      <div className="panel-heading">
        <div>
          <span className="eyebrow">MEMORY</span>
          <h2>Saved notes</h2>
        </div>
        <span className="badge">{(memories.data ?? []).length}</span>
      </div>
      <p className="muted">Notes saved here can be recalled into chat context.</p>
      <div className="memory-form">
        <input
          aria-label="Search saved memories"
          placeholder="Search memories…"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        <input
          aria-label="Memory to save"
          placeholder="Add a note to remember"
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              void remember();
            }
          }}
        />
        <div className="row">
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            aria-label="Memory importance"
            value={importance}
            onChange={(event) => setImportance(Number(event.target.value))}
            style={{ maxWidth: 150 }}
          />
          <span className="muted">importance {importance.toFixed(2)}</span>
          <button
            className="button button-secondary"
            type="button"
            onClick={() => void remember()}
            disabled={!text.trim()}
          >
            Save
          </button>
        </div>
      </div>
      {problem ? <p className="notice error">{problem}</p> : null}
      {(memories.data ?? []).length === 0 ? (
        <p className="muted" style={{ marginTop: 14 }}>
          No memories yet.
        </p>
      ) : (
        <div className="table-scroll memory-table">
          <table className="data-table">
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
                  <td className="table-muted">{memory.kind}</td>
                  <td>{typeof memory.score === "number" ? memory.score.toFixed(3) : "—"}</td>
                  <td className="table-muted">{memory.uses}×</td>
                  <td>
                    <button
                      className="button button-quiet"
                      type="button"
                      onClick={() => void forget(memory.id)}
                    >
                      Forget
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
