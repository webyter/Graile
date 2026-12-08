import { readSSE } from "./chat-stream.js";
import { citationWarnings } from "./citation-check.js";
import { conversationMarkdown } from "./chat-export.js";
import { renderMarkdown, webReferences } from "./markdown.js";
import { chatResponseError } from "./chat-errors.js";
import { chatRequestHistory, hasLimitedChatHistory, recoverInterruptedReplies } from "./chat-history.js";

const $ = (selector, root = document) => root.querySelector(selector);
const uid = () =>
  (crypto.randomUUID && crypto.randomUUID()) || `id-${Date.now()}-${Math.random().toString(16).slice(2)}`;

const KEYS = {
  conversations: "graile.conversations.v1",
  settings: "graile.settings.v1",
  theme: "graile.theme.v1",
};

const LEGACY_KEYS = {
  conversations: "ember.conversations.v1",
  settings: "ember.settings.v1",
  theme: "ember.theme.v1",
};

// Complete the storage read before allowing any writes. If existing data
// cannot be read, this tab must not overwrite it with temporary state.
let storageReadable = false;
let lastStoredConversations = null;
let preferredTheme = "system";

function readStoredState() {
  const state = {};
  const migrations = [];
  try {
    for (const [name, key] of Object.entries(KEYS)) {
      const current = localStorage.getItem(key);
      const legacy = localStorage.getItem(LEGACY_KEYS[name]);
      state[name] = current ?? legacy;
      if (name === "conversations") lastStoredConversations = current;
      if (legacy !== null) migrations.push({ name, key, current });
    }
  } catch {
    return {};
  }
  storageReadable = true;
  for (const { name, key, current } of migrations) {
    try {
      if (current === null) {
        localStorage.setItem(key, state[name]);
        if (name === "conversations") lastStoredConversations = state[name];
      }
      localStorage.removeItem(LEGACY_KEYS[name]);
    } catch { /* Keep legacy state if the copy could not be saved. */ }
  }
  return state;
}

function writeStorage(key, value) {
  if (!storageReadable) return false;
  try {
    localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

const el = {
  main: $("#main"),
  railNew: $("#rail-new"),
  railSearch: $("#rail-search"),
  sidebar: $("#sidebar"),
  main: $("#main"),
  scrim: $("#scrim"),
  convList: $("#conversations"),
  newChat: $("#new-chat"),
  search: $("#search"),
  settingsBtn: $("#settings-btn"),
  settingsBtn2: $("#settings-btn-2"),
  themeBtn: $("#theme-btn"),
  avatar: $("#avatar"),
  menuBtn: $("#menu-btn"),
  topbar: $("#topbar"),
  chatTitle: $("#chat-title"),
  statusChip: $("#status-chip"),
  statusText: $("#status-text"),
  exportBtn: $("#export-btn"),
  moreBtn: $("#more-btn"),
  moreMenu: $("#more-menu"),
  scroller: $("#scroller"),
  welcome: $("#welcome"),
  heroSlot: $("#hero-slot"),
  composerSlot: $("#composer-slot"),
  composerWrap: $("#composer-wrap"),
  composer: $("#composer"),
  input: $("#input"),
  modelChip: $("#model-chip"),
  modelChipLabel: $("#model-chip-label"),
  personaChip: $("#persona-chip"),
  personaChipLabel: $("#persona-chip-label"),
  sendBtn: $("#send-btn"),
  stopBtn: $("#stop-btn"),
  hint: $("#composer-hint"),
  contextNotice: $("#context-notice"),
  storageWarning: $("#storage-warning"),
  storageWarningText: $("#storage-warning-text"),
  exportUnsaved: $("#export-unsaved"),
  stats: $("#composer-stats"),
  messages: $("#messages"),
  suggestions: $("#suggestions"),
  modal: $("#modal"),
  modalClose: $("#modal-close"),
  themeChoice: $("#theme-choice"),
  modelInfo: $("#model-info"),
  modelDialog: $("#model-dialog"),
  modelList: $("#model-list"),
  modelClose: $("#model-close"),
  manageModels: $("#manage-models"),
  attachBtn: $("#attach-btn"),
  fileInput: $("#file-input"),
  docChips: $("#doc-chips"),
  thinkChip: $("#think-chip"),
  toolsChip: $("#tools-chip"),
  topK: $("#top-k"),
  topKValue: $("#top-k-value"),
  minP: $("#min-p"),
  minPValue: $("#min-p-value"),
  thinkingDefault: $("#thinking-default"),
  toolsDefault: $("#tools-default"),
  webDefault: $("#web-default"),
  webNotice: $("#web-notice"),
  documentList: $("#document-list"),
  presets: $("#presets"),
  systemPrompt: $("#system-prompt"),
  temperature: $("#temperature"),
  temperatureValue: $("#temperature-value"),
  topP: $("#top-p"),
  topPValue: $("#top-p-value"),
  maxTokens: $("#max-tokens"),
  maxTokensValue: $("#max-tokens-value"),
  toast: $("#toast"),
};

let settings = {
  temperature: 0.7,
  top_p: 0.95,
  top_k: 40,
  min_p: 0.05,
  max_new_tokens: 512,
  system: "",
  thinking: false,
  tools: true,
  web: true,
  toolDefaultsVersion: 1,
};
let conversations = [];
let activeId = null;
const composerDrafts = new Map();
let presets = [];
let defaultSystem = "";
let health = { status: "loading" };
let ready = false;
let streaming = null;
let models = [];
let modelPollTimer = null;
let documents = [];
const documentDeletes = new Set();
const pendingUploads = new Set();
const MAX_UPLOAD_BATCH = 5;
// Fallbacks for older servers or an unavailable /api/config.
let maxChatDocuments = 20;
let maxChatMessages = 200;

/* ── persistence ─────────────────────────────────────────── */
function loadState() {
  const raw = readStoredState();
  if (!storageReadable) {
    settings.web = false;
    el.storageWarning.hidden = false;
    return;
  }
  if (raw.theme === "light" || raw.theme === "dark") preferredTheme = raw.theme;
  try {
    const stored = JSON.parse(raw.settings ?? "null");
    if (raw.settings !== null && (!stored || typeof stored !== "object" || Array.isArray(stored))) {
      settings.web = false;
    }
    if (stored && typeof stored === "object" && !Array.isArray(stored)) {
      settings = { ...settings, ...stored };
      // An older profile without a migration marker may still have explicitly
      // disabled network access. Never turn it back on during an upgrade.
      for (const key of ["tools", "web"]) {
        if (Object.hasOwn(stored, key)) settings[key] = stored[key] === true;
      }
      if (!stored.toolDefaultsVersion) {
        settings.toolDefaultsVersion = 1;
        saveSettings();
      }
    }
  } catch { settings.web = false; }
  try {
    const stored = JSON.parse(raw.conversations ?? "null");
    if (Array.isArray(stored)) {
      conversations = stored
        .filter((c) => c && Array.isArray(c.messages))
        .map((c) => ({
          ...c,
          messages: recoverInterruptedReplies(c.messages),
          documents: Array.isArray(c.documents) ? c.documents : [],
        }));
    }
  } catch { /* ignore corrupt state */ }
}

const DEFAULT_STORAGE_WARNING =
  "Browser storage could not save your chat changes. Export important chats before closing or reloading this tab.";
const CONFLICT_STORAGE_WARNING =
  "Another tab changed your saved chats. Export any unsaved chats here, then reload this tab to see the newer history.";

function persistConversations() {
  if (!storageReadable) return DEFAULT_STORAGE_WARNING;
  try {
    const saved = localStorage.getItem(KEYS.conversations);
    const next = JSON.stringify(conversations);
    if (saved !== lastStoredConversations && saved !== next) return CONFLICT_STORAGE_WARNING;
    if (saved !== next) localStorage.setItem(KEYS.conversations, next);
    lastStoredConversations = next;
    return "";
  } catch {
    return DEFAULT_STORAGE_WARNING;
  }
}

let saveTimer = null;
function saveConversations({ immediate = false } = {}) {
  clearTimeout(saveTimer);
  const persist = () => {
    saveTimer = null;
    const warning = persistConversations();
    if (warning && el.storageWarningText.textContent !== warning) {
      el.storageWarningText.textContent = warning;
    }
    el.storageWarning.hidden = !warning;
  };
  if (immediate) persist();
  else saveTimer = setTimeout(persist, 120);
}

function saveSettings() {
  try {
    writeStorage(KEYS.settings, JSON.stringify(settings));
  } catch { /* ignore */ }
}

const active = () => conversations.find((c) => c.id === activeId) || null;

function rememberComposerDraft() {
  if (!activeId) return;
  const draft = el.input.value;
  if (draft) composerDrafts.set(activeId, draft);
  else composerDrafts.delete(activeId);
}

function restoreComposerDraft() {
  el.input.value = composerDrafts.get(activeId) || "";
  autosize();
  updateComposerState();
}

function createConversation() {
  const conv = {
    id: uid(),
    title: "New chat",
    createdAt: Date.now(),
    updatedAt: Date.now(),
    system: settings.system || defaultSystem,
    messages: [],
    documents: [],
  };
  conversations.push(conv);
  activeId = conv.id;
  saveConversations();
  return conv;
}

function ensureConversation() {
  return active() || createConversation();
}

/* ── theme ───────────────────────────────────────────────── */
function applyTheme() {
  const theme = preferredTheme === "system"
    ? (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")
    : preferredTheme;
  document.documentElement.dataset.theme = theme;
  el.themeBtn.querySelector("use").setAttribute("href", theme === "dark" ? "#i-sun" : "#i-moon");
  el.themeBtn.setAttribute("aria-label", theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", theme === "dark" ? "#0b0b0c" : "#f6f4f0");
  updateThemeChoice();
}

function setThemeChoice(choice) {
  if (!["system", "light", "dark"].includes(choice)) return;
  preferredTheme = choice;
  writeStorage(KEYS.theme, choice);
  applyTheme();
}

function updateThemeChoice() {
  if (!el.themeChoice) return;
  const current = preferredTheme;
  for (const button of el.themeChoice.querySelectorAll("[data-theme-choice]")) {
    button.setAttribute("aria-pressed", String(button.dataset.themeChoice === current));
  }
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setThemeChoice(next);
}

/* ── sidebar ─────────────────────────────────────────────── */
function groupFor(timestamp) {
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (timestamp >= today) return "Today";
  if (timestamp >= today - 86_400_000) return "Yesterday";
  if (timestamp >= today - 7 * 86_400_000) return "Previous 7 days";
  return "Older";
}

function renderSidebar() {
  const query = el.search.value.trim().toLowerCase();
  const items = conversations
    .filter((conv) => !query || (conv.title || "").toLowerCase().includes(query))
    .sort((a, b) => b.updatedAt - a.updatedAt);

  el.convList.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "empty-list";
    empty.textContent = query ? "No chats match that search." : "No chats yet.";
    el.convList.appendChild(empty);
    return;
  }

  let currentGroup = null;
  for (const conv of items) {
    const group = groupFor(conv.updatedAt);
    if (group !== currentGroup) {
      currentGroup = group;
      const label = document.createElement("div");
      label.className = "group-label";
      label.textContent = group;
      el.convList.appendChild(label);
    }

    const row = document.createElement("div");
    row.className = "conv";
    row.dataset.id = conv.id;
    row.setAttribute("aria-current", conv.id === activeId ? "true" : "false");

    const open = document.createElement("button");
    open.type = "button";
    open.className = "conv-main";
    open.dataset.action = "open";
    const title = document.createElement("span");
    title.className = "conv-title";
    title.textContent = conv.title || "New chat";
    open.appendChild(title);

    const del = document.createElement("button");
    del.type = "button";
    del.className = "conv-del";
    del.dataset.action = "delete";
    del.setAttribute("aria-label", `Delete ${conv.title || "chat"}`);
    del.innerHTML = '<svg class="icon"><use href="#i-trash"/></svg>';

    row.append(open, del);
    el.convList.appendChild(row);
  }
}

function selectConversation(id) {
  if (streaming) return;
  if (id !== activeId && conversations.some((conv) => conv.id === id)) {
    rememberComposerDraft();
    activeId = id;
    renderSidebar();
    renderConversation();
    restoreComposerDraft();
    syncSettingsUI();
  }
  closeSidebar();
  el.input.focus();
}

function deleteConversation(id) {
  if (streaming) {
    toast("Wait for the current reply to finish");
    return;
  }
  conversations = conversations.filter((c) => c.id !== id);
  composerDrafts.delete(id);
  const deletedActiveChat = activeId === id;
  if (deletedActiveChat) {
    activeId = null;
    const next = [...conversations].sort((a, b) => b.updatedAt - a.updatedAt)[0];
    if (next) activeId = next.id;
    else createConversation();
  }
  saveConversations();
  renderSidebar();
  renderConversation();
  if (deletedActiveChat) restoreComposerDraft();
  syncSettingsUI();
}

/* ── messages ────────────────────────────────────────────── */
function escapeText(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function formatDuration(seconds) {
  if (seconds == null || Number.isNaN(seconds)) return "a moment";
  if (seconds < 10) return `${seconds.toFixed(1)}s`;
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  return `${minutes}m ${rest}s`;
}

function updateAssistantMeta(root, message, isStreaming) {
  const worked = $(".worked", root);
  const label = $(".worked-label", root);
  const detail = $(".worked-detail", root);
  if (!worked || !label || !detail) return;
  worked.classList.toggle("working", isStreaming);

  if (isStreaming) {
    label.textContent = "Working…";
    detail.textContent = "";
    worked.open = false;
    return;
  }
  if (message.error) {
    label.textContent = "Failed";
    detail.textContent = "";
    return;
  }
  const stats = message.stats;
  if (!stats) {
    label.textContent = "Reply";
    detail.textContent = "";
    return;
  }
  label.textContent = stats.cancelled
    ? `Stopped after ${formatDuration(stats.seconds)}`
    : stats.finish_reason === "length"
      ? "Reached the reply limit"
      : `Worked for ${formatDuration(stats.seconds)}`;
  const bits = [];
  if (stats.completion_tokens) bits.push(`${stats.completion_tokens} tokens`);
  if (stats.tokens_per_second) bits.push(`${stats.tokens_per_second} tok/s`);
  if (stats.prompt_tokens) bits.push(`${stats.prompt_tokens} prompt tokens`);
  detail.textContent = bits.join(" · ");
}

function messageEl(message) {
  if (message.role === "user") {
    const article = document.createElement("article");
    article.className = "msg user";
    article.dataset.id = message.id;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = message.content;
    article.appendChild(bubble);
    return article;
  }

  const article = document.createElement("article");
  article.className = "msg assistant";
  article.dataset.id = message.id;
  article.innerHTML =
    '<details class="worked">' +
    '<summary><span class="worked-label">Reply</span>' +
    '<svg class="icon chev"><use href="#i-chevron"/></svg></summary>' +
    '<div class="worked-detail"></div></details>' +
    '<details class="reasoning" hidden>' +
    '<summary><svg class="icon"><use href="#i-chevron"/></svg>Thinking…</summary>' +
    '<div class="reasoning-body"></div></details>' +
    '<div class="prose"></div>' +
    '<div class="tool-stack"></div>' +
    '<div class="sources" hidden></div>' +
    '<div class="msg-actions">' +
    '<button type="button" data-action="copy" aria-label="Copy reply"><svg class="icon"><use href="#i-copy"/></svg></button>' +
    '<button type="button" hidden data-action="regenerate" aria-label="Regenerate reply"><svg class="icon"><use href="#i-refresh"/></svg></button>' +
    "</div>";

  paintProse($(".prose", article), message, false);
  renderExtras(article, message);
  updateAssistantMeta(article, message, false);
  return article;
}

function renderExtras(root, message) {
  const reasoning = $(".reasoning", root);
  const reasoningBody = $(".reasoning-body", root);
  if (reasoning && reasoningBody) {
    if (message.reasoning) {
      reasoning.hidden = false;
      reasoningBody.textContent = message.reasoning;
      if (!message.content) reasoning.open = true;
    } else {
      reasoning.hidden = true;
    }
  }

  const stack = $(".tool-stack", root);
  if (stack) {
    stack.innerHTML = "";
    for (const tool of message.tools || []) {
      const card = document.createElement("details");
      card.className = "tool-card";
      card.innerHTML =
        '<summary><svg class="icon"><use href="#i-wrench"/></svg>' +
        '<span class="tool-name"></span><span class="tool-status"></span></summary>' +
        '<pre class="tool-args"></pre><pre class="tool-result"></pre>';
      $(".tool-name", card).textContent = tool.name || "tool";
      $(".tool-status", card).textContent = tool.result?.error ? "failed" : tool.result ? "done" : "running…";
      $(".tool-args", card).textContent = tool.arguments || "";
      $(".tool-result", card).textContent = tool.result
        ? JSON.stringify(tool.result, null, 2)
        : "";
      stack.appendChild(card);
    }
  }

  const sources = $(".sources", root);
  if (sources) {
    const references = webReferences(message.webSources);
    if (message.sources?.length || references.length) {
      sources.hidden = false;
      sources.innerHTML =
        "<h4>Sources</h4>" +
        (message.sources || [])
          .map(
            (source) =>
              '<div class="source-item"><span class="source-index">' +
              Number(source.index) +
              '</span><div><div class="source-name">' +
              escapeText(source.document) +
              ' <span class="source-score">' +
              Number(source.score || 0).toFixed(2) +
              "</span></div><div>" +
              escapeText(source.snippet || "") +
              "</div></div></div>"
          )
          .join("");
      if (references.length) {
        const provider = document.createElement("p");
        provider.textContent = message.webProvider || "Web";
        sources.append(provider);
        for (const source of references) {
          const link = document.createElement("a");
          link.href = source.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.textContent = `[${source.label}] ${source.title}`;
          const row = document.createElement("div");
          row.className = "source-item web-source-item";
          const host = document.createElement("small");
          host.className = "source-host";
          host.textContent = new URL(source.url).hostname;
          row.append(link, host);
          sources.append(row);
        }
      }
    } else {
      sources.hidden = true;
    }
  }
}

function paintProse(prose, message, isStreaming) {
  if (!prose) return;
  if (isStreaming && !message.content) {
    prose.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
    return;
  }
  const markdown = message.content ? renderMarkdown(message.content, { webSources: message.webSources || [] }) : "";
  const error = message.error
    ? `<div class="error-note" role="alert"><strong>Could not finish</strong><span>${escapeText(message.error)}</span>${
        message.errorCode === "context-limit" ? '<button type="button" data-action="edit-prompt">Edit prompt</button>' : ""
      }</div>`
    : "";
  const limit = !isStreaming && !message.error && !message.stats?.cancelled && message.stats?.finish_reason === "length"
    ? '<div class="limit-note" role="status">This reply reached its length limit. Ask for a shorter answer or raise the token limit in Settings.</div>'
    : "";
  const warnings = !isStreaming && !message.error && !message.stats?.cancelled
    ? citationWarnings(message.content, message.webSources) : [];
  const citationNote = warnings.length
    ? `<div class="citation-note"><strong>Citation check:</strong> ${escapeText(warnings.join(" "))}</div>`
    : "";
  prose.innerHTML = markdown + citationNote + error + limit + (isStreaming ? '<span class="caret"></span>' : "");
}

function paintAssistant(root, message, isStreaming) {
  paintProse($(".prose", root), message, isStreaming);
  renderExtras(root, message);
  updateAssistantMeta(root, message, isStreaming);
}

function placeComposer(empty) {
  const target = empty ? el.heroSlot : el.composerSlot;
  const hadFocus = document.activeElement === el.input;
  if (el.composer.parentElement !== target) target.appendChild(el.composer);
  el.main.classList.toggle("empty", empty);
  if (hadFocus) el.input.focus();
}

function renderConversation() {
  const conv = active();
  const empty = !conv || conv.messages.length === 0;
  placeComposer(empty);
  el.welcome.hidden = !empty;
  el.chatTitle.textContent = conv?.title || "New chat";
  renderDocChips();
  el.messages.innerHTML = "";
  if (empty) return;
  for (const message of conv.messages) el.messages.appendChild(messageEl(message));
  syncRegenerateControls();
  scrollToBottom(true);
}

function nearBottom() {
  return el.scroller.scrollHeight - el.scroller.scrollTop - el.scroller.clientHeight < 140;
}

function scrollToBottom(force = false) {
  if (force || nearBottom()) el.scroller.scrollTop = el.scroller.scrollHeight;
}

/* ── generation ──────────────────────────────────────────── */
function setStatus(state, text) {
  el.statusChip.dataset.state = state;
  el.statusText.textContent = text;
}

function syncRegenerateControls() {
  const messages = active()?.messages || [];
  const latest = messages.at(-1);
  const retry = !streaming && !documentSendBlock(active()) && latest?.role === "assistant" && messages.at(-2)?.role === "user"
    ? latest.id : null;
  for (const button of el.messages.querySelectorAll('[data-action="regenerate"]')) {
    button.hidden = button.closest(".msg")?.dataset.id !== retry;
  }
}

function setStreamingUI(isStreaming) {
  el.stopBtn.hidden = !isStreaming;
  el.sendBtn.hidden = isStreaming;
  if (isStreaming) setStatus("working", "Working");
  else setStatus(health.status === "error" ? "error" : health.status === "ready" ? "ready" : "loading",
    health.status === "error" ? "Error" : health.status === "ready" ? "Ready" : "Loading");
  syncRegenerateControls();
  updateComposerState();
}

function documentSendBlock(conv) {
  if (pendingUploads.has(conv?.id)) return "Finishing document uploads before sending.";
  const excess = (conv?.documents?.length || 0) - maxChatDocuments;
  return excess > 0
    ? `Remove ${excess} attachment${excess === 1 ? "" : "s"} to send (limit: ${maxChatDocuments}).`
    : "";
}

function updateComposerState() {
  const conv = active();
  const hasText = el.input.value.trim().length > 0;
  const block = documentSendBlock(conv);
  el.contextNotice.hidden = !hasLimitedChatHistory(conv?.messages || [], maxChatMessages);
  const full = (conv?.documents?.length || 0) >= maxChatDocuments;
  el.attachBtn.disabled = full || pendingUploads.has(conv?.id);
  el.attachBtn.title = full ? `This chat has reached its ${maxChatDocuments}-attachment limit` : "Attach a document";
  el.sendBtn.disabled = !hasText || !!streaming || !ready || !!block;
  el.hint.toggleAttribute("data-attachment-notice", !!block || full);
  if (block) el.hint.textContent = block;
  else if (full) el.hint.textContent = `Remove an attachment to add another (limit: ${maxChatDocuments}).`;
  else if (health.status === "error") el.hint.textContent = "The model failed to load — see Settings.";
  else if (!ready) el.hint.textContent = "Loading the model — this takes a few seconds.";
  else el.hint.textContent = "Enter to send · Shift + Enter for a new line";
}

function titleFrom(text) {
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length > 46 ? `${flat.slice(0, 46)}…` : flat || "New chat";
}

async function send(rawText) {
  const content = String(rawText || "").trim();
  if (!content || streaming) return;
  if (!ready) {
    toast(health.status === "error" ? "The model is not available." : "The model is still loading…");
    return;
  }

  const block = documentSendBlock(active());
  if (block) {
    toast(block);
    return;
  }
  const conv = ensureConversation();
  composerDrafts.delete(conv.id);
  conv.messages.push({ id: uid(), role: "user", content });
  if (conv.title === "New chat") conv.title = titleFrom(content);
  conv.updatedAt = Date.now();
  saveConversations();
  renderSidebar();
  renderConversation();

  el.input.value = "";
  autosize();
  updateComposerState();
  el.input.focus();

  await streamReply(conv);
}

async function streamReply(conv) {
  if (conv.documents?.length) conv.usedDocuments = true;
  const history = chatRequestHistory(conv.messages, maxChatMessages);

  const assistant = {
    id: uid(),
    role: "assistant",
    content: "",
    reasoning: "",
    tools: [],
    sources: null,
    stats: null,
    error: null,
    pending: true,
  };
  conv.messages.push(assistant);
  // Save the prompt, pending reply and document privacy marker before any request.
  saveConversations({ immediate: true });
  const root = messageEl(assistant);
  el.messages.appendChild(root);
  paintAssistant(root, assistant, true);
  scrollToBottom(true);

  const controller = new AbortController();
  const startedAt = performance.now();
  streaming = { controller, convId: conv.id, msgId: assistant.id };
  setStreamingUI(true);

  let pendingPaint = null;
  let lastPaint = 0;
  let serverError = null;
  const paint = () => {
    paintAssistant(root, assistant, true);
    scrollToBottom();
  };
  const schedulePaint = () => {
    const now = performance.now();
    if (now - lastPaint > 45) {
      lastPaint = now;
      paint();
    } else if (!pendingPaint) {
      pendingPaint = setTimeout(() => {
        pendingPaint = null;
        lastPaint = performance.now();
        paint();
      }, 50);
    }
  };
  const onDelta = (text) => {
    if (!text) return;
    assistant.content += text;
    schedulePaint();
  };
  const onReasoning = (text) => {
    if (!text) return;
    assistant.reasoning += text;
    schedulePaint();
  };

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        messages: history,
        system: conv.system || settings.system || defaultSystem,
        temperature: settings.temperature,
        top_p: settings.top_p,
        top_k: settings.top_k,
        min_p: settings.min_p,
        max_new_tokens: settings.max_new_tokens,
        thinking: !!settings.thinking,
        tools: !!settings.tools,
        web: webEnabled(conv),
        documents: conv.documents || [],
      }),
    });
    if (!response.ok || !response.body) {
      throw await chatResponseError(response);
    }

    await readSSE(response.body, (event, data) => {
      if (event === "delta") onDelta(data.text || "");
      else if (event === "reasoning") onReasoning(data.text || "");
      else if (event === "sources") {
        assistant.sources = data.sources || [];
        renderExtras(root, assistant);
      } else if (event === "web_sources") {
        assistant.webSources = data.sources || [];
        assistant.webProvider = data.provider;
        renderExtras(root, assistant);
      } else if (event === "tool_call") {
        assistant.tools.push({
          id: data.id,
          name: data.name,
          arguments: data.arguments || "",
          result: null,
        });
        renderExtras(root, assistant);
        setStatus("working", data.name ? `Running ${data.name}` : "Running a tool");
      } else if (event === "tool_result") {
        const tool =
          assistant.tools.find((item) => item.id === data.id) ||
          assistant.tools[assistant.tools.length - 1];
        if (tool) tool.result = data.result;
        renderExtras(root, assistant);
        setStatus("working", "Working");
      } else if (event === "done") {
        assistant.stats = data;
      } else if (event === "error") {
        serverError = data.message || "Unknown error";
      } else if (event === "notice") {
        toast(data.message || "");
      }
    });
    if (!assistant.stats && !serverError) {
      serverError = "The stream ended before the reply finished. You can regenerate it.";
    }
  } catch (error) {
    if (error.name === "AbortError") {
      assistant.stats = { ...(assistant.stats || {}), cancelled: true, seconds: (performance.now() - startedAt) / 1000 };
    } else {
      assistant.error = error instanceof TypeError
        ? "Couldn't reach Graile. Check that the local server is running and try again."
        : (error.message || "Graile couldn’t finish this reply.");
      assistant.errorCode = error.code || null;
    }
  } finally {
    if (pendingPaint) clearTimeout(pendingPaint);
    assistant.pending = false;
    streaming = null;
    if (serverError && !assistant.stats?.cancelled) assistant.error = serverError;
    if (!assistant.error && !assistant.stats?.cancelled && assistant.stats?.finish_reason !== "length" && !assistant.content && !assistant.tools.length && !assistant.reasoning) {
      assistant.error = "The model produced no output. Try rephrasing, or lower the temperature.";
    }
    paintAssistant(root, assistant, false);
    if (assistant.stats && assistant.stats.tokens_per_second) {
      el.stats.textContent = `${assistant.stats.completion_tokens} tokens · ${assistant.stats.tokens_per_second} tok/s`;
    }
    conv.updatedAt = Date.now();
    saveConversations({ immediate: true });
    renderSidebar();
    setStreamingUI(false);
    el.input.focus();
  }
}

function stopGeneration() {
  if (streaming) streaming.controller.abort();
}

function regenerate(messageId) {
  if (streaming) return;
  const conv = active();
  const latest = conv?.messages.at(-1);
  if (!latest || latest.id !== messageId || latest.role !== "assistant" || conv.messages.at(-2)?.role !== "user") return;
  if (documentSendBlock(conv)) return;
  if (!ready) {
    toast("The local model isn’t ready. Try again once it loads.");
    return;
  }
  conv.messages.pop();
  renderConversation();
  streamReply(conv);
}

async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied to clipboard");
    if (button) {
      const label = $("span", button);
      const previous = label ? label.textContent : null;
      if (label) label.textContent = "Copied";
      setTimeout(() => { if (label) label.textContent = previous; }, 1400);
    }
  } catch {
    toast("Clipboard is unavailable in this browser");
  }
}

/* ── export / rename / delete ────────────────────────────── */
function exportConversation() {
  const conv = active();
  if (!conv || !conv.messages.length) {
    toast("Nothing to export yet");
    return;
  }
  const blob = new Blob([conversationMarkdown(conv)], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${(conv.title || "graile-chat").replace(/[^\w\- ]+/g, "").trim() || "graile-chat"}.md`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function startRename() {
  const conv = active();
  if (!conv) return;
  const heading = el.chatTitle;
  const input = document.createElement("input");
  input.className = "title-input";
  input.value = conv.title || "New chat";
  input.setAttribute("aria-label", "Chat title");
  heading.replaceWith(input);
  input.focus();
  input.select();

  let done = false;
  const commit = (save) => {
    if (done) return;
    done = true;
    if (save) {
      const value = input.value.trim();
      conv.title = value || "New chat";
      conv.updatedAt = Date.now();
      saveConversations();
      renderSidebar();
    }
    input.replaceWith(heading);
    heading.textContent = conv.title;
  };

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); commit(true); }
    else if (event.key === "Escape") { event.preventDefault(); commit(false); }
  });
  input.addEventListener("blur", () => commit(true));
}

function deleteActiveConversation() {
  const conv = active();
  if (conv) deleteConversation(conv.id);
}

/* ── settings ────────────────────────────────────────────── */
function currentPersona() {
  const conv = active();
  const system = conv?.system || settings.system || defaultSystem;
  return presets.find((preset) => preset.prompt === system) || null;
}

function renderPresets() {
  const current = active()?.system || settings.system || defaultSystem;
  el.presets.innerHTML = "";
  for (const preset of presets) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "preset";
    button.textContent = preset.label;
    button.dataset.prompt = preset.prompt;
    button.setAttribute("aria-pressed", String(preset.prompt === current));
    el.presets.appendChild(button);
  }
}

function syncSettingsUI() {
  const conv = active();
  el.systemPrompt.value = conv?.system || settings.system || defaultSystem;
  el.temperature.value = String(settings.temperature);
  el.temperatureValue.textContent = Number(settings.temperature).toFixed(2);
  el.topP.value = String(settings.top_p);
  el.topPValue.textContent = Number(settings.top_p).toFixed(2);
  el.maxTokens.value = String(settings.max_new_tokens);
  el.maxTokensValue.textContent = String(settings.max_new_tokens);
  el.topK.value = String(settings.top_k ?? 40);
  el.topKValue.textContent = String(settings.top_k ?? 40);
  el.minP.value = String(settings.min_p ?? 0.05);
  el.minPValue.textContent = Number(settings.min_p ?? 0.05).toFixed(2);
  if (!health.capabilities?.thinking && settings.thinking) {
    settings.thinking = false;
    saveSettings();
  }
  el.thinkingDefault.checked = !!settings.thinking;
  el.thinkingDefault.disabled = !health.capabilities?.thinking;
  el.toolsDefault.checked = !!settings.tools;
  el.webDefault.checked = !!settings.web;
  el.webDefault.disabled = !health.capabilities?.web;
  renderPresets();
  updatePersonaChip();
  updateCapabilityChips();
  renderDocumentList();
}

function updatePersonaChip() {
  const persona = currentPersona();
  el.personaChipLabel.textContent = persona ? persona.label : "Custom";
}

function updateModelChip() {
  const name = health.label || shortModel(health.model);
  el.modelChipLabel.textContent =
    health.status === "ready" ? name : health.status === "error" ? "Model error" : "Loading model…";
  el.modelChip.title = health.status === "ready"
    ? `${name} · ${health.quant || ""} · ${health.context_tokens || ""} context`
    : "Switch model";
}

function renderModelInfo() {
  el.modelInfo.innerHTML = "";
  const left = document.createElement("div");
  left.className = "model-name";
  left.textContent = health.status === "ready" ? health.label || shortModel(health.model) : "Loading…";
  const right = document.createElement("div");
  right.className = "model-meta";
  right.textContent = health.status === "ready"
    ? `${health.backend || "local"} · ${health.quant || health.dtype} · ${health.threads} threads · ${health.context_tokens} ctx`
    : health.status === "error"
      ? health.error || "The model failed to load"
      : "Waiting for the model to load";
  el.modelInfo.append(left, right);
}

function hasDocumentContext(conv) {
  return !!(conv?.documents?.length || conv?.usedDocuments ||
    conv?.messages?.some((message) => message.sources?.length));
}

function webEnabled(conv = active()) {
  return !!(settings.web && settings.tools && health.capabilities?.web && !hasDocumentContext(conv));
}

function updateCapabilityChips() {
  const canThink = !!health.capabilities?.thinking;
  el.thinkChip.setAttribute("aria-pressed", String(!!settings.thinking));
  el.thinkChip.disabled = !canThink;
  el.thinkChip.title = canThink ? "" : "This model does not support thinking";
  el.toolsChip.setAttribute("aria-pressed", String(!!settings.tools));
  const webNote = webEnabled() ? "Web on · Queries may be sent online"
    : !health.capabilities?.web ? "Web unavailable"
    : hasDocumentContext(active()) ? "Web off · Document chat"
    : !settings.tools ? "Web off · Tools are off"
    : "Web off · Local chat";
  if (el.webNotice.textContent !== webNote) el.webNotice.textContent = webNote;
}

function formatSize(mb) {
  if (!mb) return "";
  return mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${Math.round(mb)} MB`;
}

function renderDocChips() {
  const conv = active();
  updateCapabilityChips();
  const ids = conv?.documents || [];
  const byId = new Map(documents.map((doc) => [doc.id, doc]));
  el.docChips.innerHTML = "";
  el.docChips.hidden = ids.length === 0;
  for (const id of ids) {
    const doc = byId.get(id);
    const chip = document.createElement("span");
    chip.className = "doc-chip";
    chip.innerHTML =
      '<svg class="icon"><use href="#i-file"/></svg><span class="name"></span>' +
      '<button type="button" aria-label="Remove attachment"><svg class="icon"><use href="#i-x"/></svg></button>';
    $(".name", chip).textContent = doc?.name || "Unavailable attachment";
    if (!doc) chip.title = "The local index did not return this attachment.";
    $("button", chip).dataset.docRemove = id;
    el.docChips.appendChild(chip);
  }
  updateComposerState();
  syncRegenerateControls();
}

function renderDocumentList() {
  if (!el.documentList) return;
  el.documentList.innerHTML = "";
  if (!documents.length) {
    const empty = document.createElement("p");
    empty.className = "field-hint";
    empty.textContent = "No documents yet. Attach a file from the composer.";
    el.documentList.appendChild(empty);
    return;
  }
  for (const doc of documents) {
    const row = document.createElement("div");
    row.className = "document-item";
    row.innerHTML =
      '<svg class="icon"><use href="#i-file"/></svg><span class="doc-name"></span>' +
      '<span class="doc-meta"></span>' +
      '<button type="button" aria-label="Delete document"><svg class="icon"><use href="#i-trash"/></svg></button>';
    $(".doc-name", row).textContent = doc.name;
    $(".doc-meta", row).textContent = `${doc.chunks} chunk${doc.chunks === 1 ? "" : "s"}`;
    const remove = $("button", row);
    remove.dataset.docDelete = doc.id;
    remove.disabled = documentDeletes.has(doc.id);
    el.documentList.appendChild(row);
  }
}

async function fetchDocuments() {
  try {
    const response = await fetch("/api/documents", { cache: "no-store" });
    if (response.ok) {
      const data = await response.json();
      documents = data.documents || [];
    }
  } catch { /* library is optional */ }
  renderDocumentList();
  renderDocChips();
}

async function uploadFiles(fileList) {
  const chosen = Array.from(fileList || []);
  if (!chosen.length) return;
  const conv = ensureConversation();
  if (pendingUploads.has(conv.id)) {
    el.fileInput.value = "";
    toast("Wait for the current attachments to finish.");
    return;
  }
  const available = Math.max(0, maxChatDocuments - conv.documents.length);
  const files = chosen.slice(0, Math.min(MAX_UPLOAD_BATCH, available));
  pendingUploads.add(conv.id);
  updateComposerState();
  syncRegenerateControls();
  try {
    for (const file of files) {
      if (!conversations.includes(conv)) break;
      const form = new FormData();
      form.append("file", file);
      try {
        const response = await fetch("/api/documents", { method: "POST", body: form });
        if (!response.ok) {
          const detail = await response.text().catch(() => "");
          throw new Error(detail.slice(0, 160) || `HTTP ${response.status}`);
        }
        const doc = await response.json();
        documents = [doc, ...documents.filter((item) => item.id !== doc.id)];
        if (!conv.documents.includes(doc.id)) conv.documents.push(doc.id);
        saveConversations();
        renderSidebar();
        toast(`Attached ${doc.name}`);
      } catch (error) {
        toast(`Could not attach ${file.name}: ${error.message}`, 5000);
      }
    }
    const skipped = chosen.length - files.length;
    if (skipped) {
      const reason = available <= MAX_UPLOAD_BATCH
        ? `This chat allows up to ${maxChatDocuments} attachments.`
        : `Choose up to ${MAX_UPLOAD_BATCH} files at a time.`;
      toast(`${skipped} file${skipped === 1 ? "" : "s"} not attached. ${reason}`, 5000);
    }
  } finally {
    pendingUploads.delete(conv.id);
    el.fileInput.value = "";
    renderDocumentList();
    renderDocChips();
  }
}

async function deleteDocument(button) {
  const id = button.dataset.docDelete;
  if (documentDeletes.has(id)) return;
  documentDeletes.add(id);
  button.disabled = true;
  let deleted;
  try {
    const response = await fetch(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!response.ok) throw new Error("Delete request failed");
    ({ deleted } = await response.json());
    if (typeof deleted !== "boolean") throw new Error("Invalid delete response");
  } catch {
    toast("Could not remove the document. Try again.", 5000);
    return;
  } finally {
    documentDeletes.delete(id);
    for (const item of el.documentList.querySelectorAll("[data-doc-delete]")) {
      if (item.dataset.docDelete === id) item.disabled = false;
    }
  }
  // The API returns false if the document was already absent.
  documents = documents.filter((doc) => doc.id !== id);
  for (const conv of conversations) {
    conv.documents = (conv.documents || []).filter((docId) => docId !== id);
  }
  saveConversations({ immediate: true });
  renderDocumentList();
  renderDocChips();
  toast(deleted ? "Document removed" : "Document was already removed");
}

async function fetchModels() {
  try {
    const response = await fetch("/api/models", { cache: "no-store" });
    if (!response.ok) return;
    const data = await response.json();
    models = data.models || [];
    renderModels();
  } catch { /* model list is optional */ }
}

function renderModels() {
  if (!el.modelList) return;
  el.modelList.innerHTML = "";
  if (!models.length) {
    const empty = document.createElement("p");
    empty.className = "field-hint";
    empty.textContent = "No models found.";
    el.modelList.appendChild(empty);
    return;
  }
  for (const model of models) {
    const row = document.createElement("div");
    row.className = `model-row${model.current ? " current" : ""}`;
    row.innerHTML =
      '<div class="model-row-main"><div class="model-row-title"><span class="model-name"></span></div>' +
      '<div class="model-row-meta"></div></div><div class="model-actions"></div>';
    const title = $(".model-row-title", row);
    $(".model-name", row).textContent = model.label;
    if (model.current) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = "Current";
      title.appendChild(tag);
    }
    const progress = model.progress;
    let meta = `${model.quant} · ${model.context.toLocaleString()} ctx · ${formatSize(model.size_mb)}`;
    if (progress?.status === "downloading") {
      meta = `Downloading… ${progress.percent || 0}% of ${formatSize(model.size_mb)}`;
    } else if (progress?.status === "error") {
      meta = "Download failed. Choose Retry to try again.";
    } else if (!model.installed) {
      meta += " · not installed";
    }
    $(".model-row-meta", row).textContent = meta;

    if (progress?.status === "downloading") {
      const bar = document.createElement("div");
      bar.className = "model-progress";
      const fill = document.createElement("span");
      fill.style.width = `${progress.percent || 0}%`;
      bar.appendChild(fill);
      $(".model-row-main", row).appendChild(bar);
    }

    const actions = $(".model-actions", row);
    if (model.current) {
      const button = document.createElement("button");
      button.type = "button";
      button.disabled = true;
      button.textContent = "In use";
      actions.appendChild(button);
    } else if (model.kind === "embed" && model.installed) {
      const button = document.createElement("button");
      button.type = "button";
      button.disabled = true;
      button.textContent = "Embeddings";
      actions.appendChild(button);
    } else if (model.installed) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "primary";
      button.textContent = "Use";
      button.addEventListener("click", () => activateModel(model.id));
      actions.appendChild(button);
    } else if (progress?.status !== "downloading") {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = progress?.status === "error" ? "Retry" : "Download";
      button.addEventListener("click", () => downloadModel(model.id));
      actions.appendChild(button);
    }
    el.modelList.appendChild(row);
  }
}

async function openModelDialog() {
  el.modelDialog.hidden = false;
  el.modelClose.focus();
  await fetchModels();
  if (models.some((model) => model.progress?.status === "downloading")) pollModels();
}

function closeModelDialog() {
  el.modelDialog.hidden = true;
  if (modelPollTimer) {
    clearInterval(modelPollTimer);
    modelPollTimer = null;
  }
}

function pollModels() {
  if (modelPollTimer) clearInterval(modelPollTimer);
  modelPollTimer = setInterval(async () => {
    const pending = models.filter((model) => model.progress?.status === "downloading").map((model) => model.id);
    await fetchModels();
    const ended = models.filter((model) => pending.includes(model.id) && model.progress?.status !== "downloading");
    if (!el.modelDialog.hidden && ended.some((model) => model.progress?.status === "error")) {
      toast("Model download failed. You can retry.", 5000);
    } else if (!el.modelDialog.hidden && ended.some((model) => model.installed)) {
      toast("Model downloaded");
    }
    if (!models.some((model) => model.progress?.status === "downloading")) {
      clearInterval(modelPollTimer);
      modelPollTimer = null;
    }
  }, 1500);
}

async function downloadModel(id) {
  try {
    const response = await fetch(`/api/models/${id}/download`, { method: "POST" });
    if (!response.ok) throw new Error((await response.text()).slice(0, 160));
    await fetchModels();
    const model = models.find((entry) => entry.id === id);
    if (model?.progress?.status === "error") {
      toast("Model download failed. You can retry.", 5000);
    } else if (model?.installed) {
      toast("Model downloaded");
    } else {
      toast("Download started");
    }
    if (models.some((entry) => entry.progress?.status === "downloading")) pollModels();
  } catch (error) {
    toast(`Download failed: ${error.message}`, 5000);
  }
}

async function activateModel(id) {
  try {
    toast("Switching model…", 5000);
    const response = await fetch(`/api/models/${id}/activate`, { method: "POST" });
    if (!response.ok) throw new Error((await response.text()).slice(0, 160));
    closeModelDialog();
    health = { status: "loading", model: id };
    ready = false;
    updateComposerState();
    pollHealth();
    await fetchModels();
    toast("Model switched");
  } catch (error) {
    toast(`Could not switch model: ${error.message}`, 5000);
  }
}

function applySystemPrompt(prompt) {
  const conv = active();
  if (conv) conv.system = prompt;
  settings.system = prompt;
  saveConversations();
  saveSettings();
  renderPresets();
  updatePersonaChip();
}

function openSettings() {
  closeSidebar();
  syncSettingsUI();
  renderModelInfo();
  fetchDocuments();
  el.modal.hidden = false;
  el.modalClose.focus();
}

function closeSettings() {
  el.modal.hidden = true;
}

/* ── sidebar drawer ──────────────────────────────────────── */
const compactSidebar = window.matchMedia("(max-width: 940px)");
function syncSidebar() {
  const compact = compactSidebar.matches;
  const open = compact && el.sidebar.classList.contains("open");
  if (!compact) el.sidebar.classList.remove("open");
  el.sidebar.inert = compact && !open;
  el.main.inert = open;
  el.scrim.hidden = !open;
  el.menuBtn.setAttribute("aria-expanded", String(open));
}
function openSidebar() {
  if (!compactSidebar.matches) return;
  el.sidebar.classList.add("open");
  syncSidebar();
  el.newChat.focus();
}
function closeSidebar() {
  const hadFocus = el.sidebar.contains(document.activeElement);
  el.sidebar.classList.remove("open");
  syncSidebar();
  if (compactSidebar.matches && hadFocus) el.menuBtn.focus();
}

/* ── toast ───────────────────────────────────────────────── */
let toastTimer = null;
function toast(message, duration = 2400) {
  el.toast.textContent = message;
  el.toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.remove("show"), duration);
}

/* ── health ──────────────────────────────────────────────── */
function shortModel(id) {
  return String(id || "model").split("/").pop();
}

async function pollHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    const data = await response.json();
    health = data;
    ready = data.status === "ready";
    if (!streaming) {
      setStatus(data.status, data.status === "ready" ? "Ready" : data.status === "error" ? "Error" : "Loading");
    }
    updateModelChip();
    updateCapabilityChips();
    if (el.webDefault) el.webDefault.disabled = !data.capabilities?.web;
    if (!el.modal.hidden) renderModelInfo();
    if (data.status === "error") toast(data.error || "The model failed to load", 6000);
    if (data.status === "loading") setTimeout(pollHealth, 1200);
  } catch {
    health = {};
    ready = false;
    updateCapabilityChips();
    el.webDefault.disabled = true;
    setStatus("error", "Offline");
    el.modelChipLabel.textContent = "Unavailable";
    setTimeout(pollHealth, 3000);
  }
  updateComposerState();
}

async function loadConfig() {
  try {
    const response = await fetch("/api/config");
    const config = await response.json();
    if (Number.isSafeInteger(config.max_chat_messages) && config.max_chat_messages > 0) {
      maxChatMessages = config.max_chat_messages;
      updateComposerState();
    }
    if (Number.isSafeInteger(config.max_chat_documents) && config.max_chat_documents > 0) {
      maxChatDocuments = config.max_chat_documents;
      updateComposerState();
      syncRegenerateControls();
    }
    presets = config.presets || [];
    defaultSystem = config.default_system || "";
    if (Array.isArray(config.models)) models = config.models;
    const legacyPersona = (text) =>
      !text ||
      /^You are Ember,/.test(text) ||
      text.startsWith(
        "You are Graile, a concise and friendly AI assistant running locally on the user's computer.",
      );
    if (legacyPersona(settings.system)) settings.system = defaultSystem;
    for (const conv of conversations) {
      if (legacyPersona(conv.system)) conv.system = defaultSystem;
    }
    saveSettings();
    saveConversations();
    syncSettingsUI();
  } catch { /* defaults are fine */ }
}

/* ── composer ────────────────────────────────────────────── */
function autosize() {
  el.input.style.height = "auto";
  el.input.style.height = `${Math.min(el.input.scrollHeight, 200)}px`;
}

function newChat() {
  if (streaming) {
    toast("Wait for the current reply to finish");
    return;
  }
  const current = active();
  if (current && current.messages.length === 0) {
    closeSidebar();
    el.input.focus();
    return;
  }
  rememberComposerDraft();
  createConversation();
  renderSidebar();
  renderConversation();
  restoreComposerDraft();
  syncSettingsUI();
  closeSidebar();
  el.input.focus();
}

function bindEvents() {
  el.composerForm = $("#composer-form");
  el.composerForm.addEventListener("submit", (event) => {
    event.preventDefault();
    send(el.input.value);
  });

  el.input.addEventListener("input", () => {
    autosize();
    updateComposerState();
  });

  el.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      send(el.input.value);
    }
  });

  el.newChat.addEventListener("click", newChat);
  el.railNew.addEventListener("click", newChat);
  el.railSearch.addEventListener("click", () => {
    openSidebar();
    el.search.focus();
    el.search.select();
  });

  el.search.addEventListener("input", renderSidebar);
  const searchBox = el.search.closest(".search-box");
  if (searchBox) searchBox.dataset.kbd = /Mac|iPhone|iPad/.test(navigator.userAgent) ? "\u2318K" : "Ctrl K";

  el.scroller.addEventListener("scroll", () => {
    el.topbar.classList.toggle("is-scrolled", el.scroller.scrollTop > 6);
  }, { passive: true });

  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      openSidebar();
      el.search.focus();
      el.search.select();
      return;
    }
  });

  el.convList.addEventListener("click", (event) => {
    const row = event.target.closest(".conv");
    if (!row) return;
    const action = event.target.closest("[data-action]")?.dataset.action;
    if (action === "delete") deleteConversation(row.dataset.id);
    else selectConversation(row.dataset.id);
  });

  el.messages.addEventListener("click", (event) => {
    const copyCode = event.target.closest(".copy-code");
    if (copyCode) {
      const code = copyCode.closest(".code")?.querySelector("pre code");
      if (code) copyText(code.textContent, copyCode);
      return;
    }
    const actionButton = event.target.closest("[data-action]");
    if (!actionButton) return;
    const article = actionButton.closest(".msg");
    const conv = active();
    const message = conv?.messages.find((m) => m.id === article?.dataset.id);
    if (!message) return;
    if (actionButton.dataset.action === "copy") copyText(message.content);
    if (actionButton.dataset.action === "regenerate") regenerate(message.id);
    if (actionButton.dataset.action === "edit-prompt" && !streaming) {
      const previous = conv.messages[conv.messages.indexOf(message) - 1];
      if (previous?.role !== "user") return;
      if (el.input.value.trim()) {
        toast("Your current draft is still here. Clear it before restoring the previous prompt.");
      } else {
        el.input.value = previous.content;
        el.input.dispatchEvent(new Event("input"));
      }
      el.input.focus();
    }
  });

  el.stopBtn.addEventListener("click", stopGeneration);
  el.exportBtn.addEventListener("click", exportConversation);
  el.exportUnsaved.addEventListener("click", exportConversation);
  el.themeBtn.addEventListener("click", toggleTheme);
  el.settingsBtn.addEventListener("click", openSettings);
  el.webNotice.addEventListener("click", () => {
    openSettings();
    if (!el.webDefault.disabled) el.webDefault.focus();
  });
  el.settingsBtn2.addEventListener("click", openSettings);
  el.avatar.addEventListener("click", openSettings);
  el.modelChip.addEventListener("click", openModelDialog);
  el.personaChip.addEventListener("click", openSettings);
  el.modalClose.addEventListener("click", closeSettings);
  el.modelClose.addEventListener("click", closeModelDialog);
  el.modelDialog.addEventListener("click", (event) => {
    if (event.target === el.modelDialog) closeModelDialog();
  });
  el.manageModels.addEventListener("click", () => {
    closeSettings();
    openModelDialog();
  });
  el.attachBtn.addEventListener("click", () => el.fileInput.click());
  el.fileInput.addEventListener("change", () => uploadFiles(el.fileInput.files));
  el.docChips.addEventListener("click", (event) => {
    const button = event.target.closest("[data-doc-remove]");
    if (!button) return;
    const conv = active();
    if (!conv) return;
    conv.documents = (conv.documents || []).filter((id) => id !== button.dataset.docRemove);
    saveConversations();
    renderDocChips();
  });
  el.documentList.addEventListener("click", (event) => {
    const button = event.target.closest("[data-doc-delete]");
    if (button) deleteDocument(button);
  });
  el.thinkChip.addEventListener("click", () => {
    if (!health.capabilities?.thinking) return;
    settings.thinking = !settings.thinking;
    saveSettings();
    updateCapabilityChips();
  });
  el.toolsChip.addEventListener("click", () => {
    settings.tools = !settings.tools;
    saveSettings();
    updateCapabilityChips();
  });
  el.themeChoice.addEventListener("click", (event) => {
    const button = event.target.closest("[data-theme-choice]");
    if (button) setThemeChoice(button.dataset.themeChoice);
  });
  el.modal.addEventListener("click", (event) => { if (event.target === el.modal) closeSettings(); });

  compactSidebar.addEventListener("change", syncSidebar);
  syncSidebar();
  el.menuBtn.addEventListener("click", openSidebar);
  el.scrim.addEventListener("click", closeSidebar);

  el.moreBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    el.moreMenu.hidden = !el.moreMenu.hidden;
  });
  el.moreMenu.addEventListener("click", (event) => {
    const action = event.target.closest("[data-menu]")?.dataset.menu;
    if (!action) return;
    el.moreMenu.hidden = true;
    if (action === "rename") startRename();
    if (action === "export") exportConversation();
    if (action === "delete") deleteActiveConversation();
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".menu-anchor")) el.moreMenu.hidden = true;
  });

  el.suggestions.addEventListener("click", (event) => {
    const suggestion = event.target.closest(".suggestion");
    if (suggestion) send(suggestion.dataset.prompt);
  });

  el.presets.addEventListener("click", (event) => {
    const preset = event.target.closest(".preset");
    if (!preset) return;
    applySystemPrompt(preset.dataset.prompt);
    el.systemPrompt.value = preset.dataset.prompt;
  });

  el.systemPrompt.addEventListener("change", () => {
    applySystemPrompt(el.systemPrompt.value.trim() || defaultSystem);
  });

  el.temperature.addEventListener("input", () => {
    settings.temperature = Number(el.temperature.value);
    el.temperatureValue.textContent = settings.temperature.toFixed(2);
    saveSettings();
  });
  el.topP.addEventListener("input", () => {
    settings.top_p = Number(el.topP.value);
    el.topPValue.textContent = settings.top_p.toFixed(2);
    saveSettings();
  });
  el.maxTokens.addEventListener("input", () => {
    settings.max_new_tokens = Number(el.maxTokens.value);
    el.maxTokensValue.textContent = String(settings.max_new_tokens);
    saveSettings();
  });
  el.topK.addEventListener("input", () => {
    settings.top_k = Number(el.topK.value);
    el.topKValue.textContent = String(settings.top_k);
    saveSettings();
  });
  el.minP.addEventListener("input", () => {
    settings.min_p = Number(el.minP.value);
    el.minPValue.textContent = settings.min_p.toFixed(2);
    saveSettings();
  });
  el.thinkingDefault.addEventListener("change", () => {
    settings.thinking = el.thinkingDefault.checked;
    saveSettings();
    updateCapabilityChips();
  });
  el.toolsDefault.addEventListener("change", () => {
    settings.tools = el.toolsDefault.checked;
    saveSettings();
    updateCapabilityChips();
  });
  el.webDefault.addEventListener("change", () => {
    settings.web = el.webDefault.checked;
    saveSettings();
    updateCapabilityChips();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (!el.moreMenu.hidden) el.moreMenu.hidden = true;
    else if (!el.modelDialog.hidden) closeModelDialog();
    else if (!el.modal.hidden) closeSettings();
    else if (el.sidebar.classList.contains("open")) closeSidebar();
    else if (streaming) stopGeneration();
  });

  window.addEventListener("beforeunload", (event) => {
    if (streaming) {
      event.preventDefault();
      event.returnValue = "";
    }
  });
}

/* ── boot ────────────────────────────────────────────────── */
loadState();
applyTheme();
if (!conversations.length) createConversation();
else activeId = [...conversations].sort((a, b) => b.updatedAt - a.updatedAt)[0].id;

bindEvents();
renderSidebar();
renderConversation();
syncSettingsUI();
autosize();
updateComposerState();
updateModelChip();
pollHealth();
loadConfig();
fetchDocuments();
