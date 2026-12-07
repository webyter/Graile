# Graile

A local AI chat app with streamed replies, browser-local chat history, Markdown
and code blocks, and optional document search.

## Start on Linux

Run these commands from the project directory. The bootstrap expects an
Ubuntu-compatible x86-64 machine with Python, curl and tar.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./scripts/run.sh
```

Open `http://127.0.0.1:12000`. The default backend is llama.cpp. First-time
bootstrap downloads a CPU runtime, Qwen3 4B Instruct (about 2.5 GB), and the
Nomic embedding model (about 140 MB). Allow extra space for the downloads.
Check `/api/health` if the chat is still loading.

### Reuse models you already have

Skip bootstrap only if the runtime and chat model are already installed:

```sh
GRAILE_SKIP_BOOTSTRAP=1 \
GRAILE_LLAMA_SERVER=/absolute/path/to/llama-server \
GRAILE_MODEL=/absolute/path/to/model.gguf \
./scripts/run.sh
```

For a split GGUF, point at the first shard and leave the other shards alongside
it. Set `PORT` to change the port. Set `GRAILE_MODELS_DIR` to point at a model
directory and `GRAILE_DATA_DIR` to choose where the document index is stored.
Chat can run without an embedding model; document indexing cannot.

## Data and network

The server binds to loopback by default. Chat history stays in this browser's
local storage and isn't automatically trimmed. If storage is blocked or full,
Graile shows a warning and lets you export the current chat before closing or
reloading the tab. The last successful save remains intact if a later save
fails. If another tab has already changed saved chat history, Graile warns
that this tab cannot save over it. Export unsaved chats before reloading.
Unsent drafts are kept separately per chat in the open tab and are
not saved across page reloads. Indexed document text and vectors are stored
in local SQLite.
Bootstrap and model downloads require an internet connection. Normal chat
uses a local model. New browser profiles start with Chat Tools and Web enabled;
Graile preserves explicitly disabled settings when upgrading old profiles.
The status below the composer shows whether chat can use web tools. Model inference
is local, but with Tools and Web enabled Graile can send search queries or request
public pages online. Click the Web status to open Settings and turn Web off, or
set `GRAILE_ALLOW_WEB=0` at launch to disable web tools on the server.
Do not expose this unauthenticated server to the internet.

If the local index cannot find a saved attachment, its composer chip still
lets you remove it from the chat. A chat that has already used a document
keeps Web off even after an attachment is removed.

## Chat tools

With Chat Tools on, Graile calculates plain expressions and percentage-of
questions locally. A supported calculation that asks for only the number
returns the result directly. A small logic checker can also answer standalone
yes/no entailment questions made of simple “all,” “some,” and “no” premises.
It does not handle general reasoning or contradictory premises. Simple
calendar-day offsets can also return an exact ISO date without sampling.
For explicit JSON-only requests, a single complete code fence around a valid
JSON object is removed; invalid or incomplete output is left as generated. Simple SQL `COUNT`
questions can be answered from an explicit single-column list, without
executing SQL. Graile can also calculate an explicit time shift using the
previous user turn and a supplied room code. It asks for clarification when
multiple times are present and does not change any calendar or booking.


The bundled [Reliable Tool Use skill](skills/reliable-tool-use/SKILL.md) guides
Graile on when to use a tool, how to cite sources and when to ask a follow-up.

- Try `What is 17*23?` or `What time is it?` for local tools.
- Try `Search online for Python documentation` or a short `Do you know …?`
  lookup. Only the search term goes to DuckDuckGo; Wikipedia search is a labeled,
  limited fallback. After an ambiguous artist search, a clarification naming the
  artist and two quoted tracks can check a track list. Don't put private
  information in search queries. With Web on, if Graile starts by saying it
  doesn't know the answer to a short fact question, it tries one lookup using
  just the topic. Clear answers, refusals, attached documents and private-looking
  queries don't trigger this fallback. Direct questions about a supported central
  bank’s current policy rate, Ghana’s latest headline inflation, a year-specific
  major football final, or a recognized Artemis launch or splashdown date also
  trigger one lookup without “search online.” For dated
  rate questions, the search uses the requested and preceding months to find
  evidence while the reply still answers against the exact requested date.
  Present-time questions use the local clock; event dates do not. If these
  automatic searches only return Wikipedia fallback links, Graile labels them
  as background rather than using them to guess a precise answer.
- A citation note flags certain years, full dates and exact rates not found in
  the cited excerpts. It treats formats like 5.40 per cent and 5.4% as equivalent;
  it checks the excerpt text, not whether the source proves the claim.
- Try `Read https://docs.python.org/3/library/json.html` to read a public
  documentation page. Page reading supports selected official HTTPS domains
  and short excerpts; the agent cannot follow arbitrary links or redirects.
- Attach a file for private, local document search. Web links appear separately
  as [W1], [W2], and so on. Inline web citations link only to source cards
  returned for that reply. A narrow citation warning flags some explicitly
  cited years missing from the shown excerpts; it does not verify claims.
  Graile blocks web tools for requests with documents
  and keeps Web off in browser chats that have already used them, even after
  detaching. To search the web, start a separate chat. No web access is given to
  benchmark code or shells.

## Checks

```sh
.venv/bin/python -m pytest -q
node --test tests/*.test.mjs
```

These tests use fixtures and do not download or run model weights. For a live
smoke check, start the app and send a chat message after health reports ready.
