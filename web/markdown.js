/* A small, dependency-free Markdown renderer for streamed chat replies.
   It covers the subset models actually emit: headings, lists, quotes,
   fenced code, inline code, emphasis and links. Everything is escaped
   before formatting, and incomplete fences (mid-stream) still render. */

const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

export function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ESCAPES[ch]);
}

export function webReferences(sources) {
  const entries = [];
  const seen = new Set();
  for (const source of Array.isArray(sources) ? sources : []) {
    if (!/^W[1-9]\d{0,3}$/.test(source?.label || "") || seen.has(source.label)) continue;
    let url;
    try { url = new URL(source.url); } catch { continue; }
    if (url.protocol !== "https:" || url.username || url.password) continue;
    seen.add(source.label);
    entries.push({ label: source.label, title: String(source.title || "Web source"),
      url: url.href, snippet: typeof source.snippet === "string" ? source.snippet.slice(0, 1000) : "" });
  }
  return entries;
}

function inline(raw, citations) {
  let text = escapeHtml(raw);
  const codes = [];
  text = text.replace(/`([^`\n]+)`/g, (_, code) => {
    codes.push(code);
    return `\u0001${codes.length - 1}\u0001`;
  });

  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[^\w*])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
  text = text.replace(/(^|[^\w_])__([^_\n]+)__(?!\w)/g, "$1<strong>$2</strong>");
  text = text.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
  const citationGroup = (refs) => refs.split(/\s*,\s*/).map((label) => {
    const href = citations.get(label);
    return href
      ? `<a class="source-citation" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">[${label}]</a>`
      : `<span class="source-citation unknown" title="No source was returned for this reference">[${label}]</span>`;
  }).join(" ");
  const links = [];
  text = text.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, href) => {
    links.push(citations && /^W[1-9]\d{0,3}(?:\s*,\s*W[1-9]\d{0,3})*$/.test(label)
      ? citationGroup(label)
      : `<a href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`);
    return `\u0002${links.length - 1}\u0002`;
  });
  if (citations) {
    text = text.replace(/\[(W[1-9]\d{0,3}(?:\s*,\s*W[1-9]\d{0,3})*)\](?!\()/g, (_, refs) => citationGroup(refs));
  }
  text = text.replace(/\u0002(\d+)\u0002/g, (_, i) => links[i] ?? "");

  text = text.replace(/\u0001(\d+)\u0001/g, (_, index) => `<code>${codes[index]}</code>`);
  return text;
}

function codeBlock(language, code) {
  const label = escapeHtml(language || "text");
  return (
    '<div class="code">' +
    `<div class="code-head"><span>${label}</span>` +
    '<button type="button" class="copy-code" aria-label="Copy code">' +
    '<svg class="icon"><use href="#i-copy"/></svg><span>Copy</span></button></div>' +
    `<pre><code>${escapeHtml(code)}</code></pre></div>`
  );
}

export function renderMarkdown(source, { webSources } = {}) {
  const citations = Array.isArray(webSources)
    ? new Map(webReferences(webSources).map(({ label, url }) => [label, url]))
    : null;
  const blocks = [];
  const stash = (html) => {
    blocks.push(html);
    return `\u0000B${blocks.length - 1}\u0000`;
  };

  let text = String(source).replace(/\r\n?/g, "\n");
  text = text.replace(/```([^\n`]*)\n?([\s\S]*?)(?:```|$)/g, (_, info, code) => {
    const language = (info || "").trim().split(/\s+/)[0];
    return `\n${stash(codeBlock(language, code.replace(/\n$/, "")))}\n`;
  });

  const lines = text.split("\n");
  let html = "";
  let paragraph = [];
  let listType = null;

  const flushParagraph = () => {
    if (paragraph.length) {
      html += `<p>${paragraph.map((line) => inline(line, citations)).join("<br>")}</p>`;
      paragraph = [];
    }
  };
  const closeList = () => {
    if (listType) {
      html += `</${listType}>`;
      listType = null;
    }
  };
  const flush = () => {
    flushParagraph();
    closeList();
  };

  for (const line of lines) {
    const blockMatch = line.match(/^\u0000B(\d+)\u0000$/);
    if (blockMatch) {
      flush();
      html += blocks[Number(blockMatch[1])];
      continue;
    }
    if (!line.trim()) {
      flush();
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      flush();
      const level = heading[1].length;
      html += `<h${level}>${inline(heading[2], citations)}</h${level}>`;
      continue;
    }

    if (/^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/.test(line)) {
      flush();
      html += "<hr>";
      continue;
    }

    const quote = line.match(/^>\s?(.*)$/);
    if (quote) {
      flushParagraph();
      closeList();
      html += `<blockquote>${inline(quote[1], citations)}</blockquote>`;
      continue;
    }

    const unordered = line.match(/^\s{0,3}[-*+]\s+(.*)$/);
    const ordered = line.match(/^\s{0,3}\d+[.)]\s+(.*)$/);
    if (unordered || ordered) {
      flushParagraph();
      const type = unordered ? "ul" : "ol";
      if (listType !== type) {
        closeList();
        html += `<${type}>`;
        listType = type;
      }
      html += `<li>${inline((unordered || ordered)[1], citations)}</li>`;
      continue;
    }

    closeList();
    paragraph.push(line);
  }

  flush();
  return html || "<p></p>";
}
