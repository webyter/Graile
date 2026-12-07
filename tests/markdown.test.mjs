import test from "node:test";
import assert from "node:assert/strict";

import { escapeHtml, renderMarkdown } from "../web/markdown.js";

test("escapes raw HTML", () => {
  assert.equal(escapeHtml('<script>"x"</script>'), "&lt;script&gt;&quot;x&quot;&lt;/script&gt;");
  assert.match(renderMarkdown('<img src=x onerror=alert(1)>'), /&lt;img/);
});

test("renders fenced code with a language label and copy button", () => {
  const html = renderMarkdown("```python\nprint('<hi>')\n```");
  assert.match(html, /class="code"/);
  assert.match(html, /<span>python<\/span>/);
  assert.match(html, /class="copy-code"/);
  assert.match(html, /&lt;hi&gt;/);
  assert.doesNotMatch(html, /<hi>/);
});

test("an unterminated fence still renders while streaming", () => {
  const html = renderMarkdown("Here you go:\n```js\nconst x = 1;");
  assert.match(html, /class="code"/);
  assert.match(html, /const x = 1;/);
});

test("renders headings, emphasis, lists and links", () => {
  const html = renderMarkdown("## Title\n\n- one\n- **two**\n\nSee [docs](https://example.com).");
  assert.match(html, /<h2>Title<\/h2>/);
  assert.match(html, /<ul><li>one<\/li><li><strong>two<\/strong><\/li><\/ul>/);
  assert.match(html, /<a href="https:\/\/example.com" target="_blank" rel="noopener noreferrer">docs<\/a>/);
});

test("inline code is not treated as emphasis", () => {
  const html = renderMarkdown("Use `a * b * c` here.");
  assert.match(html, /<code>a \* b \* c<\/code>/);
  assert.doesNotMatch(html, /<em>/);
});

test("refuses javascript: links", () => {
  const html = renderMarkdown("[click](javascript:alert(1))");
  assert.doesNotMatch(html, /<a /);
});

test("empty input produces a paragraph", () => {
  assert.equal(renderMarkdown(""), "<p></p>");
});

test("blockquotes and horizontal rules", () => {
  const html = renderMarkdown("> quoted\n\n---");
  assert.match(html, /<blockquote>quoted<\/blockquote>/);
  assert.match(html, /<hr>/);
});

test("links grouped web citations only to returned HTTPS sources", () => {
  const html = renderMarkdown("Checked [W1, W2, W3].", { webSources: [
    { label: "W1", url: "https://example.com/a?x=1&y=2" },
    { label: "W2", url: "javascript:alert(1)" },
  ] });
  assert.match(html, /href="https:\/\/example.com\/a\?x=1&amp;y=2"[^>]*>\[W1\]<\/a>/);
  assert.match(html, /unknown"[^>]*>\[W2\]<\/span>/);
  assert.match(html, /unknown"[^>]*>\[W3\]<\/span>/);
  assert.doesNotMatch(html, /javascript:/);
});

test("does not link source tokens inside code or nest links", () => {
  const html = renderMarkdown("`[W1]` and [read [W1]](https://other.example/)\n\n```txt\n[W1]\n```", {
    webSources: [{ label: "W1", url: "https://example.com/" }],
  });
  assert.match(html, /<code>\[W1\]<\/code>/);
  assert.match(html, /<pre><code>\[W1\]<\/code><\/pre>/);
  assert.doesNotMatch(html, /<a[^>]*>[^<]*<a/);
});

test("leaves ordinary numeric brackets unchanged", () => {
  assert.equal(renderMarkdown("List [1].", { webSources: [] }), "<p>List [1].</p>");
});

test("model-authored citation links cannot override the returned source", () => {
  const html = renderMarkdown("[W1](https://other.example/) [W4](https://invented.example/)", {
    webSources: [{ label:"W1", url:"https://source.example/" }],
  });
  assert.match(html, /source\.example/);
  assert.doesNotMatch(html, /other\.example|invented\.example/);
});
