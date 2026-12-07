import test from "node:test";
import assert from "node:assert/strict";
import { conversationMarkdown } from "../web/chat-export.js";

test("retains document and verified web references next to the correct reply", () => {
  const good = { label: "W1", title: "Docs [v2]", url: "https://docs.example/a_(b)" };
  const md = conversationMarkdown({ title: "Example", messages: [
    { role: "user", content: "What does it say?", webSources: [good] },
    { role: "assistant", content: "First answer [W1].", sources: [
      { index: 1, document: "Guide.txt", snippet: "example text" },
    ], webSources: [good, { ...good, url: "https://override.example/" },
      { label: "W2", title: "Unsafe", url: "javascript:alert(1)" },
      { label: "W3", title: "Unsafe", url: "https://user:pass@docs.example/" }] },
    { role: "assistant", content: "Second answer without web." },
  ] }, "fixture date");
  assert.match(md, /First answer \[W1\]\.[\s\S]*1\. Guide\.txt — example text/);
  assert.ok(md.includes("- W1: [Docs \\[v2\\]](<https://docs.example/a_(b)>)"));
  assert.equal(md.match(/\*\*Web sources\*\*/g).length, 1);
  assert.doesNotMatch(md, /override\.example|javascript:|user:pass/);
  assert.match(md, /\*\*Web sources\*\*[\s\S]*Second answer without web\./);
});


test("export warns when a cited excerpt does not show the stated year", () => {
  const md = conversationMarkdown({ title: "Mission", messages: [
    { role: "assistant", content: "The test is planned for 2027, not 2026 [W1].",
      webSources: [{ label: "W1", title: "NASA", url: "https://nasa.gov/artemis", snippet: "A future test." }] },
  ] }, "fixture");
  assert.match(md, /2027 does not appear in the cited excerpts \(W1\)/);
  assert.doesNotMatch(md, /2026 does not appear/);
});
