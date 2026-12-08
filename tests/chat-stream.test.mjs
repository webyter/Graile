import assert from "node:assert/strict";
import test from "node:test";
import { readSSE } from "../web/chat-stream.js";

const encoder = new TextEncoder();

function responseBody(chunks) {
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    }
  });
}

for (const newline of ["\n", "\r\n", "\r"]) {
  test(`reads split UTF-8 and JSON events with ${JSON.stringify(newline)} endings`, async () => {
    const text = [
      "\ufeff: keep-alive", "", "event: delta", 'data: {"text": "Olá 🌍"}', "",
      "event: web_sources", "data: {", 'data: "sources": []}', "",
      'data: {"default":true}', "", "event: done", "data: {}", "", "",
    ].join(newline);
    const events = [];
    const bytes = encoder.encode(text);
    await readSSE(responseBody(Array.from(bytes, b => Uint8Array.of(b))), (name, data) => events.push([name, data]));
    assert.deepEqual(events, [
      ["delta", { text: "Olá 🌍" }],
      ["web_sources", { sources: [] }],
      ["message", { default: true }],
      ["done", {}],
    ]);
  });
}

test("does not dispatch an incomplete done event or coerce malformed JSON lines", async () => {
  const text = [
    "event: bad\r\ndata: {\"n\":1\r\ndata: 2}\n\r\n",
    "event: delta\ndata: {\"text\":\"partial reply\"}\n\n",
    "event: done\ndata: {}\n",
  ].join("");
  const events = [];
  const body = responseBody([encoder.encode(text)]);
  await readSSE(body, (name, data) => events.push([name, data]));
  assert.deepEqual(events, [["delta", { text: "partial reply" }]]);
  assert.equal(body.locked, false);
});

test("parsing does not hide errors in the event handler", async () => {
  const body = responseBody([encoder.encode("event: done\ndata: {}\n\n")]);
  await assert.rejects(readSSE(body, () => { throw Error("event handler failed"); }), /event handler failed/);
  assert.equal(body.locked, false);
});
