import assert from "node:assert/strict";
import test from "node:test";
import { chatResponseError } from "../web/chat-errors.js";

test("marks context failures so the composer can offer Edit prompt", async () => {
  const error = await chatResponseError(new Response("{}", {
    status: 422,
    headers: { "X-Graile-Error": "context-limit" },
  }));
  assert.equal(error.code, "context-limit");
  assert.match(error.message, /Shorten the prompt/);
});

test("handles max-length validation without echoing the original input", async () => {
  const response = new Response(JSON.stringify({
    detail: [{ type: "string_too_long", loc: ["body", "messages", 0, "content"], input: "PRIVATE_TEXT" }],
  }), { status: 422 });
  const error = await chatResponseError(response);
  assert.equal(error.code, "context-limit");
  assert.doesNotMatch(error.message, /PRIVATE_TEXT/);
});

test("does not show a raw server failure body or expose unrelated data", async () => {
  const error = await chatResponseError(new Response("<html>/private/traceback</html>", { status: 500 }));
  assert.match(error.message, /Try again/);
  assert.doesNotMatch(error.message, /private|html/);
});
