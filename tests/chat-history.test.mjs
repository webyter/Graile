import test from "node:test";
import assert from "node:assert/strict";

import { chatRequestHistory, hasLimitedChatHistory } from "../web/chat-history.js";

const user = content => ({ role: "user", content, id: content });
const assistant = content => ({ role: "assistant", content, id: content });

test("request history keeps the newest user prompt and drops an orphaned assistant", () => {
  const original = [user("u1"), assistant("a1"), user("u2"), assistant("a2"), user("u3")];
  const before = JSON.stringify(original);
  assert.deepEqual(chatRequestHistory(original, 4), [
    { role: "user", content: "u2" },
    { role: "assistant", content: "a2" },
    { role: "user", content: "u3" },
  ]);
  assert.equal(JSON.stringify(original), before);
  assert.deepEqual(chatRequestHistory(original, 1), [{ role: "user", content: "u3" }]);
});

test("failed and empty assistant output does not shrink the usable history window", () => {
  const original = [user("u1"), { ...assistant("failed"), error: "Network" },
    assistant(""), user("u2"), assistant("a2"), user("u3")];
  assert.equal(hasLimitedChatHistory(original, 5), false);
  assert.equal(hasLimitedChatHistory(original, 4), true);
  assert.deepEqual(chatRequestHistory(original, 4).map(m => m.content), ["u1", "u2", "a2", "u3"]);
  assert.equal(hasLimitedChatHistory([], 1), false);
});

test("reopening a saved pending reply leaves a retryable error without mutating storage", async () => {
  const { recoverInterruptedReplies } = await import("../web/chat-history.js");
  const pending = { ...assistant("Partial text"), pending: true };
  const complete = { ...assistant("Done"), pending: false };
  const original = [user("Prior question"), complete, user("Unfinished question"), pending];
  const history = recoverInterruptedReplies(original);
  assert.equal(history.at(-1).pending, false);
  assert.match(history.at(-1).error, /previous reply was interrupted/);
  assert.equal(history.at(-1).content, "Partial text");
  assert.equal(history[1], complete);
  assert.equal(pending.pending, true);
  assert.equal(pending.error, undefined);
  assert.deepEqual(chatRequestHistory(history, 10).map(m => m.content), ["Prior question", "Done", "Unfinished question"]);
});
