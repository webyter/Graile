// Keep the saved conversation intact; only the request has a history cap.
function eligible(message) {
  return message.role === "user" ||
    (message.role === "assistant" && message.content && !message.error && message.pending !== true);
}

export function chatRequestHistory(messages, limit) {
  const recent = [];
  for (let i = messages.length - 1; i >= 0 && recent.length < limit; --i) {
    const message = messages[i];
    if (eligible(message)) recent.push({ role: message.role, content: message.content });
  }
  // Do not send an assistant response without its preceding user turn.
  while (recent.at(-1)?.role === "assistant") recent.pop();
  return recent.reverse();
}

export function hasLimitedChatHistory(messages, limit) {
  let count = 0;
  for (let i = messages.length - 1; i >= 0; --i) {
    if (eligible(messages[i]) && ++count >= limit) return true;
  }
  return false;
}

export function recoverInterruptedReplies(messages) {
  return messages.map(message => message?.role === "assistant" && message.pending === true
    ? { ...message, pending: false, error: "The previous reply was interrupted. Use Regenerate reply to try again." }
    : message);
}
