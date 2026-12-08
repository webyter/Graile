// JSON payloads carried by the HTML server-sent event framing format.
export async function readSSE(body, onEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pendingLine = "";
  let afterCR = false;
  let type = "";
  let data = [];

  function line(value) {
    if (value === "") {
      const event = type || "message";
      const payload = data.join("\n");
      data = [];
      type = "";
      if (!payload) return;
      let parsed;
      try {
        parsed = JSON.parse(payload);
      } catch {
        return;
      }
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) onEvent(event, parsed);
      return;
    }
    if (value.startsWith(":")) return;
    const colon = value.indexOf(":");
    const field = colon < 0 ? value : value.slice(0, colon);
    const content = colon < 0 ? "" : value.slice(colon + 1).replace(/^ /, "");
    if (field === "event") type = content;
    else if (field === "data") data.push(content);
  }

  function consume(text) {
    if (!text) return;
    let start = afterCR && text.startsWith("\n") ? 1 : 0;
    afterCR = false;
    const ending = /\r\n|\r|\n/g;
    ending.lastIndex = start;
    for (let match; (match = ending.exec(text));) {
      line(pendingLine + text.slice(start, match.index));
      pendingLine = "";
      start = ending.lastIndex;
      afterCR = match[0] === "\r" && start === text.length;
    }
    pendingLine += text.slice(start);
  }

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      consume(decoder.decode(value, { stream: true }));
    }
    consume(decoder.decode());
    // EOF is not a blank line. A partially received event is discarded.
  } finally {
    reader.releaseLock();
  }
}
