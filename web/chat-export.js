import { citationWarnings } from "./citation-check.js";
import { webReferences } from "./markdown.js";

// Source metadata is text, not Markdown authored by the source provider.
function markdownLabel(value) {
  return String(value).replace(/\s+/g, " ").trim()
    .replace(/[\\`*_\[\]<>!&#~]/g, "\\$&");
}

export function conversationMarkdown(conversation, exportedAt = new Date().toLocaleString()) {
  const lines = [`# ${markdownLabel(conversation.title)}`, "", `_Exported from Graile on ${exportedAt}_`, ""];
  for (const message of conversation.messages) {
    if (!message.content) continue;
    const assistant = message.role === "assistant";
    lines.push(assistant ? "## Graile" : "## You", "", message.content, "");
    if (!assistant) continue;
    const warnings = citationWarnings(message.content, message.webSources);
    if (warnings.length) lines.push(`**Citation check:** ${warnings.join(" ")}`, "");
    if (message.sources?.length) {
      lines.push("**Document sources**", "");
      for (const source of message.sources) {
        lines.push(`${Number(source.index)}. ${markdownLabel(source.document)} — ${markdownLabel(source.snippet || "")}`);
      }
      lines.push("");
    }
    const web = webReferences(message.webSources);
    if (web.length) {
      lines.push("**Web sources**", "");
      for (const { label, title, url } of web) {
        lines.push(`- ${label}: [${markdownLabel(title)}](<${url}>)`);
      }
      lines.push("");
    }
  }
  return lines.join("\n");
}
