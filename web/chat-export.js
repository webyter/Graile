import { citationWarnings } from "./citation-check.js";
import { webReferences } from "./markdown.js";

// Source metadata is text, not Markdown authored by the source provider.
function markdownLabel(value) {
  return String(value).replace(/\s+/g, " ").trim()
    .replace(/[\\`*_\[\]<>!&#~]/g, "\\$&");
}

function replyStatus(message) {
  if (message.pending === true) return "In progress when exported.";
  if (message.error) return "Did not finish.";
  if (message.stats?.cancelled) return "Stopped before completion.";
  if (message.stats?.finish_reason === "length") return "Reached the reply length limit.";
  return "";
}

export function conversationMarkdown(conversation, exportedAt = new Date().toLocaleString()) {
  const lines = [`# ${markdownLabel(conversation.title)}`, "", `_Exported from Graile on ${exportedAt}_`, ""];
  for (const message of conversation.messages) {
    const assistant = message.role === "assistant";
    const status = assistant ? replyStatus(message) : "";
    if (!message.content && !status) continue;
    lines.push(assistant ? "## Graile" : "## You", "");
    if (status) lines.push(`**Reply status:** ${status}`, "");
    if (message.content) lines.push(message.content, "");
    if (!assistant || !message.content) continue;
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
