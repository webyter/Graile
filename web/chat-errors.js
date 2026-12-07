export async function chatResponseError(response) {
  const contextError = () => Object.assign(
    new Error("This prompt and its attachments don’t fit in the model’s context. Shorten the prompt, remove attachments, or ask for a shorter reply."),
    { code: "context-limit" },
  );
  if (response.status === 413 || response.headers.get("X-Graile-Error") === "context-limit") {
    return contextError();
  }
  if (response.status === 422) {
    const payload = await response.json().catch(() => null);
    if (Array.isArray(payload?.detail) && payload.detail.some((issue) =>
      issue?.type === "string_too_long" && issue?.loc?.[1] === "messages" && issue.loc.at(-1) === "content"
    )) return contextError();
    return new Error("Graile couldn’t accept this request. Check your chat settings and try again.");
  }
  if (response.status === 503) {
    return new Error("The local model isn’t ready. Wait for it to load, then try again.");
  }
  if (response.status === 429) {
    return new Error("Graile is busy. Wait a moment and try again.");
  }
  if (response.ok) return new Error("Graile returned no reply. Try again.");
  return new Error("Graile couldn’t start this reply. Try again.");
}
