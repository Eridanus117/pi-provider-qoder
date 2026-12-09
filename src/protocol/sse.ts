import { readResponseBody } from "./transport.js";

export async function* readSseData(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  beforeRead: () => void,
): AsyncGenerator<{ data: string; errorEvent: boolean }> {
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const lineEnding = /\r\n?|\n/g;
  let pending = "";
  let skipLf = false;
  let errorEvent = false;

  function* lines(value?: Uint8Array): Generator<{ data: string; errorEvent: boolean }> {
    let text: string;
    try {
      text = decoder.decode(value, { stream: value !== undefined });
    } catch {
      throw new Error("Qoder server error: malformed UTF-8 in response stream");
    }
    if (text) {
      if (skipLf && text.startsWith("\n")) text = text.slice(1);
      if (!text) {
        skipLf = false;
        return;
      }
      skipLf = text.endsWith("\r");
    }
    let start = 0;
    for (const end of text.matchAll(lineEnding)) {
      const line = pending + text.slice(start, end.index);
      pending = "";
      start = end.index + end[0].length;
      if (line.startsWith("data:")) yield { data: line.slice(5).trim(), errorEvent };
      else if (line.startsWith("event:")) errorEvent = line.slice(6).trim() === "error";
      else if (line === "") errorEvent = false;
    }
    pending += text.slice(start);
    // Qoder sends whole JSON envelopes per data line. At EOF allow a complete
    // final envelope or sentinel even when the gateway omitted the line break.
    if (value === undefined && pending.startsWith("data:")) {
      yield { data: pending.slice(5).trim(), errorEvent };
    }
  }

  for await (const bytes of readResponseBody(body, signal, beforeRead)) yield* lines(bytes);
  yield* lines();
}
