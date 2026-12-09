export function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new Error("Aborted"));
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(new Error("Aborted"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", abort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", abort, { once: true });
  });
}

export async function withRequestTimeout<T>(
  caller: AbortSignal | undefined,
  timeoutMs: number,
  run: (signal: AbortSignal, armTimeout: (phase?: string) => void) => Promise<T>,
): Promise<T> {
  const timeout = new AbortController();
  const signal = caller ? AbortSignal.any([caller, timeout.signal]) : timeout.signal;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const armTimeout = (phase?: string) => {
    clearTimeout(timer);
    timer = phase
      ? setTimeout(
          () => timeout.abort(new Error(`Qoder request timed out after ${timeoutMs}ms while waiting for ${phase}`)),
          timeoutMs,
        )
      : undefined;
  };
  try {
    signal.throwIfAborted();
    const result = await run(signal, armTimeout);
    signal.throwIfAborted();
    return result;
  } catch (error) {
    signal.throwIfAborted();
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

export async function readResponseText(
  body: ReadableStream<Uint8Array> | null,
  signal: AbortSignal,
  maxBytes: number,
): Promise<string> {
  if (!body) return "";
  const decoder = new TextDecoder();
  let text = "";
  let remaining = maxBytes;
  for await (const chunk of readResponseBody(body, signal)) {
    text += decoder.decode(chunk.subarray(0, remaining), { stream: true });
    remaining -= chunk.length;
    if (remaining <= 0) break;
  }
  return text + decoder.decode();
}

export async function waitWithSignal<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  let abort = () => {};
  const stopped = new Promise<never>((_resolve, reject) => {
    abort = () => reject(signal.reason);
    if (signal.aborted) abort();
    else signal.addEventListener("abort", abort, { once: true });
  });
  try {
    return await Promise.race([stopped, promise]);
  } finally {
    signal.removeEventListener("abort", abort);
  }
}

export async function* readResponseBody(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  beforeRead?: () => void,
): AsyncGenerator<Uint8Array> {
  const reader = body.getReader();
  let cancelled = false;
  const cancel = () => {
    if (cancelled) return;
    cancelled = true;
    void reader.cancel().catch(() => {});
  };
  signal.addEventListener("abort", cancel, { once: true });
  try {
    for (;;) {
      signal.throwIfAborted();
      beforeRead?.();
      const { done, value } = await reader.read().catch(() => {
        signal.throwIfAborted();
        throw new Error("Qoder connection lost while reading the response body");
      });
      signal.throwIfAborted();
      if (done) return;
      yield value;
    }
  } finally {
    signal.removeEventListener("abort", cancel);
    cancel();
    reader.releaseLock();
  }
}
