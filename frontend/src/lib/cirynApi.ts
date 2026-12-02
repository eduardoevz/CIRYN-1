import type {
  ChatRequest,
  HealthResponse,
  ModelInfoResponse,
  SSEDeltaPayload,
  SSEDonePayload,
  SSESourcesPayload,
} from "./types";

export const DEFAULT_API_BASE_URL =
  typeof process !== "undefined" && process.env?.NEXT_PUBLIC_CIRYN_API_URL
    ? process.env.NEXT_PUBLIC_CIRYN_API_URL.replace(/\/+$/, "")
    : "http://127.0.0.1:8000";

export type CirynApiErrorKind =
  | "busy"
  | "unavailable"
  | "validation"
  | "network"
  | "aborted"
  | "unknown";

export class CirynApiError extends Error {
  readonly kind: CirynApiErrorKind;
  readonly status?: number;
  readonly retryAfterSeconds?: number;

  constructor(
    message: string,
    kind: CirynApiErrorKind,
    options?: { status?: number; retryAfterSeconds?: number }
  ) {
    super(message);
    this.name = "CirynApiError";
    this.kind = kind;
    this.status = options?.status;
    this.retryAfterSeconds = options?.retryAfterSeconds;
  }
}

export interface ParsedSseEvent {
  event: string;
  data: string;
}

/**
 * Extrae eventos SSE completos desde un buffer parcial, devolviendo los eventos listos
 * y el fragmento remanente incompleto para el siguiente chunk TCP/UTF-8.
 */
export function parseSseBuffer(rawBuffer: string): {
  events: ParsedSseEvent[];
  remainder: string;
} {
  const normalized = rawBuffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events: ParsedSseEvent[] = [];

  for (const block of blocks) {
    const trimmed = block.trim();
    if (!trimmed) continue;

    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const value = line.slice(5);
        dataLines.push(value.startsWith(" ") ? value.slice(1) : value);
      }
    }

    if (dataLines.length > 0) {
      events.push({ event: eventName, data: dataLines.join("\n") });
    }
  }

  return { events, remainder };
}

async function mapHttpError(response: Response): Promise<CirynApiError> {
  let detail = `HTTP ${response.status}`;
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") {
      detail = body.detail;
    } else if (Array.isArray(body.detail) && body.detail.length > 0) {
      const first = body.detail[0] as { msg?: string };
      if (first?.msg) detail = first.msg;
    }
  } catch {
    // Cuerpo no JSON; conservar texto de estado
  }

  if (response.status === 429) {
    const retryHeader = response.headers.get("retry-after");
    const retryAfter = retryHeader ? Number.parseInt(retryHeader, 10) : 2;
    return new CirynApiError(detail, "busy", {
      status: 429,
      retryAfterSeconds: Number.isFinite(retryAfter) ? retryAfter : 2,
    });
  }
  if (response.status === 503) {
    return new CirynApiError(detail, "unavailable", { status: 503 });
  }
  if (response.status === 422 || response.status === 400) {
    return new CirynApiError(detail, "validation", { status: response.status });
  }
  return new CirynApiError(detail, "unknown", { status: response.status });
}

function isAbortError(err: unknown): boolean {
  return (
    err instanceof Error &&
    (err.name === "AbortError" || err.message.toLowerCase().includes("aborted"))
  );
}

export interface ApiClientOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  signal?: AbortSignal;
}

export async function fetchHealth(
  options?: ApiClientOptions & { timeoutMs?: number }
): Promise<HealthResponse> {
  const baseUrl = (options?.baseUrl ?? DEFAULT_API_BASE_URL).replace(/\/+$/, "");
  const fetchFn = options?.fetchImpl ?? fetch;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), options?.timeoutMs ?? 4000);

  if (options?.signal) {
    if (options.signal.aborted) {
      clearTimeout(timeoutId);
      throw new CirynApiError("Petición cancelada.", "aborted");
    }
    options.signal.addEventListener("abort", () => controller.abort(), { once: true });
  }

  try {
    const resp = await fetchFn(`${baseUrl}/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
      cache: "no-store",
    });
    if (!resp.ok) {
      throw await mapHttpError(resp);
    }
    return (await resp.json()) as HealthResponse;
  } catch (err) {
    if (err instanceof CirynApiError) throw err;
    if (isAbortError(err)) {
      throw new CirynApiError("Tiempo de espera agotado al consultar /health.", "network");
    }
    throw new CirynApiError("No se pudo conectar con la API local de CIRYN-1.", "network");
  } finally {
    clearTimeout(timeoutId);
  }
}

export async function fetchModelInfo(options?: ApiClientOptions): Promise<ModelInfoResponse> {
  const baseUrl = (options?.baseUrl ?? DEFAULT_API_BASE_URL).replace(/\/+$/, "");
  const fetchFn = options?.fetchImpl ?? fetch;
  try {
    const resp = await fetchFn(`${baseUrl}/model/info`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: options?.signal,
      cache: "no-store",
    });
    if (!resp.ok) {
      throw await mapHttpError(resp);
    }
    return (await resp.json()) as ModelInfoResponse;
  } catch (err) {
    if (err instanceof CirynApiError) throw err;
    if (isAbortError(err)) throw new CirynApiError("Petición cancelada.", "aborted");
    throw new CirynApiError("No se pudo obtener /model/info desde el servidor local.", "network");
  }
}

export interface StreamChatHandlers {
  onSources?: (payload: SSESourcesPayload) => void;
  onDelta: (delta: SSEDeltaPayload) => void;
  onDone: (done: SSEDonePayload) => void;
}

export async function streamChat(
  request: ChatRequest,
  handlers: StreamChatHandlers,
  options?: ApiClientOptions
): Promise<void> {
  const baseUrl = (options?.baseUrl ?? DEFAULT_API_BASE_URL).replace(/\/+$/, "");
  const fetchFn = options?.fetchImpl ?? fetch;

  let response: Response;
  try {
    response = await fetchFn(`${baseUrl}/v1/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify({ ...request, stream: true }),
      signal: options?.signal,
    });
  } catch (err) {
    if (isAbortError(err)) {
      throw new CirynApiError("Generación detenida por el usuario.", "aborted");
    }
    throw new CirynApiError(
      "No se pudo conectar con http://127.0.0.1:8000. Verifica que `ciryn-api` esté activo.",
      "network"
    );
  }

  if (!response.ok) {
    throw await mapHttpError(response);
  }
  if (!response.body) {
    throw new CirynApiError("La respuesta SSE llegó sin flujo legible.", "unknown");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedDone = false;

  const dispatchEvent = (evt: ParsedSseEvent): void => {
    if (evt.event === "sources") {
      const payload = JSON.parse(evt.data) as SSESourcesPayload;
      handlers.onSources?.(payload);
    } else if (evt.event === "delta") {
      const payload = JSON.parse(evt.data) as SSEDeltaPayload;
      handlers.onDelta(payload);
    } else if (evt.event === "done") {
      receivedDone = true;
      const payload = JSON.parse(evt.data) as SSEDonePayload;
      handlers.onDone(payload);
    } else if (evt.event === "error") {
      let msg = "Error interno durante la generación SSE.";
      try {
        const parsed = JSON.parse(evt.data) as { error?: string };
        if (parsed.error) msg = parsed.error;
      } catch {
        msg = evt.data || msg;
      }
      throw new CirynApiError(msg, "unknown");
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parsed = parseSseBuffer(buffer);
      buffer = parsed.remainder;
      for (const evt of parsed.events) {
        dispatchEvent(evt);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      const tail = parseSseBuffer(`${buffer}\n\n`);
      for (const evt of tail.events) {
        dispatchEvent(evt);
      }
    }
    if (!receivedDone && options?.signal?.aborted) {
      throw new CirynApiError("Generación detenida por el usuario.", "aborted");
    }
  } catch (err) {
    if (err instanceof CirynApiError) throw err;
    if (isAbortError(err)) {
      throw new CirynApiError("Generación detenida por el usuario.", "aborted");
    }
    throw new CirynApiError(
      err instanceof Error ? err.message : "Error inesperado leyendo el flujo SSE.",
      "network"
    );
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Ya liberado
    }
  }
}
