import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  CirynApiError,
  fetchHealth,
  parseSseBuffer,
  streamChat,
} from "../src/lib/cirynApi.ts";
import type { SSEDeltaPayload, SSEDonePayload } from "../src/lib/types.ts";

function makeChunkedStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const ch of chunks) {
        controller.enqueue(encoder.encode(ch));
      }
      controller.close();
    },
  });
}

describe("cirynApi SSE parser and HTTP client", () => {
  it("parses split SSE chunks with Spanish UTF-8 characters losslessly", () => {
    const part1 = 'event: delta\ndata: {"index":0,"token_id":10,"text":"¡Hol';
    const part2 = 'a, niño!"}\n\nevent: done\ndata: {"model_version":"v0.6.1-sft","reply":"¡Hola, niño!","finish_reason":"im_end"}\n\n';

    const r1 = parseSseBuffer(part1);
    assert.equal(r1.events.length, 0);
    assert.equal(r1.remainder, part1);

    const r2 = parseSseBuffer(r1.remainder + part2);
    assert.equal(r2.events.length, 2);
    assert.equal(r2.remainder, "");
    assert.equal(r2.events[0]?.event, "delta");
    assert.deepEqual(JSON.parse(r2.events[0]!.data), {
      index: 0,
      token_id: 10,
      text: "¡Hola, niño!",
    });
    assert.equal(r2.events[1]?.event, "done");
  });

  it("streams delta and done events from POST /v1/chat", async () => {
    const sseChunks = [
      'event: delta\ndata: {"index":0,"token_id":1,"text":"Soy "}\n\n',
      'event: delta\ndata: {"index":1,"token_id":2,"text":"CIRYN-1."}\n\n',
      'event: done\ndata: {"model_version":"CIRYN-1-small-v0.6.1-sft","reply":"Soy CIRYN-1.","finish_reason":"im_end","usage":{"prompt_tokens":40,"generated_tokens":3,"total_tokens":43,"truncated_turns":0,"user_message_truncated":false},"timing":{"ttft_ms":18.4,"elapsed_seconds":0.04,"tokens_per_sec":125.0}}\n\n',
    ];

    let capturedBody = "";
    const fakeFetch: typeof fetch = async (_url, init) => {
      capturedBody = String(init?.body ?? "");
      return new Response(makeChunkedStream(sseChunks), {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    };

    const deltas: SSEDeltaPayload[] = [];
    let donePayload: SSEDonePayload | null = null;

    await streamChat(
      {
        messages: [{ role: "user", content: "¿Quién eres?" }],
        language: "es",
        stream: true,
        temperature: 0.45,
        min_p: 0.08,
      },
      {
        onDelta: (d) => deltas.push(d),
        onDone: (d) => {
          donePayload = d;
        },
      },
      { baseUrl: "http://127.0.0.1:8000", fetchImpl: fakeFetch }
    );

    assert.equal(JSON.parse(capturedBody).min_p, 0.08);
    assert.equal(deltas.map((d) => d.text).join(""), "Soy CIRYN-1.");
    assert.ok(donePayload);
    assert.equal((donePayload as SSEDonePayload).finish_reason, "im_end");
    assert.equal((donePayload as SSEDonePayload).usage.total_tokens, 43);
  });

  it("maps 429 busy and 503 unavailable errors to typed CirynApiError", async () => {
    const busyFetch: typeof fetch = async () =>
      new Response(JSON.stringify({ detail: "CPU ocupada" }), {
        status: 429,
        headers: { "Content-Type": "application/json", "Retry-After": "3" },
      });

    await assert.rejects(
      () =>
        streamChat(
          { messages: [{ role: "user", content: "Hola" }], language: "es", stream: true },
          { onDelta: () => {}, onDone: () => {} },
          { fetchImpl: busyFetch }
        ),
      (err: unknown) => {
        assert.ok(err instanceof CirynApiError);
        assert.equal(err.kind, "busy");
        assert.equal(err.status, 429);
        assert.equal(err.retryAfterSeconds, 3);
        return true;
      }
    );

    const unavailFetch: typeof fetch = async () =>
      new Response(JSON.stringify({ detail: "Modelo no cargado" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      });

    await assert.rejects(
      () => fetchHealth({ fetchImpl: unavailFetch }),
      (err: unknown) => {
        assert.ok(err instanceof CirynApiError);
        assert.equal(err.kind, "unavailable");
        assert.equal(err.status, 503);
        return true;
      }
    );
  });

  it("handles offline network failure and AbortController cancellation cleanly", async () => {
    const offlineFetch: typeof fetch = async () => {
      throw new TypeError("fetch failed");
    };

    await assert.rejects(
      () => fetchHealth({ fetchImpl: offlineFetch }),
      (err: unknown) => err instanceof CirynApiError && err.kind === "network"
    );

    const controller = new AbortController();
    controller.abort();
    const abortFetch: typeof fetch = async (_url, init) => {
      if (init?.signal?.aborted) {
        const e = new Error("Aborted");
        e.name = "AbortError";
        throw e;
      }
      return new Response("");
    };

    await assert.rejects(
      () =>
        streamChat(
          { messages: [{ role: "user", content: "Hi" }], language: "en", stream: true },
          { onDelta: () => {}, onDone: () => {} },
          { fetchImpl: abortFetch, signal: controller.signal }
        ),
      (err: unknown) => err instanceof CirynApiError && err.kind === "aborted"
    );
  });
});
