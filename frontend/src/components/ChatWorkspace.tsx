"use client";

import {
  ArrowClockwise,
  ArrowRight,
  BookOpenText,
  CaretDown,
  CaretUp,
  Cube,
  Database,
  List,
  Moon,
  SlidersHorizontal,
  Stop,
  Sun,
  WarningCircle,
} from "@phosphor-icons/react";
import { useEffect, useRef, useState } from "react";
import type {
  ChatLanguage,
  ModelInfoResponse,
  RAGSource,
  StoredConversation,
  StudioTheme,
} from "@/lib/types";

interface ChatWorkspaceProps {
  conversation: StoredConversation;
  language: ChatLanguage;
  theme: StudioTheme;
  ragEnabled: boolean;
  modelInfo: ModelInfoResponse | null;
  draft: string;
  isStreaming: boolean;
  streamingText: string;
  streamingSources: RAGSource[];
  streamingRagMs: number | null;
  errorMessage: string | null;
  errorKind: string | null;
  inspectorOpen: boolean;
  onDraftChange: (value: string) => void;
  onSend: (overrideText?: string) => void;
  onStop: () => void;
  onRetryConnection: () => void;
  onChangeLanguage: (lang: ChatLanguage) => void;
  onToggleRag: (enabled: boolean) => void;
  onToggleTheme: () => void;
  onOpenMobileSidebar: () => void;
  onToggleInspector: () => void;
}

function SourcesDisclosure({
  sources,
  retrievalMs,
  isEs,
}: {
  sources: RAGSource[];
  retrievalMs?: number | null;
  isEs: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  if (sources.length === 0) return null;

  return (
    <div className="max-w-[65ch] pt-1">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] transition-colors hover:border-[var(--accent-border)] hover:text-[var(--ink-primary)]"
      >
        <BookOpenText size={13} className="text-[var(--accent)]" />
        <span>
          {isEs
            ? `Fuentes locales (${sources.length})`
            : `Local sources (${sources.length})`}
        </span>
        {typeof retrievalMs === "number" && (
          <span className="font-mono-tabular text-[10px] text-[var(--ink-tertiary)]">
            · {retrievalMs.toFixed(1)} ms
          </span>
        )}
        {expanded ? <CaretUp size={12} /> : <CaretDown size={12} />}
      </button>

      {expanded && (
        <div className="mt-2 space-y-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3">
          {sources.map((src) => (
            <div
              key={src.doc_id}
              className="space-y-1 border-b border-[var(--border)] pb-2 last:border-b-0 last:pb-0"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-[var(--ink-primary)]">{src.title}</span>
                <span className="font-mono-tabular text-[10px] text-[var(--ink-tertiary)]">
                  {src.source_name} · {src.license}
                </span>
              </div>
              <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">{src.snippet}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

const STARTERS_ES = [
  {
    label: "Factual con Mini-RAG",
    prompt: "¿Cuál es la capital de Francia?",
  },
  {
    label: "Identidad del modelo",
    prompt: "¿Quién eres y en qué idiomas fuiste entrenado?",
  },
  {
    label: "Ciencia básica",
    prompt: "¿Cuál es la fórmula química del agua?",
  },
  {
    label: "Memoria de contexto",
    prompt: "Hola, mi color favorito es el azul. ¿Puedes recordarlo para la próxima pregunta?",
  },
];

const STARTERS_EN = [
  {
    label: "Factual with Mini-RAG",
    prompt: "What is the capital of France?",
  },
  {
    label: "Model identity",
    prompt: "What is your name and who built you?",
  },
  {
    label: "Basic science",
    prompt: "What is the largest planet in our solar system?",
  },
  {
    label: "Context memory",
    prompt: "Hi, my favorite color is blue. Please remember it for my next question.",
  },
];

const MAX_INPUT_CHARS = 2000;

export function ChatWorkspace({
  conversation,
  language,
  theme,
  ragEnabled,
  modelInfo,
  draft,
  isStreaming,
  streamingText,
  streamingSources,
  streamingRagMs,
  errorMessage,
  errorKind,
  inspectorOpen,
  onDraftChange,
  onSend,
  onStop,
  onRetryConnection,
  onChangeLanguage,
  onToggleRag,
  onToggleTheme,
  onOpenMobileSidebar,
  onToggleInspector,
}: ChatWorkspaceProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const isEs = language === "es";
  const ragAvailable = modelInfo?.rag ? modelInfo.rag.available : true;

  useEffect(() => {
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [conversation.messages.length, streamingText, isStreaming]);

  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 160)}px`;
  }, [draft]);

  const starters = isEs ? STARTERS_ES : STARTERS_EN;
  const disclaimer = modelInfo
    ? isEs
      ? modelInfo.disclaimer_es
      : modelInfo.disclaimer_en
    : isEs
      ? "Modelo experimental local · CIRYN-1-Small (10.62M parámetros) · CPU FP32"
      : "Local experimental model · CIRYN-1-Small (10.62M parameters) · CPU FP32";

  const canSend = draft.trim().length > 0 && draft.length <= MAX_INPUT_CHARS && !isStreaming;

  return (
    <section className="flex min-w-0 flex-1 flex-col bg-[var(--canvas)]">
      {/* Top header */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-[var(--border)] px-4">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            className="flex h-10 w-10 items-center justify-center rounded-lg border border-[var(--border)] text-[var(--ink-secondary)] hover:bg-[var(--elevated)] hover:text-[var(--ink-primary)] md:hidden"
            aria-label={isEs ? "Abrir historial" : "Open history"}
          >
            <List size={18} />
          </button>
          <h1 className="truncate text-sm font-semibold tracking-[-0.01em] text-[var(--ink-primary)]">
            {conversation.title}
          </h1>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {/* Quick ES/EN segmented control */}
          <div
            className="flex rounded-lg border border-[var(--border)] bg-[var(--surface)] p-0.5"
            role="group"
            aria-label={isEs ? "Idioma del sistema" : "System language"}
          >
            {(["es", "en"] as const).map((code) => {
              const active = language === code;
              return (
                <button
                  key={code}
                  type="button"
                  onClick={() => onChangeLanguage(code)}
                  className={`font-mono-tabular rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
                    active
                      ? "bg-[var(--elevated)] text-[var(--ink-primary)]"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {code.toUpperCase()}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            className="flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--elevated)] hover:text-[var(--ink-primary)]"
            title={
              theme === "dark"
                ? isEs
                  ? "Cambiar a tema claro"
                  : "Switch to light theme"
                : isEs
                  ? "Cambiar a tema oscuro"
                  : "Switch to dark theme"
            }
            aria-label={isEs ? "Alternar tema visual" : "Toggle color theme"}
          >
            {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
          </button>

          <button
            type="button"
            onClick={onToggleInspector}
            className={`flex h-9 w-9 items-center justify-center rounded-lg border transition-colors ${
              inspectorOpen
                ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink-secondary)] hover:bg-[var(--elevated)] hover:text-[var(--ink-primary)]"
            }`}
            title={isEs ? "Panel de parámetros y modelo" : "Parameters & model inspector"}
            aria-label={isEs ? "Alternar inspector" : "Toggle inspector"}
          >
            <SlidersHorizontal size={16} />
          </button>
        </div>
      </header>

      {/* Scrollable conversation area */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
        <div className="mx-auto flex w-full max-w-[740px] flex-col gap-6">
          {conversation.messages.length === 0 && !isStreaming ? (
            <div className="my-auto flex flex-col gap-6 py-8">
              <div className="space-y-2.5">
                <div className="inline-flex items-center gap-2 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent)]">
                  <Cube size={14} weight="duotone" />
                  <span className="font-mono-tabular">
                    {modelInfo?.release_version ?? "CIRYN-1-small-v1.1.0-beta"}
                  </span>
                </div>
                <h2 className="text-xl font-semibold tracking-[-0.02em] text-[var(--ink-primary)] sm:text-2xl">
                  {isEs
                    ? "Estación conversacional local CIRYN-1"
                    : "CIRYN-1 Local Conversational Workstation"}
                </h2>
                <p className="max-w-[60ch] text-sm leading-relaxed text-[var(--ink-secondary)]">
                  {isEs
                    ? "Modelo bilingüe experimental (10.62M parámetros) ejecutado al 100 % en tu CPU local vía FastAPI y streaming SSE, sin conexión a APIs externas."
                    : "Experimental bilingual language model (10.62M parameters) running 100% locally on your CPU via FastAPI and SSE streaming, with zero external API calls."}
                </p>
              </div>

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                {starters.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() => onSend(item.prompt)}
                    className="group flex flex-col items-start gap-1 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3.5 text-left transition-colors hover:border-[var(--accent-border)] hover:bg-[var(--elevated)]"
                  >
                    <span className="font-mono-tabular text-[10px] uppercase tracking-[0.06em] text-[var(--accent)]">
                      {item.label}
                    </span>
                    <span className="text-xs leading-relaxed text-[var(--ink-primary)]">
                      {item.prompt}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <>
              {conversation.messages.map((msg) =>
                msg.role === "user" ? (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl border border-[var(--border-strong)] bg-[var(--elevated)] px-4 py-2.5 text-[15px] leading-[1.6] text-[var(--ink-primary)] sm:max-w-[75%]">
                      <p className="whitespace-pre-wrap break-words">{msg.content}</p>
                    </div>
                  </div>
                ) : (
                  <article key={msg.id} className="flex items-start gap-3">
                    <div
                      className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                      aria-hidden="true"
                    >
                      <Cube size={15} weight="duotone" />
                    </div>
                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div className="text-xs font-semibold tracking-[-0.01em] text-[var(--ink-primary)]">
                        CIRYN-1
                      </div>
                      <div className="max-w-[65ch] whitespace-pre-wrap break-words text-[15px] leading-[1.65] text-[var(--ink-primary)]">
                        {msg.content || (
                          <span className="italic text-[var(--ink-tertiary)]">
                            {isEs ? "(Respuesta vacía)" : "(Empty reply)"}
                          </span>
                        )}
                      </div>
                      {msg.sources && msg.sources.length > 0 && (
                        <SourcesDisclosure
                          sources={msg.sources}
                          retrievalMs={msg.ragRetrievalMs}
                          isEs={isEs}
                        />
                      )}
                      {msg.timing && msg.usage && (
                        <div className="font-mono-tabular flex flex-wrap items-center gap-x-2 gap-y-0.5 pt-0.5 text-[11px] text-[var(--ink-tertiary)]">
                          <span>{msg.timing.tokens_per_sec.toFixed(1)} tok/s</span>
                          <span>·</span>
                          <span>TTFT {msg.timing.ttft_ms.toFixed(1)} ms</span>
                          <span>·</span>
                          <span>{msg.usage.generated_tokens} tok</span>
                          <span>·</span>
                          <span>{msg.finishReason ?? "done"}</span>
                          {msg.usage.truncated_turns > 0 && (
                            <>
                              <span>·</span>
                              <span style={{ color: "var(--amber)" }}>
                                {isEs
                                  ? `${msg.usage.truncated_turns} turnos recortados`
                                  : `${msg.usage.truncated_turns} turns trimmed`}
                              </span>
                            </>
                          )}
                        </div>
                      )}
                    </div>
                  </article>
                )
              )}

              {isStreaming && (
                <article className="flex items-start gap-3" aria-live="polite">
                  <div
                    className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    aria-hidden="true"
                  >
                    <Cube size={15} weight="duotone" />
                  </div>
                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center gap-2 text-xs font-semibold text-[var(--ink-primary)]">
                      <span>CIRYN-1</span>
                      <span className="font-mono-tabular text-[10px] font-normal text-[var(--accent)]">
                        {isEs ? "generando..." : "streaming..."}
                      </span>
                      {streamingSources.length > 0 && (
                        <span className="font-mono-tabular inline-flex items-center gap-1 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] font-normal text-[var(--accent)]">
                          <BookOpenText size={11} />
                          {isEs
                            ? `${streamingSources.length} fuente${streamingSources.length > 1 ? "s" : ""} local${streamingSources.length > 1 ? "es" : ""}`
                            : `${streamingSources.length} local source${streamingSources.length > 1 ? "s" : ""}`}
                          {typeof streamingRagMs === "number"
                            ? ` · ${streamingRagMs.toFixed(1)} ms`
                            : ""}
                        </span>
                      )}
                    </div>
                    {streamingText ? (
                      <div className="max-w-[65ch] whitespace-pre-wrap break-words text-[15px] leading-[1.65] text-[var(--ink-primary)]">
                        {streamingText}
                        <span className="ciryn-caret" aria-hidden="true" />
                      </div>
                    ) : (
                      <div className="space-y-2 pt-1" aria-label={isEs ? "Cargando respuesta" : "Loading reply"}>
                        <div className="ciryn-skeleton h-3.5 w-3/4 rounded bg-[var(--elevated-hover)]" />
                        <div className="ciryn-skeleton h-3.5 w-1/2 rounded bg-[var(--elevated-hover)]" />
                      </div>
                    )}
                  </div>
                </article>
              )}
            </>
          )}
        </div>
      </div>

      {/* Composer dock */}
      <div className="shrink-0 border-t border-[var(--border)] bg-[var(--canvas)] px-4 pb-3 pt-3 sm:px-8">
        <div className="mx-auto w-full max-w-[740px] space-y-2">
          {errorMessage && (
            <div
              role="alert"
              className="flex items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-xs"
              style={{
                borderColor:
                  errorKind === "busy"
                    ? "rgba(245, 158, 11, 0.35)"
                    : "rgba(248, 113, 113, 0.35)",
                backgroundColor:
                  errorKind === "busy" ? "var(--amber-soft)" : "var(--coral-soft)",
                color: "var(--ink-primary)",
              }}
            >
              <div className="flex items-center gap-2 min-w-0">
                <WarningCircle
                  size={16}
                  className="shrink-0"
                  style={{ color: errorKind === "busy" ? "var(--amber)" : "var(--coral)" }}
                />
                <span className="break-words">{errorMessage}</span>
              </div>
              {errorKind === "network" && (
                <button
                  type="button"
                  onClick={onRetryConnection}
                  className="flex shrink-0 items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1 text-[11px] font-medium hover:bg-[var(--elevated)]"
                >
                  <ArrowClockwise size={13} />
                  <span>{isEs ? "Reintentar" : "Retry"}</span>
                </button>
              )}
            </div>
          )}

          <div className="flex items-end gap-2 rounded-2xl border border-[var(--border-strong)] bg-[var(--surface)] p-2 transition-colors focus-within:border-[var(--accent)]">
            <textarea
              ref={textareaRef}
              value={draft}
              onChange={(e) => onDraftChange(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (canSend) onSend();
                }
              }}
              rows={1}
              maxLength={MAX_INPUT_CHARS}
              placeholder={
                isEs
                  ? "Escribe un mensaje o prompt para CIRYN-1..."
                  : "Write a message or prompt for CIRYN-1..."
              }
              aria-label={isEs ? "Mensaje para CIRYN-1" : "Message for CIRYN-1"}
              className="max-h-40 min-h-[42px] flex-1 resize-none bg-transparent px-2.5 py-2 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-tertiary)] focus:outline-none"
            />

            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                disabled={!ragAvailable}
                onClick={() => onToggleRag(!ragEnabled)}
                title={
                  isEs
                    ? "Alternar conocimiento local SQLite FTS5 (Mini-RAG)"
                    : "Toggle local SQLite FTS5 knowledge (Mini-RAG)"
                }
                className={`font-mono-tabular hidden items-center gap-1 rounded-lg border px-2 py-1 text-[10px] font-medium transition-colors disabled:opacity-40 sm:inline-flex ${
                  ragAvailable && ragEnabled
                    ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border)] bg-[var(--canvas)] text-[var(--ink-tertiary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <Database size={11} />
                <span>{ragAvailable && ragEnabled ? "RAG ON" : "RAG OFF"}</span>
              </button>
              <span
                className={`font-mono-tabular hidden text-[10px] sm:inline ${
                  draft.length > MAX_INPUT_CHARS - 100
                    ? "text-[var(--amber)]"
                    : "text-[var(--ink-tertiary)]"
                }`}
              >
                {draft.length}/{MAX_INPUT_CHARS}
              </span>

              {isStreaming ? (
                <button
                  type="button"
                  onClick={onStop}
                  className="flex h-11 w-11 items-center justify-center rounded-xl border border-[var(--coral)] bg-[var(--coral-soft)] text-[var(--coral)] transition-transform duration-150 hover:opacity-90 active:scale-[0.97]"
                  title={isEs ? "Detener generación" : "Stop generation"}
                  aria-label={isEs ? "Detener generación" : "Stop generation"}
                >
                  <Stop size={18} weight="fill" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => onSend()}
                  disabled={!canSend}
                  className="flex h-11 w-11 items-center justify-center rounded-xl bg-[var(--accent)] text-[var(--accent-ink)] transition-transform duration-150 hover:bg-[var(--accent-hover)] active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40"
                  title={isEs ? "Enviar mensaje" : "Send message"}
                  aria-label={isEs ? "Enviar mensaje" : "Send message"}
                >
                  <ArrowRight size={18} weight="bold" />
                </button>
              )}
            </div>
          </div>

          <p className="text-center text-[11px] text-[var(--ink-tertiary)]">{disclaimer}</p>
        </div>
      </div>
    </section>
  );
}
