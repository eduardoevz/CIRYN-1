"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChatWorkspace } from "@/components/ChatWorkspace";
import { InspectorPanel } from "@/components/InspectorPanel";
import { Sidebar } from "@/components/Sidebar";
import { CirynApiError, fetchHealth, fetchModelInfo, streamChat } from "@/lib/cirynApi";
import {
  DEFAULT_GENERATION_SETTINGS,
  DEFAULT_PREFERENCES,
  createConversation,
  deleteConversation,
  deriveTitleFromPrompt,
  exportConversationJson,
  exportConversationMarkdown,
  generateId,
  loadConversations,
  loadPreferences,
  renameConversation,
  saveConversations,
  savePreferences,
} from "@/lib/storage";
import type {
  ChatLanguage,
  ChatMessagePayload,
  GenerationSettings,
  HealthResponse,
  ModelInfoResponse,
  RAGSource,
  StoredConversation,
  StoredMessage,
  StudioPreferences,
} from "@/lib/types";

function triggerDownload(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function CirynApp() {
  const [hydrated, setHydrated] = useState(false);
  const [conversations, setConversations] = useState<StoredConversation[]>(() => [
    createConversation("es"),
  ]);
  const [activeId, setActiveId] = useState<string>("");
  const [prefs, setPrefs] = useState<StudioPreferences>(DEFAULT_PREFERENCES);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [draft, setDraft] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const [streamingSources, setStreamingSources] = useState<RAGSource[]>([]);
  const [streamingRagMs, setStreamingRagMs] = useState<number | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [errorKind, setErrorKind] = useState<string | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const streamingBufferRef = useRef<string>("");
  const streamingSourcesRef = useRef<RAGSource[]>([]);
  const streamingRagMsRef = useRef<number | null>(null);

  // Hydrate conversations & preferences from localStorage safely on client mount
  useEffect(() => {
    const savedPrefs = loadPreferences();
    const savedConvs = loadConversations();
    const initialConvs =
      savedConvs.length > 0 ? savedConvs : [createConversation(savedPrefs.language)];
    setPrefs(savedPrefs);
    setConversations(initialConvs);
    setActiveId(initialConvs[0]!.id);
    setHydrated(true);
  }, []);

  // Sync theme attribute on <html>
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", prefs.theme);
    document.documentElement.lang = prefs.language;
  }, [prefs.theme, prefs.language]);

  // Persist changes after hydration
  useEffect(() => {
    if (!hydrated) return;
    saveConversations(conversations);
  }, [conversations, hydrated]);

  useEffect(() => {
    if (!hydrated) return;
    savePreferences(prefs);
  }, [prefs, hydrated]);

  const refreshBackendStatus = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      if (h.model_loaded) {
        setErrorMessage((prev) => (errorKind === "network" ? null : prev));
        setErrorKind((prev) => (prev === "network" ? null : prev));
      }
      if (h.model_loaded && !modelInfo) {
        const info = await fetchModelInfo();
        setModelInfo(info);
      }
    } catch {
      setHealth(null);
    }
  }, [errorKind, modelInfo]);

  useEffect(() => {
    void refreshBackendStatus();
    const timer = window.setInterval(() => {
      void refreshBackendStatus();
    }, 10000);
    return () => window.clearInterval(timer);
  }, [refreshBackendStatus]);

  const activeConversation = useMemo(() => {
    return conversations.find((c) => c.id === activeId) ?? conversations[0]!;
  }, [conversations, activeId]);

  const lastAssistantMsg = useMemo(() => {
    for (let i = activeConversation.messages.length - 1; i >= 0; i -= 1) {
      const msg = activeConversation.messages[i];
      if (msg?.role === "assistant") return msg;
    }
    return null;
  }, [activeConversation.messages]);

  const handleCreateConversation = useCallback(() => {
    if (isStreaming) return;
    const fresh = createConversation(prefs.language);
    setConversations((prev) => [fresh, ...prev]);
    setActiveId(fresh.id);
    setErrorMessage(null);
    setErrorKind(null);
  }, [isStreaming, prefs.language]);

  const handleSelectConversation = useCallback(
    (id: string) => {
      if (isStreaming) return;
      setActiveId(id);
      setErrorMessage(null);
      setErrorKind(null);
    },
    [isStreaming]
  );

  const handleRenameConversation = useCallback((id: string, title: string) => {
    setConversations((prev) => renameConversation(prev, id, title));
  }, []);

  const handleDeleteConversation = useCallback(
    (id: string) => {
      if (isStreaming && id === activeConversation.id) return;
      setConversations((prev) => {
        const remaining = deleteConversation(prev, id);
        if (remaining.length === 0) {
          const fresh = createConversation(prefs.language);
          setActiveId(fresh.id);
          return [fresh];
        }
        if (id === activeConversation.id) {
          setActiveId(remaining[0]!.id);
        }
        return remaining;
      });
    },
    [activeConversation.id, isStreaming, prefs.language]
  );

  const handleChangeLanguage = useCallback(
    (lang: ChatLanguage) => {
      setPrefs((prev) => ({ ...prev, language: lang }));
      setConversations((prev) =>
        prev.map((c) => (c.id === activeConversation.id ? { ...c, language: lang } : c))
      );
    },
    [activeConversation.id]
  );

  const handleUpdateSettings = useCallback((patch: Partial<GenerationSettings>) => {
    setPrefs((prev) => ({
      ...prev,
      generation: { ...prev.generation, ...patch },
    }));
  }, []);

  const handleResetDefaults = useCallback(() => {
    const serverDefaults = modelInfo?.default_generation;
    setPrefs((prev) => ({
      ...prev,
      generation: serverDefaults
        ? {
            max_new_tokens: serverDefaults.max_new_tokens,
            temperature: serverDefaults.temperature,
            top_k: serverDefaults.top_k,
            top_p: serverDefaults.top_p,
            min_p: serverDefaults.min_p ?? DEFAULT_GENERATION_SETTINGS.min_p,
            repetition_penalty: serverDefaults.repetition_penalty,
            no_repeat_ngram_size: serverDefaults.no_repeat_ngram_size,
            seed: null,
          }
        : { ...DEFAULT_GENERATION_SETTINGS },
    }));
  }, [modelInfo]);

  const handleStop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const handleSend = useCallback(
    async (overrideText?: string) => {
      const content = (overrideText ?? draft).trim();
      if (!content || isStreaming) return;

      const targetConvId = activeConversation.id;
      const now = new Date().toISOString();
      const userMsg: StoredMessage = {
        id: generateId("usr"),
        role: "user",
        content,
        createdAt: now,
      };

      const shouldAutoTitle = activeConversation.messages.length === 0;
      const nextHistory = [...activeConversation.messages, userMsg];

      setConversations((prev) =>
        prev.map((c) =>
          c.id === targetConvId
            ? {
                ...c,
                title: shouldAutoTitle ? deriveTitleFromPrompt(content) : c.title,
                language: prefs.language,
                updatedAt: now,
                messages: nextHistory,
              }
            : c
        )
      );
      if (overrideText === undefined) setDraft("");
      setErrorMessage(null);
      setErrorKind(null);
      setIsStreaming(true);
      setStreamingText("");
      setStreamingSources([]);
      setStreamingRagMs(null);
      streamingBufferRef.current = "";
      streamingSourcesRef.current = [];
      streamingRagMsRef.current = null;

      const payloadMessages: ChatMessagePayload[] = nextHistory.map((m) => ({
        role: m.role,
        content: m.content,
      }));

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await streamChat(
          {
            messages: payloadMessages,
            language: prefs.language,
            stream: true,
            max_new_tokens: prefs.generation.max_new_tokens,
            temperature: prefs.generation.temperature,
            top_k: prefs.generation.top_k,
            top_p: prefs.generation.top_p,
            min_p: prefs.generation.min_p,
            repetition_penalty: prefs.generation.repetition_penalty,
            no_repeat_ngram_size: prefs.generation.no_repeat_ngram_size,
            seed: prefs.generation.seed,
            rag_enabled: prefs.ragEnabled,
            rag_top_k: prefs.ragTopK,
          },
          {
            onSources: (payload) => {
              streamingSourcesRef.current = payload.sources;
              streamingRagMsRef.current = payload.retrieval_ms;
              setStreamingSources(payload.sources);
              setStreamingRagMs(payload.retrieval_ms);
            },
            onDelta: (delta) => {
              if (!delta.text) return;
              streamingBufferRef.current += delta.text;
              setStreamingText(streamingBufferRef.current);
            },
            onDone: (done) => {
              const resolvedSources =
                done.sources && done.sources.length > 0
                  ? done.sources
                  : streamingSourcesRef.current;
              const resolvedRagMs =
                done.rag_retrieval_ms !== undefined
                  ? done.rag_retrieval_ms
                  : streamingRagMsRef.current;
              const asstMsg: StoredMessage = {
                id: generateId("ast"),
                role: "assistant",
                content: done.reply || streamingBufferRef.current.trim(),
                createdAt: new Date().toISOString(),
                finishReason: done.finish_reason,
                usage: done.usage,
                timing: done.timing,
                modelVersion: done.model_version,
                sources: resolvedSources.length > 0 ? resolvedSources : undefined,
                ragRetrievalMs: resolvedRagMs,
              };
              setConversations((prev) =>
                prev.map((c) =>
                  c.id === targetConvId
                    ? {
                        ...c,
                        updatedAt: asstMsg.createdAt,
                        messages: [...c.messages, asstMsg],
                      }
                    : c
                )
              );
            },
          },
          { signal: controller.signal }
        );
      } catch (err) {
        if (err instanceof CirynApiError && err.kind === "aborted") {
          const partial = streamingBufferRef.current.trim();
          if (partial) {
            const abortedMsg: StoredMessage = {
              id: generateId("ast"),
              role: "assistant",
              content: partial,
              createdAt: new Date().toISOString(),
              finishReason: "aborted",
              modelVersion: modelInfo?.release_version,
            };
            setConversations((prev) =>
              prev.map((c) =>
                c.id === targetConvId
                  ? {
                      ...c,
                      updatedAt: abortedMsg.createdAt,
                      messages: [...c.messages, abortedMsg],
                    }
                  : c
              )
            );
          }
        } else if (err instanceof CirynApiError) {
          setErrorKind(err.kind);
          if (err.kind === "busy") {
            setErrorMessage(
              prefs.language === "es"
                ? `CIRYN-1 está ocupado generando otra respuesta en CPU (HTTP 429). Reintenta en ${err.retryAfterSeconds ?? 2} s.`
                : `CIRYN-1 is busy generating another response on CPU (HTTP 429). Retry in ${err.retryAfterSeconds ?? 2} s.`
            );
          } else {
            setErrorMessage(err.message);
          }
        } else {
          setErrorKind("unknown");
          setErrorMessage(
            err instanceof Error ? err.message : "Error inesperado comunicando con CIRYN-1."
          );
        }
      } finally {
        abortRef.current = null;
        streamingBufferRef.current = "";
        streamingSourcesRef.current = [];
        streamingRagMsRef.current = null;
        setStreamingText("");
        setStreamingSources([]);
        setStreamingRagMs(null);
        setIsStreaming(false);
        void refreshBackendStatus();
      }
    },
    [activeConversation, draft, isStreaming, modelInfo, prefs, refreshBackendStatus]
  );

  const handleExportMd = useCallback((conv: StoredConversation) => {
    const slug = conv.title.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 36) || "ciryn-chat";
    triggerDownload(`${slug}.md`, exportConversationMarkdown(conv), "text/markdown;charset=utf-8");
  }, []);

  const handleExportJson = useCallback((conv: StoredConversation) => {
    const slug = conv.title.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 36) || "ciryn-chat";
    triggerDownload(
      `${slug}.json`,
      exportConversationJson(conv),
      "application/json;charset=utf-8"
    );
  }, []);

  return (
    <main className="flex h-[100dvh] min-h-[100dvh] w-full overflow-hidden bg-[var(--canvas)] text-[var(--ink-primary)]">
      <Sidebar
        conversations={conversations}
        activeId={activeConversation.id}
        language={prefs.language}
        health={health}
        releaseVersion={modelInfo?.release_version ?? "CIRYN-1-small-v1.1.0-beta"}
        isGenerating={isStreaming}
        isMobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        onSelect={handleSelectConversation}
        onCreate={handleCreateConversation}
        onRename={handleRenameConversation}
        onDelete={handleDeleteConversation}
        onExportMarkdown={handleExportMd}
        onExportJson={handleExportJson}
      />

      <ChatWorkspace
        conversation={activeConversation}
        language={prefs.language}
        theme={prefs.theme}
        ragEnabled={prefs.ragEnabled}
        modelInfo={modelInfo}
        draft={draft}
        isStreaming={isStreaming}
        streamingText={streamingText}
        streamingSources={streamingSources}
        streamingRagMs={streamingRagMs}
        errorMessage={errorMessage}
        errorKind={errorKind}
        inspectorOpen={prefs.inspectorOpen}
        onDraftChange={setDraft}
        onSend={handleSend}
        onStop={handleStop}
        onRetryConnection={() => void refreshBackendStatus()}
        onChangeLanguage={handleChangeLanguage}
        onToggleRag={(enabled) => setPrefs((prev) => ({ ...prev, ragEnabled: enabled }))}
        onToggleTheme={() =>
          setPrefs((prev) => ({ ...prev, theme: prev.theme === "dark" ? "light" : "dark" }))
        }
        onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
        onToggleInspector={() =>
          setPrefs((prev) => ({ ...prev, inspectorOpen: !prev.inspectorOpen }))
        }
      />

      <InspectorPanel
        open={prefs.inspectorOpen}
        language={prefs.language}
        ragEnabled={prefs.ragEnabled}
        ragTopK={prefs.ragTopK}
        settings={prefs.generation}
        modelInfo={modelInfo}
        health={health}
        lastUsage={lastAssistantMsg?.usage ?? null}
        lastTiming={lastAssistantMsg?.timing ?? null}
        onClose={() => setPrefs((prev) => ({ ...prev, inspectorOpen: false }))}
        onChangeLanguage={handleChangeLanguage}
        onToggleRag={(enabled) => setPrefs((prev) => ({ ...prev, ragEnabled: enabled }))}
        onChangeRagTopK={(topK) => setPrefs((prev) => ({ ...prev, ragTopK: topK }))}
        onUpdateSettings={handleUpdateSettings}
        onResetDefaults={handleResetDefaults}
      />
    </main>
  );
}
