"use client";

import {
  ChatText,
  Check,
  Cube,
  DownloadSimple,
  PencilSimple,
  Plus,
  Trash,
  X,
} from "@phosphor-icons/react";
import { useState } from "react";
import type { ChatLanguage, HealthResponse, StoredConversation } from "@/lib/types";

interface SidebarProps {
  conversations: StoredConversation[];
  activeId: string;
  language: ChatLanguage;
  health: HealthResponse | null;
  releaseVersion: string;
  isGenerating: boolean;
  isMobileOpen: boolean;
  onCloseMobile: () => void;
  onSelect: (id: string) => void;
  onCreate: () => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
  onExportMarkdown: (conv: StoredConversation) => void;
  onExportJson: (conv: StoredConversation) => void;
}

export function Sidebar({
  conversations,
  activeId,
  language,
  health,
  releaseVersion,
  isGenerating,
  isMobileOpen,
  onCloseMobile,
  onSelect,
  onCreate,
  onRename,
  onDelete,
  onExportMarkdown,
  onExportJson,
}: SidebarProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");

  const isEs = language === "es";
  const shortVersion = releaseVersion.replace(/^CIRYN-1-small-/, "");

  const startEditing = (conv: StoredConversation) => {
    setEditingId(conv.id);
    setDraftTitle(conv.title);
  };

  const commitEdit = () => {
    if (editingId && draftTitle.trim()) {
      onRename(editingId, draftTitle.trim());
    }
    setEditingId(null);
    setDraftTitle("");
  };

  const statusTone = !health
    ? { color: "var(--coral)", label: isEs ? "API desconectada" : "API offline" }
    : health.busy || isGenerating
      ? { color: "var(--amber)", label: isEs ? "Generando en CPU" : "Generating on CPU" }
      : { color: "var(--emerald)", label: isEs ? "API local activa" : "Local API online" };

  return (
    <>
      {isMobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/50 md:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[264px] flex-col border-r border-[var(--border)] bg-[var(--surface)] transition-transform duration-200 ease-out md:static md:translate-x-0 ${
          isMobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
        aria-label={isEs ? "Historial de conversaciones" : "Conversation history"}
      >
        {/* Brand header */}
        <div className="flex items-center justify-between border-b border-[var(--border)] px-4 py-3.5">
          <div className="flex items-center gap-2.5 min-w-0">
            <div
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
              aria-hidden="true"
            >
              <Cube size={19} weight="duotone" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-[-0.02em] text-[var(--ink-primary)]">
                  CIRYN-1
                </span>
                <span className="font-mono-tabular truncate rounded border border-[var(--border-strong)] bg-[var(--elevated)] px-1.5 py-0.5 text-[10px] text-[var(--ink-secondary)]">
                  {shortVersion}
                </span>
              </div>
              <p className="text-[11px] text-[var(--ink-tertiary)]">Local Research Studio</p>
            </div>
          </div>

          <button
            type="button"
            onClick={onCloseMobile}
            className="flex h-9 w-9 items-center justify-center rounded-lg text-[var(--ink-secondary)] hover:bg-[var(--elevated)] md:hidden"
            aria-label={isEs ? "Cerrar barra lateral" : "Close sidebar"}
          >
            <X size={18} />
          </button>
        </div>

        {/* New conversation CTA */}
        <div className="p-3">
          <button
            type="button"
            onClick={() => {
              onCreate();
              onCloseMobile();
            }}
            className="flex min-h-[42px] w-full items-center justify-center gap-2 rounded-[10px] border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-2 text-xs font-medium text-[var(--accent)] transition-transform duration-150 hover:bg-[var(--accent)] hover:text-[var(--accent-ink)] active:scale-[0.98]"
          >
            <Plus size={15} weight="bold" />
            <span>{isEs ? "Nueva conversación" : "New conversation"}</span>
          </button>
        </div>

        {/* Conversation list */}
        <div className="flex-1 overflow-y-auto px-2 pb-3">
          <div className="px-2 pb-1.5 pt-1 text-[10px] font-medium uppercase tracking-[0.08em] text-[var(--ink-tertiary)]">
            {isEs ? `Historial local (${conversations.length})` : `Local history (${conversations.length})`}
          </div>

          <ul className="space-y-1">
            {conversations.map((conv) => {
              const isActive = conv.id === activeId;
              const isEditing = editingId === conv.id;

              return (
                <li
                  key={conv.id}
                  className={`group rounded-[10px] border transition-colors ${
                    isActive
                      ? "border-[var(--border-strong)] bg-[var(--elevated)]"
                      : "border-transparent hover:bg-[var(--elevated)]/60"
                  }`}
                >
                  {isEditing ? (
                    <div className="flex items-center gap-1 p-1.5">
                      <input
                        type="text"
                        value={draftTitle}
                        onChange={(e) => setDraftTitle(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") commitEdit();
                          if (e.key === "Escape") setEditingId(null);
                        }}
                        autoFocus
                        maxLength={80}
                        className="w-full rounded bg-[var(--canvas)] px-2 py-1 text-xs text-[var(--ink-primary)] outline-none ring-1 ring-[var(--accent)]"
                      />
                      <button
                        type="button"
                        onClick={commitEdit}
                        className="flex h-7 w-7 shrink-0 items-center justify-center rounded text-[var(--accent)] hover:bg-[var(--canvas)]"
                        aria-label={isEs ? "Guardar nombre" : "Save title"}
                      >
                        <Check size={14} />
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center gap-1 px-2 py-2">
                      <button
                        type="button"
                        onClick={() => {
                          onSelect(conv.id);
                          onCloseMobile();
                        }}
                        className="flex min-w-0 flex-1 items-center gap-2 text-left"
                      >
                        <ChatText
                          size={15}
                          className={
                            isActive
                              ? "shrink-0 text-[var(--accent)]"
                              : "shrink-0 text-[var(--ink-tertiary)]"
                          }
                        />
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-xs font-medium text-[var(--ink-primary)]">
                            {conv.title}
                          </div>
                          <div className="font-mono-tabular text-[10px] text-[var(--ink-tertiary)]">
                            {conv.language.toUpperCase()} · {conv.messages.length}{" "}
                            {isEs ? "msg" : "msg"}
                          </div>
                        </div>
                      </button>

                      <div className="flex shrink-0 items-center opacity-100 md:opacity-0 md:group-hover:opacity-100 md:focus-within:opacity-100">
                        <button
                          type="button"
                          onClick={() => startEditing(conv)}
                          title={isEs ? "Renombrar" : "Rename"}
                          aria-label={isEs ? "Renombrar conversación" : "Rename conversation"}
                          className="flex h-7 w-7 items-center justify-center rounded text-[var(--ink-secondary)] hover:bg-[var(--canvas)] hover:text-[var(--ink-primary)]"
                        >
                          <PencilSimple size={13} />
                        </button>
                        <button
                          type="button"
                          onClick={() => onExportMarkdown(conv)}
                          title={isEs ? "Exportar Markdown" : "Export Markdown"}
                          aria-label={isEs ? "Exportar Markdown" : "Export Markdown"}
                          className="flex h-7 w-7 items-center justify-center rounded text-[var(--ink-secondary)] hover:bg-[var(--canvas)] hover:text-[var(--ink-primary)]"
                        >
                          <DownloadSimple size={13} />
                        </button>
                        <button
                          type="button"
                          onClick={() => onDelete(conv.id)}
                          title={isEs ? "Eliminar" : "Delete"}
                          aria-label={isEs ? "Eliminar conversación" : "Delete conversation"}
                          className="flex h-7 w-7 items-center justify-center rounded text-[var(--ink-secondary)] hover:bg-[var(--coral-soft)] hover:text-[var(--coral)]"
                        >
                          <Trash size={13} />
                        </button>
                      </div>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        </div>

        {/* Export JSON shortcut for active thread + Local API live status footer */}
        <div className="border-t border-[var(--border)] p-3 space-y-2">
          {conversations.find((c) => c.id === activeId)?.messages.length ? (
            <button
              type="button"
              onClick={() => {
                const active = conversations.find((c) => c.id === activeId);
                if (active) onExportJson(active);
              }}
              className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-[var(--border)] px-2.5 py-1.5 text-[11px] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--elevated)] hover:text-[var(--ink-primary)]"
            >
              <DownloadSimple size={13} />
              <span>{isEs ? "Exportar conversación JSON" : "Export thread JSON"}</span>
            </button>
          ) : null}

          <div className="flex items-center justify-between rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-2.5 py-2">
            <div className="flex items-center gap-2 min-w-0">
              <span
                className="h-2 w-2 shrink-0 rounded-full"
                style={{ backgroundColor: statusTone.color }}
              />
              <span className="truncate text-[11px] font-medium text-[var(--ink-primary)]">
                {statusTone.label}
              </span>
            </div>
            {health && (
              <span className="font-mono-tabular shrink-0 text-[10px] text-[var(--ink-secondary)]">
                {Math.round(health.ram_rss_mb)} MB
              </span>
            )}
          </div>
        </div>
      </aside>
    </>
  );
}
