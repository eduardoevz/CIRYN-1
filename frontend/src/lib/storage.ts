import type {
  ChatLanguage,
  GenerationSettings,
  StoredConversation,
  StudioPreferences,
} from "./types";

export const CONVERSATIONS_STORAGE_KEY = "ciryn1.conversations.v1";
export const PREFERENCES_STORAGE_KEY = "ciryn1.preferences.v1";

export const DEFAULT_GENERATION_SETTINGS: GenerationSettings = {
  max_new_tokens: 128,
  temperature: 0.45,
  top_k: 20,
  top_p: 0.85,
  min_p: 0.08,
  repetition_penalty: 1.15,
  no_repeat_ngram_size: 4,
  seed: null,
};

export const DEFAULT_PREFERENCES: StudioPreferences = {
  theme: "dark",
  language: "es",
  inspectorOpen: true,
  ragEnabled: true,
  ragTopK: 2,
  generation: { ...DEFAULT_GENERATION_SETTINGS },
};

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

function resolveStorage(custom?: StorageLike): StorageLike | null {
  if (custom) return custom;
  if (typeof window !== "undefined" && window.localStorage) {
    return window.localStorage;
  }
  return null;
}

export function generateId(prefix = "id"): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}_${crypto.randomUUID().slice(0, 12)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

export function createConversation(
  language: ChatLanguage = "es",
  title?: string
): StoredConversation {
  const now = new Date().toISOString();
  return {
    id: generateId("conv"),
    title: title ?? (language === "es" ? "Nueva conversación" : "New conversation"),
    language,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

export function deriveTitleFromPrompt(prompt: string, maxLen = 44): string {
  const clean = prompt.replace(/\s+/g, " ").trim();
  if (!clean) return "Conversación";
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, maxLen - 1).trimEnd()}…`;
}

export function loadConversations(storage?: StorageLike): StoredConversation[] {
  const store = resolveStorage(storage);
  if (!store) return [];
  try {
    const raw = store.getItem(CONVERSATIONS_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((item): item is StoredConversation => {
        if (!item || typeof item !== "object") return false;
        const c = item as Partial<StoredConversation>;
        return (
          typeof c.id === "string" &&
          typeof c.title === "string" &&
          (c.language === "es" || c.language === "en") &&
          Array.isArray(c.messages)
        );
      })
      .sort((a, b) => (b.updatedAt || "").localeCompare(a.updatedAt || ""));
  } catch {
    return [];
  }
}

export function saveConversations(
  conversations: StoredConversation[],
  storage?: StorageLike
): boolean {
  const store = resolveStorage(storage);
  if (!store) return false;
  try {
    store.setItem(CONVERSATIONS_STORAGE_KEY, JSON.stringify(conversations));
    return true;
  } catch {
    return false;
  }
}

export function renameConversation(
  conversations: StoredConversation[],
  id: string,
  newTitle: string
): StoredConversation[] {
  const clean = newTitle.replace(/\s+/g, " ").trim();
  if (!clean) return conversations;
  const now = new Date().toISOString();
  return conversations.map((conv) =>
    conv.id === id ? { ...conv, title: clean.slice(0, 80), updatedAt: now } : conv
  );
}

export function deleteConversation(
  conversations: StoredConversation[],
  id: string
): StoredConversation[] {
  return conversations.filter((conv) => conv.id !== id);
}

export function loadPreferences(storage?: StorageLike): StudioPreferences {
  const store = resolveStorage(storage);
  if (!store) return { ...DEFAULT_PREFERENCES, generation: { ...DEFAULT_GENERATION_SETTINGS } };
  try {
    const raw = store.getItem(PREFERENCES_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_PREFERENCES, generation: { ...DEFAULT_GENERATION_SETTINGS } };
    const parsed = JSON.parse(raw) as Partial<StudioPreferences>;
    const rawTopK = typeof parsed.ragTopK === "number" ? parsed.ragTopK : DEFAULT_PREFERENCES.ragTopK;
    return {
      theme: parsed.theme === "light" ? "light" : "dark",
      language: parsed.language === "en" ? "en" : "es",
      inspectorOpen: typeof parsed.inspectorOpen === "boolean" ? parsed.inspectorOpen : true,
      ragEnabled:
        typeof parsed.ragEnabled === "boolean" ? parsed.ragEnabled : DEFAULT_PREFERENCES.ragEnabled,
      ragTopK: Math.min(5, Math.max(1, Math.round(rawTopK))),
      generation: {
        ...DEFAULT_GENERATION_SETTINGS,
        ...(parsed.generation ?? {}),
      },
    };
  } catch {
    return { ...DEFAULT_PREFERENCES, generation: { ...DEFAULT_GENERATION_SETTINGS } };
  }
}

export function savePreferences(prefs: StudioPreferences, storage?: StorageLike): boolean {
  const store = resolveStorage(storage);
  if (!store) return false;
  try {
    store.setItem(PREFERENCES_STORAGE_KEY, JSON.stringify(prefs));
    return true;
  } catch {
    return false;
  }
}

export function exportConversationMarkdown(conv: StoredConversation): string {
  const lines: string[] = [
    `# ${conv.title}`,
    "",
    `- **Modelo:** CIRYN-1 (Local)`,
    `- **Idioma:** ${conv.language.toUpperCase()}`,
    `- **Actualizado:** ${conv.updatedAt}`,
    "",
    "---",
    "",
  ];
  for (const msg of conv.messages) {
    const heading = msg.role === "user" ? "### Usuario" : "### CIRYN-1";
    lines.push(heading, "", msg.content, "");
    if (msg.role === "assistant" && msg.sources && msg.sources.length > 0) {
      const cites = msg.sources.map((s) => `${s.title} (${s.source_name})`).join("; ");
      lines.push(`> *Fuentes locales: ${cites}*`, "");
    }
    if (msg.role === "assistant" && msg.timing && msg.usage) {
      lines.push(
        `> *${msg.modelVersion ?? "CIRYN-1"} · ${msg.timing.tokens_per_sec.toFixed(1)} tok/s · TTFT ${msg.timing.ttft_ms.toFixed(1)} ms · ${msg.usage.generated_tokens} tok · ${msg.finishReason ?? "done"}*`,
        ""
      );
    }
  }
  return lines.join("\n");
}

export function exportConversationJson(conv: StoredConversation): string {
  return JSON.stringify(conv, null, 2);
}
