import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  CONVERSATIONS_STORAGE_KEY,
  PREFERENCES_STORAGE_KEY,
  createConversation,
  deleteConversation,
  deriveTitleFromPrompt,
  exportConversationJson,
  exportConversationMarkdown,
  loadConversations,
  loadPreferences,
  renameConversation,
  saveConversations,
  savePreferences,
  type StorageLike,
} from "../src/lib/storage.ts";

class MemoryStorage implements StorageLike {
  private map = new Map<string, string>();
  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
  removeItem(key: string): void {
    this.map.delete(key);
  }
}

describe("local conversation and preference persistence", () => {
  it("supports create, save, load, rename, delete, and export round-trip", () => {
    const store = new MemoryStorage();
    const c1 = createConversation("es", "Prueba inicial");
    c1.messages.push(
      { id: "m1", role: "user", content: "Hola CIRYN-1", createdAt: c1.createdAt },
      {
        id: "m2",
        role: "assistant",
        content: "¡Hola! Soy CIRYN-1.",
        createdAt: c1.createdAt,
        finishReason: "im_end",
        modelVersion: "CIRYN-1-small-v0.6.1-sft",
        usage: {
          prompt_tokens: 52,
          generated_tokens: 7,
          total_tokens: 59,
          truncated_turns: 0,
          user_message_truncated: false,
        },
        timing: { ttft_ms: 19.2, elapsed_seconds: 0.06, tokens_per_sec: 118.4 },
        sources: [
          {
            doc_id: "ref_fr",
            title: "Francia",
            snippet: "Francia es un país europeo cuya capital es París.",
            language: "es",
            source_name: "CIRYN Reference",
            source_uri: "ciryn://reference/es/fr",
            license: "Public Domain / CIRYN-1",
            score: 18.0,
          },
        ],
      }
    );

    assert.equal(saveConversations([c1], store), true);
    const loaded = loadConversations(store);
    assert.equal(loaded.length, 1);
    assert.equal(loaded[0]?.title, "Prueba inicial");

    const renamed = renameConversation(loaded, c1.id, "  Identidad CIRYN-1  ");
    assert.equal(renamed[0]?.title, "Identidad CIRYN-1");

    const md = exportConversationMarkdown(renamed[0]!);
    assert.match(md, /# Identidad CIRYN-1/);
    assert.match(md, /118\.4 tok\/s/);
    assert.match(md, /Fuentes locales: Francia/);
    const js = JSON.parse(exportConversationJson(renamed[0]!)) as { title: string };
    assert.equal(js.title, "Identidad CIRYN-1");

    const afterDelete = deleteConversation(renamed, c1.id);
    assert.equal(afterDelete.length, 0);
  });

  it("recovers gracefully from corrupted JSON in localStorage", () => {
    const store = new MemoryStorage();
    store.setItem(CONVERSATIONS_STORAGE_KEY, "{not valid json");
    assert.deepEqual(loadConversations(store), []);
    assert.equal(deriveTitleFromPrompt("   Hola   mundo   "), "Hola mundo");

    const prefs = loadPreferences(store);
    assert.equal(prefs.theme, "dark");
    assert.equal(prefs.generation.no_repeat_ngram_size, 4);
    assert.equal(prefs.generation.min_p, 0.08);
    assert.equal(savePreferences({ ...prefs, theme: "light", language: "en" }, store), true);
    const reloaded = loadPreferences(store);
    assert.equal(reloaded.theme, "light");
    assert.equal(reloaded.language, "en");

    // Migración transparente de preferencias v1.0 guardadas sin min_p
    store.setItem(
      PREFERENCES_STORAGE_KEY,
      JSON.stringify({
        theme: "dark",
        language: "es",
        inspectorOpen: true,
        generation: {
          max_new_tokens: 128,
          temperature: 0.7,
          top_k: 40,
          top_p: 0.9,
          repetition_penalty: 1.15,
          no_repeat_ngram_size: 4,
          seed: null,
        },
      })
    );
    const migrated = loadPreferences(store);
    assert.equal(migrated.generation.min_p, 0.08);
    assert.equal(migrated.generation.temperature, 0.7);
    assert.equal(migrated.ragEnabled, true);
    assert.equal(migrated.ragTopK, 2);
  });
});
