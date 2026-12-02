export type ChatRole = "system" | "user" | "assistant";
export type ChatLanguage = "es" | "en";
export type FinishReason = "im_end" | "eos" | "length" | "aborted";
export type StudioTheme = "dark" | "light";

export interface ChatMessagePayload {
  role: ChatRole;
  content: string;
}

export interface ChatUsage {
  prompt_tokens: number;
  generated_tokens: number;
  total_tokens: number;
  truncated_turns: number;
  user_message_truncated: boolean;
}

export interface ChatTiming {
  ttft_ms: number;
  elapsed_seconds: number;
  tokens_per_sec: number;
}

export interface RAGSource {
  doc_id: string;
  title: string;
  snippet: string;
  language: string;
  source_name: string;
  source_uri: string;
  license: string;
  score: number;
}

export interface SSESourcesPayload {
  sources: RAGSource[];
  retrieval_ms: number | null;
}

export interface RAGInfo {
  available: boolean;
  enabled_default: boolean;
  document_count: number;
  db_size_mb: number;
  top_k_default: number;
  max_context_tokens: number;
  engine: string;
}

export interface ChatRequest {
  messages: ChatMessagePayload[];
  language: ChatLanguage;
  stream: boolean;
  max_new_tokens?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  min_p?: number;
  repetition_penalty?: number;
  no_repeat_ngram_size?: number;
  seed?: number | null;
  rag_enabled?: boolean;
  rag_top_k?: number;
}

export interface ChatResponse {
  model_version: string;
  reply: string;
  finish_reason: FinishReason;
  usage: ChatUsage;
  timing: ChatTiming;
  sources?: RAGSource[];
  rag_retrieval_ms?: number | null;
}

export interface SSEDeltaPayload {
  index: number;
  token_id: number | null;
  text: string;
}

export interface SSEDonePayload {
  model_version: string;
  reply: string;
  finish_reason: FinishReason;
  usage: ChatUsage;
  timing: ChatTiming;
  sources?: RAGSource[];
  rag_retrieval_ms?: number | null;
}

export interface HealthResponse {
  status: "ok" | "loading" | "error";
  model_loaded: boolean;
  release_version: string | null;
  busy: boolean;
  ram_rss_mb: number;
  uptime_seconds: number;
}

export interface GenerationDefaults {
  max_new_tokens: number;
  temperature: number;
  top_k: number;
  top_p: number;
  min_p?: number;
  repetition_penalty: number;
  no_repeat_ngram_size: number;
  use_cache: boolean;
  use_prefix_cache?: boolean;
}

export interface ModelInfoResponse {
  model_name: string;
  release_version: string;
  stage: string;
  parameters: number;
  max_seq_len: number;
  vocab_size: number;
  model_sha256: string;
  model_size_mb: number;
  tokenizer_version: string;
  tokenizer_sha256: string;
  device: string;
  dtype: string;
  num_threads: number;
  load_seconds: number;
  supported_languages: ChatLanguage[];
  default_system_prompts: Record<ChatLanguage, string>;
  default_generation: GenerationDefaults;
  rag?: RAGInfo | null;
  disclaimer_es: string;
  disclaimer_en: string;
}

export interface GenerationSettings {
  max_new_tokens: number;
  temperature: number;
  top_k: number;
  top_p: number;
  min_p: number;
  repetition_penalty: number;
  no_repeat_ngram_size: number;
  seed: number | null;
}

export interface StoredMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  finishReason?: FinishReason;
  usage?: ChatUsage;
  timing?: ChatTiming;
  modelVersion?: string;
  sources?: RAGSource[];
  ragRetrievalMs?: number | null;
}

export interface StoredConversation {
  id: string;
  title: string;
  language: ChatLanguage;
  createdAt: string;
  updatedAt: string;
  messages: StoredMessage[];
}

export interface StudioPreferences {
  theme: StudioTheme;
  language: ChatLanguage;
  inspectorOpen: boolean;
  ragEnabled: boolean;
  ragTopK: number;
  generation: GenerationSettings;
}
