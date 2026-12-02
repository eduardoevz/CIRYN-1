"use client";

import { ArrowCounterClockwise, Cpu, Database, X } from "@phosphor-icons/react";
import type {
  ChatLanguage,
  ChatTiming,
  ChatUsage,
  GenerationSettings,
  HealthResponse,
  ModelInfoResponse,
} from "@/lib/types";

interface InspectorPanelProps {
  open: boolean;
  language: ChatLanguage;
  ragEnabled: boolean;
  ragTopK: number;
  settings: GenerationSettings;
  modelInfo: ModelInfoResponse | null;
  health: HealthResponse | null;
  lastUsage: ChatUsage | null;
  lastTiming: ChatTiming | null;
  onClose: () => void;
  onChangeLanguage: (lang: ChatLanguage) => void;
  onToggleRag: (enabled: boolean) => void;
  onChangeRagTopK: (topK: number) => void;
  onUpdateSettings: (patch: Partial<GenerationSettings>) => void;
  onResetDefaults: () => void;
}

interface SliderRowProps {
  id: string;
  label: string;
  valueDisplay: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (value: number) => void;
}

function SliderRow({
  id,
  label,
  valueDisplay,
  min,
  max,
  step,
  value,
  onChange,
}: SliderRowProps) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <label htmlFor={id} className="text-[var(--ink-primary)]">
          {label}
        </label>
        <span className="font-mono-tabular text-[var(--ink-secondary)]">{valueDisplay}</span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="ciryn-slider"
        style={{
          background: `linear-gradient(to right, var(--accent) 0%, var(--accent) ${pct}%, var(--elevated-hover) ${pct}%, var(--elevated-hover) 100%)`,
        }}
      />
    </div>
  );
}

export function InspectorPanel({
  open,
  language,
  ragEnabled,
  ragTopK,
  settings,
  modelInfo,
  health,
  lastUsage,
  lastTiming,
  onClose,
  onChangeLanguage,
  onToggleRag,
  onChangeRagTopK,
  onUpdateSettings,
  onResetDefaults,
}: InspectorPanelProps) {
  const isEs = language === "es";
  const maxCtx = modelInfo?.max_seq_len ?? 512;
  const usedCtx = lastUsage?.total_tokens ?? 0;
  const ctxPct = Math.min(100, Math.round((usedCtx / maxCtx) * 100));
  const ragInfo = modelInfo?.rag ?? null;
  const ragAvailable = ragInfo ? ragInfo.available : true;

  if (!open) return null;

  return (
    <>
      <div
        className="fixed inset-0 z-30 bg-black/50 xl:hidden"
        onClick={onClose}
        aria-hidden="true"
      />

      <aside
        className="fixed inset-y-0 right-0 z-40 flex w-[304px] flex-col border-l border-[var(--border)] bg-[var(--surface)] xl:static"
        aria-label={isEs ? "Parámetros y telemetría del modelo" : "Model parameters and telemetry"}
      >
        {/* Top bar */}
        <div className="flex h-14 shrink-0 items-center justify-between border-b border-[var(--border)] px-4">
          <span className="text-xs font-semibold uppercase tracking-[0.07em] text-[var(--ink-secondary)]">
            {isEs ? "Inspector de Inferencia" : "Inference Inspector"}
          </span>
          <button
            type="button"
            onClick={onClose}
            className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-secondary)] hover:bg-[var(--elevated)] hover:text-[var(--ink-primary)]"
            aria-label={isEs ? "Cerrar inspector" : "Close inspector"}
          >
            <X size={16} />
          </button>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-4">
          {/* Language segmented control */}
          <div className="space-y-2">
            <div className="text-xs font-medium text-[var(--ink-secondary)]">
              {isEs ? "Idioma del sistema" : "System language"}
            </div>
            <div className="grid grid-cols-2 rounded-[10px] border border-[var(--border)] bg-[var(--canvas)] p-1">
              {(["es", "en"] as const).map((code) => {
                const active = language === code;
                return (
                  <button
                    key={code}
                    type="button"
                    onClick={() => onChangeLanguage(code)}
                    className={`rounded-lg py-1.5 text-xs font-medium transition-colors ${
                      active
                        ? "bg-[var(--elevated)] text-[var(--ink-primary)]"
                        : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    {code === "es" ? "Español (ES)" : "English (EN)"}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Local Knowledge Mini-RAG (SQLite FTS5 / BM25) */}
          <div className="space-y-3 border-t border-[var(--border)] pt-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <Database size={14} className="text-[var(--accent)]" />
                <span className="text-xs font-medium text-[var(--ink-primary)]">
                  {isEs ? "Conocimiento local (RAG)" : "Local Knowledge (RAG)"}
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={ragAvailable && ragEnabled}
                disabled={!ragAvailable}
                onClick={() => onToggleRag(!ragEnabled)}
                aria-label={isEs ? "Activar o desactivar conocimiento local RAG" : "Toggle local RAG"}
                className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                  ragAvailable && ragEnabled
                    ? "border-[var(--accent)] bg-[var(--accent)]"
                    : "border-[var(--border-strong)] bg-[var(--canvas)]"
                }`}
              >
                <span
                  className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform duration-150 ${
                    ragAvailable && ragEnabled ? "translate-x-4" : "translate-x-0.5"
                  }`}
                />
              </button>
            </div>

            <div className="font-mono-tabular text-[11px] text-[var(--ink-secondary)]">
              {ragInfo
                ? ragInfo.available
                  ? `${ragInfo.document_count.toLocaleString("en-US")} ${isEs ? "fichas" : "cards"} · SQLite FTS5 (${ragInfo.db_size_mb} MB)`
                  : isEs
                    ? "Índice local no encontrado (ejecuta build_rag_index.py)"
                    : "Local index not found (run build_rag_index.py)"
                : "SQLite FTS5 / BM25 · Offline"}
            </div>

            {ragAvailable && ragEnabled && (
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-[var(--ink-secondary)]">
                  {isEs ? "Citas máximas (Top-k)" : "Max citations (Top-k)"}
                </span>
                <div className="flex rounded-lg border border-[var(--border)] bg-[var(--canvas)] p-0.5">
                  {[1, 2, 3].map((k) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => onChangeRagTopK(k)}
                      className={`font-mono-tabular rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${
                        ragTopK === k
                          ? "bg-[var(--elevated)] text-[var(--accent)]"
                          : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                      }`}
                    >
                      {k}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Generation sliders */}
          <div className="space-y-4 border-t border-[var(--border)] pt-4">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium uppercase tracking-[0.07em] text-[var(--ink-tertiary)]">
                {isEs ? "Decodificación" : "Decoding"}
              </span>
              <button
                type="button"
                onClick={onResetDefaults}
                className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[var(--ink-secondary)] hover:bg-[var(--elevated)] hover:text-[var(--accent)]"
              >
                <ArrowCounterClockwise size={12} />
                <span>{isEs ? "Restaurar" : "Reset"}</span>
              </button>
            </div>

            <SliderRow
              id="ctrl-temp"
              label="Temperature"
              valueDisplay={settings.temperature.toFixed(2)}
              min={0}
              max={1.5}
              step={0.05}
              value={settings.temperature}
              onChange={(v) => onUpdateSettings({ temperature: v })}
            />
            <SliderRow
              id="ctrl-topp"
              label="Top-p (Nucleus)"
              valueDisplay={settings.top_p.toFixed(2)}
              min={0.1}
              max={1.0}
              step={0.05}
              value={settings.top_p}
              onChange={(v) => onUpdateSettings({ top_p: v })}
            />
            <SliderRow
              id="ctrl-minp"
              label="Min-p"
              valueDisplay={settings.min_p <= 0 ? "OFF" : settings.min_p.toFixed(2)}
              min={0}
              max={0.5}
              step={0.02}
              value={settings.min_p}
              onChange={(v) => onUpdateSettings({ min_p: v })}
            />
            <SliderRow
              id="ctrl-topk"
              label="Top-k"
              valueDisplay={String(settings.top_k)}
              min={0}
              max={100}
              step={5}
              value={settings.top_k}
              onChange={(v) => onUpdateSettings({ top_k: v })}
            />
            <SliderRow
              id="ctrl-rep"
              label="Repetition Penalty"
              valueDisplay={settings.repetition_penalty.toFixed(2)}
              min={1.0}
              max={1.6}
              step={0.05}
              value={settings.repetition_penalty}
              onChange={(v) => onUpdateSettings({ repetition_penalty: v })}
            />
            <SliderRow
              id="ctrl-ngram"
              label="No-Repeat N-gram"
              valueDisplay={settings.no_repeat_ngram_size === 0 ? "OFF" : String(settings.no_repeat_ngram_size)}
              min={0}
              max={6}
              step={1}
              value={settings.no_repeat_ngram_size}
              onChange={(v) => onUpdateSettings({ no_repeat_ngram_size: v })}
            />
            <SliderRow
              id="ctrl-maxtok"
              label="Max Tokens"
              valueDisplay={String(settings.max_new_tokens)}
              min={16}
              max={256}
              step={16}
              value={settings.max_new_tokens}
              onChange={(v) => onUpdateSettings({ max_new_tokens: v })}
            />

            {/* Optional deterministic seed */}
            <div className="space-y-1">
              <label htmlFor="ctrl-seed" className="block text-xs text-[var(--ink-secondary)]">
                {isEs ? "Semilla (opcional)" : "Seed (optional)"}
              </label>
              <input
                id="ctrl-seed"
                type="number"
                placeholder={isEs ? "Aleatoria" : "Random"}
                value={settings.seed ?? ""}
                onChange={(e) => {
                  const raw = e.target.value.trim();
                  onUpdateSettings({ seed: raw === "" ? null : Number.parseInt(raw, 10) });
                }}
                className="font-mono-tabular w-full rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-2.5 py-1.5 text-xs text-[var(--ink-primary)] placeholder:text-[var(--ink-tertiary)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>
          </div>

          {/* Active Model & Telemetry card */}
          <div className="space-y-3 rounded-xl border border-[var(--border)] bg-[var(--canvas)] p-3.5">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--ink-secondary)]">
                <Cpu size={14} className="text-[var(--accent)]" />
                {isEs ? "Modelo Activo" : "Active Model"}
              </span>
              <span className="font-mono-tabular text-[10px] text-[var(--ink-tertiary)]">
                {modelInfo ? `${modelInfo.device.toUpperCase()} ${modelInfo.dtype}` : "CPU FP32"}
              </span>
            </div>

            <div className="space-y-1">
              <div className="font-mono-tabular break-all text-xs font-medium text-[var(--ink-primary)]">
                {modelInfo?.release_version ?? "CIRYN-1-small-v1.1.0-beta"}
              </div>
              <div className="font-mono-tabular text-[11px] text-[var(--ink-secondary)]">
                {modelInfo
                  ? `${modelInfo.parameters.toLocaleString("en-US")} params · ${modelInfo.model_size_mb} MB`
                  : "10,621,184 params · 40.52 MB"}
              </div>
              {modelInfo?.model_sha256 && (
                <div className="font-mono-tabular text-[10px] text-[var(--ink-tertiary)]">
                  SHA-256 {modelInfo.model_sha256.slice(0, 14)}…
                </div>
              )}
            </div>

            {/* Context window bar */}
            <div className="space-y-1.5 border-t border-[var(--border)] pt-2.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[var(--ink-secondary)]">
                  {isEs ? "Ventana de contexto" : "Context Window"}
                </span>
                <span className="font-mono-tabular text-[var(--ink-primary)]">
                  {usedCtx} / {maxCtx} ({ctxPct}%)
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--elevated-hover)]">
                <div
                  className="h-full rounded-full transition-all duration-200"
                  style={{
                    width: `${ctxPct}%`,
                    backgroundColor: ctxPct >= 80 ? "var(--amber)" : "var(--accent)",
                  }}
                />
              </div>
            </div>

            {/* Live telemetry readout */}
            <div className="grid grid-cols-2 gap-2 border-t border-[var(--border)] pt-2.5 text-[11px]">
              <div>
                <div className="text-[10px] text-[var(--ink-tertiary)]">
                  {isEs ? "Última velocidad" : "Last speed"}
                </div>
                <div className="font-mono-tabular text-xs text-[var(--ink-primary)]">
                  {lastTiming ? `${lastTiming.tokens_per_sec.toFixed(1)} tok/s` : "—"}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[var(--ink-tertiary)]">
                  {isEs ? "RAM API local" : "Local API RAM"}
                </div>
                <div className="font-mono-tabular text-xs text-[var(--ink-primary)]">
                  {health ? `${health.ram_rss_mb.toFixed(1)} MB` : "—"}
                </div>
              </div>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
}
