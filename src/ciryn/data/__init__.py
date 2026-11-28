"""Pipeline auditable de datos de CIRYN-1 (Fase 03: ingesta, limpieza, dedup, PII y uint16)."""

from ciryn.data.cleaning import check_quality, clean_and_split_document, clean_text
from ciryn.data.dedup import DocumentDeduplicator, canonical_doc_hash
from ciryn.data.ingest import ingest_raw_sources
from ciryn.data.language import detect_document_language, matches_language
from ciryn.data.pack import pack_tokenized_dataset, process_raw_to_clean
from ciryn.data.pii import filter_and_mask_pii, luhn_check, mask_pii

__all__ = [
    "DocumentDeduplicator",
    "canonical_doc_hash",
    "check_quality",
    "clean_and_split_document",
    "clean_text",
    "detect_document_language",
    "filter_and_mask_pii",
    "ingest_raw_sources",
    "luhn_check",
    "mask_pii",
    "matches_language",
    "pack_tokenized_dataset",
    "process_raw_to_clean",
]
