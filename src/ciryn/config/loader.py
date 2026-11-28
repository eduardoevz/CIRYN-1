"""Cargador de archivos YAML y sobreescritura segura por variables de entorno."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from ciryn.config.schema import ProjectConfig


def load_env_file(env_path: Path) -> dict[str, str]:
    """Lee pares CLAVE=VALOR desde un archivo `.env` local sin modificar `os.environ`."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values

    for line_no, raw_line in enumerate(env_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Línea inválida en {env_path} (línea {line_no}): falta '='.")
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_value = value.strip().strip('"').strip("'")
        if clean_key:
            values[clean_key] = clean_value
    return values


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(val, Mapping):
            merged[key] = _deep_merge(existing, val)
        else:
            merged[key] = val
    return merged


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"El archivo YAML {path} debe contener un mapeo en su raíz.")
    return data


def load_project_config(
    base_config_path: Path,
    override_paths: tuple[Path, ...] = (),
    *,
    env_file: Path | None = None,
    env: Mapping[str, str] | None = None,
    resolve_root: Path | None = None,
) -> ProjectConfig:
    """Carga y valida la configuración de CIRYN-1 combinando YAML + `.env` + entorno."""
    merged = _read_yaml_mapping(base_config_path)
    for extra_path in override_paths:
        merged = _deep_merge(merged, _read_yaml_mapping(extra_path))

    effective_env: dict[str, str] = {}
    if env_file is not None:
        effective_env.update(load_env_file(env_file))
    effective_env.update(dict(os.environ if env is None else env))

    paths_section = dict(merged.get("paths", {}))
    env_path_map = {
        "CIRYN_DATA_DIR": "data_dir",
        "CIRYN_CHECKPOINT_DIR": "checkpoint_dir",
        "CIRYN_EXPERIMENTS_DIR": "experiments_dir",
        "CIRYN_LOG_DIR": "logs_dir",
    }
    for env_key, field_name in env_path_map.items():
        if env_key in effective_env and effective_env[env_key]:
            paths_section[field_name] = effective_env[env_key]
    if paths_section:
        merged["paths"] = paths_section

    hw_section = dict(merged.get("hardware", {}))
    if "CIRYN_CPU_THREADS" in effective_env and effective_env["CIRYN_CPU_THREADS"]:
        hw_section["num_threads"] = int(effective_env["CIRYN_CPU_THREADS"])
    if "CIRYN_MAX_RAM_GB" in effective_env and effective_env["CIRYN_MAX_RAM_GB"]:
        hw_section["max_ram_gb"] = float(effective_env["CIRYN_MAX_RAM_GB"])
    if hw_section:
        merged["hardware"] = hw_section

    backup_section = dict(merged.get("backup", {}))
    if "CIRYN_BACKUP_PROVIDER" in effective_env and effective_env["CIRYN_BACKUP_PROVIDER"]:
        backup_section["provider"] = effective_env["CIRYN_BACKUP_PROVIDER"]
    if "CIRYN_BACKUP_FOLDER" in effective_env and effective_env["CIRYN_BACKUP_FOLDER"]:
        backup_section["folder_name"] = effective_env["CIRYN_BACKUP_FOLDER"]
    if backup_section:
        merged["backup"] = backup_section

    config = ProjectConfig.model_validate(merged)
    if resolve_root is not None:
        config = config.model_copy(update={"paths": config.paths.resolve_from(resolve_root)})
    return config
