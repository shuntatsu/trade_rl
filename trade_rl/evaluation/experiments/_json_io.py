"""Shared per-file budget for M2 metadata JSON, not binary evidence."""

from __future__ import annotations

from pathlib import Path

from trade_rl.artifacts.verified_file import read_regular_file_snapshot

MAX_M2_JSON_BYTES = 64 * 1024 * 1024


def read_m2_json_snapshot(path: Path, *, field: str) -> bytes:
    return read_regular_file_snapshot(path, field=field, max_bytes=MAX_M2_JSON_BYTES)


def bounded_m2_json_bytes(encoded: bytes, *, field: str) -> bytes:
    """Refuse a metadata publication its matching reader cannot load."""
    if len(encoded) > MAX_M2_JSON_BYTES:
        raise ValueError(f"{field} exceeds the {MAX_M2_JSON_BYTES}-byte limit")
    return encoded
