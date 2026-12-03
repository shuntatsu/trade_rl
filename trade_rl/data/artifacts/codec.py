"""Canonical deterministic codec shared by all market-dataset artifact workflows."""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

import numpy as np

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.identity import (
    MARKET_DATASET_IDENTITY_SCHEMA,
    MARKET_DATASET_IDENTITY_SCHEMA_V7,
    MARKET_DATASET_IDENTITY_SCHEMA_V8,
    MARKET_DATASET_IDENTITY_SCHEMA_V9,
    MARKET_DATASET_IDENTITY_SCHEMA_V10,
    parse_identity_json,
)
from trade_rl.data.market import MarketDataset
from trade_rl.data.native_execution_clock import (
    calendar_month_clock_from_payload,
    calendar_month_clock_payload,
    execution_clock_from_payload,
    execution_clock_payload,
    frequency_from_payload,
    frequency_payload,
)

DATASET_MANIFEST_NAME: Final = "manifest.json"
DATASET_ARRAYS_NAME: Final = "arrays.npz"
DATASET_ARTIFACT_SCHEMA: Final = "market_dataset_artifact_v3"
DATASET_ARTIFACT_SCHEMA_V4: Final = "market_dataset_artifact_v4"
DATASET_ARTIFACT_SCHEMA_V5: Final = "market_dataset_artifact_v5"
DATASET_ARTIFACT_SCHEMA_V6: Final = "market_dataset_artifact_v6"
DATASET_ARTIFACT_SCHEMA_V7: Final = "market_dataset_artifact_v7"
_FIXED_ZIP_TIMESTAMP: Final = (1980, 1, 1, 0, 0, 0)


def verify_exact_artifact_files(root: Path) -> None:
    expected = {DATASET_MANIFEST_NAME, DATASET_ARRAYS_NAME}
    if not root.is_dir():
        raise FileNotFoundError(f"dataset artifact directory is missing: {root}")
    actual: set[str] = set()
    for entry in root.iterdir():
        if entry.is_symlink():
            raise ValueError(f"dataset artifact contains symlink: {entry.name}")
        if not entry.is_file():
            raise ValueError(f"dataset artifact contains non-file entry: {entry.name}")
        actual.add(entry.name)
    undeclared = sorted(actual - expected)
    missing = sorted(expected - actual)
    if undeclared:
        raise ValueError(f"dataset artifact contains undeclared files: {undeclared}")
    if missing:
        raise FileNotFoundError(f"dataset artifact is missing files: {missing}")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.asarray(array), allow_pickle=False)
    return buffer.getvalue()


def _deterministic_npz(arrays: Mapping[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_FIXED_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, _npy_bytes(arrays[name]))
    return buffer.getvalue()


def _encode_scalar(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_encode_scalar(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(f"unsupported dataset scalar type: {type(value).__name__}")


def _dataset_parts(
    dataset: MarketDataset,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    if dataset.identity_payload_json is None:
        raise ValueError("formal dataset artifacts require a verified content identity")
    identity_schema = parse_identity_json(dataset.identity_payload_json).get("schema")
    if identity_schema not in {
        MARKET_DATASET_IDENTITY_SCHEMA,
        MARKET_DATASET_IDENTITY_SCHEMA_V7,
        MARKET_DATASET_IDENTITY_SCHEMA_V8,
        MARKET_DATASET_IDENTITY_SCHEMA_V9,
        MARKET_DATASET_IDENTITY_SCHEMA_V10,
    }:
        raise ValueError("unsupported market dataset identity schema")
    arrays: dict[str, np.ndarray] = {}
    scalars: dict[str, object] = {}
    for item in fields(MarketDataset):
        if not item.init or item.name.startswith("_"):
            continue
        if (
            item.name == "funding_price_rate"
            and identity_schema == MARKET_DATASET_IDENTITY_SCHEMA
        ):
            continue
        if (
            item.name == "session_open_at"
            and identity_schema != MARKET_DATASET_IDENTITY_SCHEMA_V10
        ):
            continue
        if item.name == "native_clock":
            if identity_schema in (
                MARKET_DATASET_IDENTITY_SCHEMA_V8,
                MARKET_DATASET_IDENTITY_SCHEMA_V9,
            ):
                if dataset.native_clock is None:
                    raise ValueError("native identity requires a native clock")
                scalars[item.name] = (
                    calendar_month_clock_payload(dataset.native_clock)
                    if identity_schema == MARKET_DATASET_IDENTITY_SCHEMA_V9
                    else execution_clock_payload(dataset.native_clock)
                )
            continue
        if item.name == "periods_per_year" and identity_schema in (
            MARKET_DATASET_IDENTITY_SCHEMA_V8,
            MARKET_DATASET_IDENTITY_SCHEMA_V9,
            MARKET_DATASET_IDENTITY_SCHEMA_V10,
        ):
            if not isinstance(dataset.periods_per_year, Fraction):
                raise ValueError("native identity requires exact frequency")
            scalars[item.name] = frequency_payload(dataset.periods_per_year)
            continue
        value = getattr(dataset, item.name)
        if isinstance(value, np.ndarray):
            arrays[item.name] = np.asarray(value)
        else:
            scalars[item.name] = _encode_scalar(value)
    if identity_schema in (
        MARKET_DATASET_IDENTITY_SCHEMA_V7,
        MARKET_DATASET_IDENTITY_SCHEMA_V8,
        MARKET_DATASET_IDENTITY_SCHEMA_V9,
        MARKET_DATASET_IDENTITY_SCHEMA_V10,
    ) and (dataset.funding_price_rate is None):
        raise ValueError("event-priced identity requires funding_price_rate")
    return arrays, scalars


def _artifact_schema_for_identity(identity_schema: object) -> str:
    if identity_schema == MARKET_DATASET_IDENTITY_SCHEMA:
        return DATASET_ARTIFACT_SCHEMA
    if identity_schema == MARKET_DATASET_IDENTITY_SCHEMA_V7:
        return DATASET_ARTIFACT_SCHEMA_V4
    if identity_schema == MARKET_DATASET_IDENTITY_SCHEMA_V8:
        return DATASET_ARTIFACT_SCHEMA_V5
    if identity_schema == MARKET_DATASET_IDENTITY_SCHEMA_V9:
        return DATASET_ARTIFACT_SCHEMA_V6
    if identity_schema == MARKET_DATASET_IDENTITY_SCHEMA_V10:
        return DATASET_ARTIFACT_SCHEMA_V7
    raise ValueError("unsupported market dataset identity schema")


def write_dataset_files(root: Path, dataset: MarketDataset) -> tuple[Path, str]:
    """Write canonical files inside an existing staging or destination directory."""

    if dataset.identity_payload_json is None:
        raise ValueError("formal dataset artifacts require a verified content identity")
    root.mkdir(parents=True, exist_ok=True)
    identity_schema = parse_identity_json(dataset.identity_payload_json).get("schema")
    artifact_schema = _artifact_schema_for_identity(identity_schema)
    arrays, scalars = _dataset_parts(dataset)
    payload = _deterministic_npz(arrays)
    arrays_path = root / DATASET_ARRAYS_NAME
    _atomic_write(arrays_path, payload)
    manifest_payload = {
        "arrays": {
            name: {
                "dtype": np.asarray(value).dtype.str,
                "shape": tuple(int(size) for size in np.asarray(value).shape),
            }
            for name, value in sorted(arrays.items())
        },
        "arrays_digest": _sha256_bytes(payload),
        "arrays_file": DATASET_ARRAYS_NAME,
        "dataset": scalars,
        "dataset_id": dataset.dataset_id,
        "schema_version": artifact_schema,
    }
    artifact_digest = content_digest(manifest_payload)
    manifest = {**manifest_payload, "artifact_digest": artifact_digest}
    path = root / DATASET_MANIFEST_NAME
    _atomic_write(path, canonical_json_bytes(manifest))
    return path, artifact_digest


@dataclass(frozen=True, slots=True)
class DatasetArtifactFiles:
    """Canonical files written for one market-dataset artifact."""

    manifest_path: Path
    arrays_path: Path
    artifact_digest: str
    schema_version: str = DATASET_ARTIFACT_SCHEMA


def write_market_dataset_files(
    root: str | Path, dataset: MarketDataset
) -> DatasetArtifactFiles:
    """Write deterministic dataset files and return their typed identities."""

    destination = Path(root)
    manifest_path, artifact_digest = write_dataset_files(destination, dataset)
    return DatasetArtifactFiles(
        manifest_path=manifest_path,
        arrays_path=destination / DATASET_ARRAYS_NAME,
        artifact_digest=artifact_digest,
        schema_version=_artifact_schema_for_identity(
            parse_identity_json(dataset.identity_payload_json or "{}").get("schema")
        ),
    )


def _mapping(value: object, *, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return value


def _string(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _load_dataset_arrays(
    payload: bytes, metadata: Mapping[str, object]
) -> dict[str, np.ndarray]:
    """Decode one physical NPZ member per declared Dataset array."""
    # Reject a bare NPY before NumPy can allocate its array.
    if not payload.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        raise ValueError("malformed dataset arrays archive: expected NPZ")
    expected_names = set(metadata)
    arrays: dict[str, np.ndarray] = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        members = archive.zip.infolist()
        names = [member.orig_filename for member in members]
        if len(names) != len(set(names)):
            raise ValueError("dataset arrays archive has duplicate members")
        if any(member.filename != member.orig_filename for member in members) or set(
            names
        ) != {f"{name}.npy" for name in expected_names}:
            raise ValueError("dataset array names do not match manifest")
        for name in sorted(expected_names):
            description = _mapping(metadata[name], field=f"arrays.{name}")
            array = np.asarray(archive[f"{name}.npy"])
            raw_shape = description.get("shape")
            if not isinstance(raw_shape, list) or any(
                isinstance(size, bool) or not isinstance(size, int)
                for size in raw_shape
            ):
                raise ValueError(f"arrays.{name}.shape is invalid")
            expected_shape = tuple(raw_shape)
            expected_dtype = _string(
                description.get("dtype"), field=f"arrays.{name}.dtype"
            )
            if array.shape != expected_shape:
                raise ValueError(f"dataset array shape mismatch: {name}")
            if array.dtype.str != expected_dtype:
                raise ValueError(f"dataset array dtype mismatch: {name}")
            arrays[name] = array

    return arrays


def _load_dataset_files_with_digest(
    root: Path,
) -> tuple[MarketDataset, str, str]:
    """Load one verified dataset and its digest from the same manifest read."""

    verify_exact_artifact_files(root)
    manifest_path = root / DATASET_MANIFEST_NAME
    arrays_path = root / DATASET_ARRAYS_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest is missing: {manifest_path}")
    if not arrays_path.is_file():
        raise FileNotFoundError(f"dataset arrays are missing: {arrays_path}")
    raw = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    manifest = dict(_mapping(raw, field="dataset manifest"))
    artifact_digest = _string(
        manifest.pop("artifact_digest", None), field="artifact_digest"
    )
    if content_digest(manifest) != artifact_digest:
        raise ValueError("dataset manifest digest mismatch")
    artifact_schema = manifest.get("schema_version")
    if type(artifact_schema) is not str or artifact_schema not in {
        DATASET_ARTIFACT_SCHEMA,
        DATASET_ARTIFACT_SCHEMA_V4,
        DATASET_ARTIFACT_SCHEMA_V5,
        DATASET_ARTIFACT_SCHEMA_V6,
        DATASET_ARTIFACT_SCHEMA_V7,
    }:
        raise ValueError("unsupported dataset artifact schema")
    scalar_meta = dict(_mapping(manifest.get("dataset"), field="dataset"))
    identity_payload_json = _string(
        scalar_meta.get("identity_payload_json"),
        field="dataset.identity_payload_json",
    )
    identity_schema = parse_identity_json(identity_payload_json).get("schema")
    if artifact_schema != _artifact_schema_for_identity(identity_schema):
        raise ValueError("artifact and identity schemas do not match")
    if manifest.get("arrays_file") != DATASET_ARRAYS_NAME:
        raise ValueError("dataset arrays file identity is invalid")
    metadata = _mapping(manifest.get("arrays"), field="arrays")
    overlapping_fields = sorted(set(scalar_meta).intersection(metadata))
    if overlapping_fields:
        raise ValueError(
            f"dataset artifact scalar/array field overlap: {overlapping_fields}"
        )
    has_funding_price_rate = "funding_price_rate" in metadata
    if (
        artifact_schema
        in (
            DATASET_ARTIFACT_SCHEMA_V4,
            DATASET_ARTIFACT_SCHEMA_V5,
            DATASET_ARTIFACT_SCHEMA_V6,
            DATASET_ARTIFACT_SCHEMA_V7,
        )
        and not has_funding_price_rate
    ):
        raise ValueError(
            f"{str(artifact_schema).rsplit('_', 1)[-1]} artifact is missing funding_price_rate"
        )
    if artifact_schema == DATASET_ARTIFACT_SCHEMA and has_funding_price_rate:
        raise ValueError("v3 artifact must not contain funding_price_rate")
    payload = arrays_path.read_bytes()
    if _sha256_bytes(payload) != _string(
        manifest.get("arrays_digest"), field="arrays_digest"
    ):
        raise ValueError("dataset arrays digest mismatch")

    arrays = _load_dataset_arrays(payload, metadata)

    top_level_dataset_id = _string(manifest.get("dataset_id"), field="dataset_id")
    if scalar_meta.get("dataset_id") != top_level_dataset_id:
        raise ValueError("dataset_id does not match canonical dataset metadata")
    return (
        _restore_dataset(scalar_meta, arrays, artifact_schema),
        artifact_digest,
        artifact_schema,
    )


def _restore_dataset(
    scalar_meta: Mapping[str, object],
    arrays: Mapping[str, np.ndarray],
    artifact_schema: object,
) -> MarketDataset:
    kwargs: dict[str, Any] = {**scalar_meta, **arrays}
    allowed = {item.name for item in fields(MarketDataset) if item.init}
    if artifact_schema == DATASET_ARTIFACT_SCHEMA:
        allowed.remove("funding_price_rate")
    if artifact_schema not in (DATASET_ARTIFACT_SCHEMA_V5, DATASET_ARTIFACT_SCHEMA_V6):
        allowed.remove("native_clock")
    if artifact_schema != DATASET_ARTIFACT_SCHEMA_V7:
        allowed.remove("session_open_at")
    elif "session_open_at" not in arrays:
        raise ValueError("v7 artifact requires session_open_at array")
    if set(kwargs) != allowed:
        missing = sorted(allowed - set(kwargs))
        extra = sorted(set(kwargs) - allowed)
        raise ValueError(
            f"dataset artifact field contract mismatch: missing={missing}, extra={extra}"
        )
    if artifact_schema in (DATASET_ARTIFACT_SCHEMA_V5, DATASET_ARTIFACT_SCHEMA_V6):
        decoder = (
            calendar_month_clock_from_payload
            if artifact_schema == DATASET_ARTIFACT_SCHEMA_V6
            else execution_clock_from_payload
        )
        kwargs["native_clock"] = decoder(scalar_meta.get("native_clock"))
    if artifact_schema in (
        DATASET_ARTIFACT_SCHEMA_V5,
        DATASET_ARTIFACT_SCHEMA_V6,
        DATASET_ARTIFACT_SCHEMA_V7,
    ):
        kwargs["periods_per_year"] = frequency_from_payload(
            scalar_meta.get("periods_per_year")
        )
    return MarketDataset(**kwargs)


def load_dataset_files(root: Path) -> MarketDataset:
    """Load and verify one canonical market-dataset artifact directory."""

    dataset, _, _ = _load_dataset_files_with_digest(root)
    return dataset
