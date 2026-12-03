"""Shared canonical identity computation for resolved market datasets."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping

import numpy as np

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.data._array_owners import require_unmasked_array_owners

MARKET_DATASET_IDENTITY_SCHEMA = "market_dataset_identity_v6"
MARKET_DATASET_IDENTITY_SCHEMA_V7 = "market_dataset_identity_v7"
MARKET_DATASET_IDENTITY_SCHEMA_V8 = "market_dataset_identity_v8"
MARKET_DATASET_IDENTITY_SCHEMA_V9 = "market_dataset_identity_v9"
MARKET_DATASET_IDENTITY_SCHEMA_V10 = "market_dataset_identity_v10"

DATASET_ID_ARRAY_FIELDS = (
    "timestamps",
    "available_at",
    "information_available",
    "features",
    "feature_available",
    "feature_staleness",
    "feature_staleness_hours",
    "feature_missing_reason",
    "global_features",
    "global_feature_available",
    "global_feature_staleness_hours",
    "global_feature_missing_reason",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "funding_rate",
    "funding_event_count",
    "tradable",
    "symbol_active",
    "fee_rate",
    "maker_fee_rate",
    "taker_fee_rate",
    "spread_rate",
    "max_participation_rate",
    "minimum_notional",
    "lot_size",
    "tick_size",
    "borrow_available",
    "borrow_rate",
    "funding_due",
    "buy_allowed",
    "sell_allowed",
    "mark_price",
    "index_price",
    "dividend",
    "split_factor",
    "delisting_recovery",
    "cash_rate",
    "contract_multipliers",
)

DATASET_ID_ARRAY_FIELDS_V7 = (
    *DATASET_ID_ARRAY_FIELDS[: DATASET_ID_ARRAY_FIELDS.index("funding_event_count")],
    "funding_price_rate",
    *DATASET_ID_ARRAY_FIELDS[DATASET_ID_ARRAY_FIELDS.index("funding_event_count") :],
)


def _update_digest_array(
    digest: "hashlib._Hash",
    name: str,
    value: np.ndarray | memoryview,
) -> None:
    if issubclass(type(value), np.ndarray) or type(value) is memoryview:
        require_unmasked_array_owners(value, field_name="content identity array")
    array = np.ascontiguousarray(value)
    if array.dtype.hasobject:
        raise ValueError("content identity arrays must not contain object references")
    if np.issubdtype(array.dtype, np.datetime64):
        array = array.astype("datetime64[ns]").astype("<i8")
    elif array.dtype == np.dtype(np.bool_):
        array = array.astype(np.uint8)
    elif np.issubdtype(array.dtype, np.floating):
        array = array.astype("<f8")
    elif np.issubdtype(array.dtype, np.integer):
        if (
            array.dtype.kind == "u"
            and array.dtype.itemsize >= 8
            and array.size
            and int(array.max()) > (1 << 63) - 1
        ):
            raise ValueError("content identity integer exceeds signed 64-bit range")
        array = array.astype("<i8")
    descriptor = json.dumps(
        {"name": name, "dtype": array.dtype.str, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest.update(len(descriptor).to_bytes(8, "big"))
    digest.update(descriptor)
    payload = array.tobytes(order="C")
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


def content_and_arrays_digest(
    metadata: object,
    arrays: Iterable[tuple[str, np.ndarray | memoryview]],
) -> str:
    """Hash canonical metadata followed by named canonical array payloads.

    Native ndarray and memoryview owner chains must not retain observable
    missingness before conversion. Already discarded mask provenance cannot
    be recovered; other existing coercions are not owner-chain admission.
    """

    digest = hashlib.sha256(canonical_json_bytes(metadata))
    for name, array in arrays:
        _update_digest_array(digest, name, array)
    return digest.hexdigest()


def canonical_identity_json(payload: Mapping[str, object]) -> str:
    """Return the canonical UTF-8 JSON representation stored with a dataset."""

    return canonical_json_bytes(payload).decode("utf-8")


def parse_identity_json(value: str) -> dict[str, object]:
    """Parse and require an object-valued canonical identity payload."""

    parsed = strict_json_loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("dataset identity payload must be a JSON object")
    return parsed


def compute_market_dataset_id(
    payload: Mapping[str, object],
    arrays: Mapping[str, np.ndarray],
) -> str:
    """Recompute one dataset ID from its persisted payload and stored arrays."""

    schema = payload.get("schema")
    fields: tuple[str, ...]
    if schema == MARKET_DATASET_IDENTITY_SCHEMA:
        fields = DATASET_ID_ARRAY_FIELDS
    elif schema in (
        MARKET_DATASET_IDENTITY_SCHEMA_V7,
        MARKET_DATASET_IDENTITY_SCHEMA_V8,
        MARKET_DATASET_IDENTITY_SCHEMA_V9,
    ):
        fields = DATASET_ID_ARRAY_FIELDS_V7
    elif schema == MARKET_DATASET_IDENTITY_SCHEMA_V10:
        fields = (*DATASET_ID_ARRAY_FIELDS_V7, "session_open_at")
    else:
        raise ValueError("unsupported market dataset identity schema")
    missing = [name for name in fields if name not in arrays]
    if missing:
        raise ValueError(f"dataset identity arrays are missing fields: {missing}")
    return content_and_arrays_digest(
        payload,
        ((name, arrays[name]) for name in fields),
    )
