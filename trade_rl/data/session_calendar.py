"""Pinned, normalized UTC session schedules supplied by an independent source.

No venue network, credentials, local civil-time inference, or authority to
trade is provided here. A trusted expected byte hash must come from the
caller, not the OHLCV rows that the calendar is intended to validate.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from trade_rl._validation import _require_session_open_grid, require_sha256
from trade_rl.artifacts.canonical import strict_json_loads
from trade_rl.artifacts.verified_file import read_verified_bytes

_SCHEMA = "explicit_utc_session_calendar_v1"
_MAX_CALENDAR_BYTES = 16 * 1024 * 1024


def _calendar_size(size: int) -> None:
    if type(size) is not int or not 0 < size <= _MAX_CALENDAR_BYTES:
        raise ValueError("session calendar size must be within 16 MiB")


def _text(value: object, field: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"calendar {field} must be nonempty canonical text")
    return value


@dataclass(frozen=True, slots=True, init=False)
class PinnedSessionCalendar:
    """Immutable complete interval roster decoded from exactly pinned bytes.

    A successful hash check authenticates content against the supplied pin,
    not the venue or the provenance of that pin. The declared receipt is
    checked against the consumer's as-of cutoff; it is not independent proof
    of historical availability.
    """

    venue: str
    calendar_id: str
    available_at_ns: int
    opens_ns: tuple[int, ...]
    closes_ns: tuple[int, ...]
    source_sha256: str
    source_size_bytes: int

    def __init__(self, payload: bytes, *, expected_sha256: str) -> None:
        if type(payload) is not bytes:
            raise ValueError("session calendar requires native bytes")
        _calendar_size(len(payload))
        if type(expected_sha256) is not str:
            raise ValueError("calendar digest must be a native string")
        require_sha256(expected_sha256, field="calendar digest")
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ValueError("session calendar digest mismatch")
        try:
            body = strict_json_loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
            raise ValueError("session calendar JSON is malformed") from error
        if (
            type(body) is not dict
            or set(body)
            != {
                "schema_version",
                "venue",
                "calendar_id",
                "available_at_ns",
                "opens_ns",
                "closes_ns",
            }
            or body["schema_version"] != _SCHEMA
        ):
            raise ValueError("invalid session calendar schema or fields")
        venue = _text(body["venue"], "venue")
        calendar_id = _text(body["calendar_id"], "calendar_id")
        receipt = body["available_at_ns"]
        if type(receipt) is not int or not -(2**63) < receipt < 2**63 - 1:
            raise ValueError("calendar receipt must be finite UTC nanoseconds")
        opens, closes = body["opens_ns"], body["closes_ns"]
        if type(opens) is not list or type(closes) is not list or len(closes) < 3:
            raise ValueError("session calendar requires at least three interval rows")
        start_ns = tuple(cast(list[int], opens))
        end_ns = tuple(cast(list[int], closes))
        _require_session_open_grid(end_ns, start_ns)
        object.__setattr__(self, "venue", venue)
        object.__setattr__(self, "calendar_id", calendar_id)
        object.__setattr__(self, "available_at_ns", receipt)
        object.__setattr__(self, "opens_ns", start_ns)
        object.__setattr__(self, "closes_ns", end_ns)
        object.__setattr__(self, "source_sha256", expected_sha256)
        object.__setattr__(self, "source_size_bytes", len(payload))

    def interval_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return independent native ns arrays, never mutable calendar storage."""
        return (
            np.array(self.opens_ns, dtype=np.int64).view("datetime64[ns]"),
            np.array(self.closes_ns, dtype=np.int64).view("datetime64[ns]"),
        )

    def _require_available(self, cutoff_ns: int) -> None:
        if self.available_at_ns > cutoff_ns:
            raise ValueError("session calendar receipt exceeds as_of")
        if self.available_at_ns > self.opens_ns[0]:
            raise ValueError(
                "session calendar receipt must precede or equal first open"
            )

    def source_identity(self) -> dict[str, object]:
        return {
            "schema_version": _SCHEMA,
            "venue": self.venue,
            "calendar_id": self.calendar_id,
            "available_at_ns": self.available_at_ns,
            "source_sha256": self.source_sha256,
            "source_size_bytes": self.source_size_bytes,
        }


def load_pinned_session_calendar(
    path: Path, *, expected_sha256: str, expected_size_bytes: int
) -> PinnedSessionCalendar:
    """Read one no-follow regular file with a caller-established byte pin."""
    _calendar_size(expected_size_bytes)
    if type(expected_sha256) is not str:
        raise ValueError("calendar digest must be a native string")
    payload = read_verified_bytes(
        path,
        expected_digest=expected_sha256,
        expected_size_bytes=expected_size_bytes,
        field="session calendar",
    )
    return PinnedSessionCalendar(payload, expected_sha256=expected_sha256)


__all__ = ["PinnedSessionCalendar", "load_pinned_session_calendar"]
