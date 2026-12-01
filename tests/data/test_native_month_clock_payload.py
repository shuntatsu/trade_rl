"""Strict in-memory calendar clock decoding; fabricated inputs only."""

import pytest

from trade_rl.data.native_clock import NativeBarClock, NativeClockKind
from trade_rl.data.native_execution_clock import (
    calendar_month_clock_from_payload,
    calendar_month_clock_payload,
)


class _NullImpostor:
    def __eq__(self, other):
        return other is None


class _ForeignKey(str):
    pass


@pytest.mark.parametrize("field", ["fixed_seconds", "fixed_anchor_ns"])
def test_calendar_month_requires_actual_null(field):
    payload = calendar_month_clock_payload(NativeBarClock(NativeClockKind.UTC_MONTH))
    payload[field] = _NullImpostor()
    with pytest.raises(ValueError, match="calendar month execution clock payload"):
        calendar_month_clock_from_payload(payload)


def test_calendar_month_requires_native_keys():
    payload = {
        _ForeignKey("kind"): "utc_month",
        "fixed_seconds": None,
        "fixed_anchor_ns": None,
    }
    with pytest.raises(ValueError, match="calendar month execution clock payload"):
        calendar_month_clock_from_payload(payload)


@pytest.mark.parametrize(
    "change", [{}, {"extra": None}, {"kind": "utc_week"}, {"fixed_seconds": 0}]
)
def test_calendar_month_payload_controls(change):
    clock = NativeBarClock(NativeClockKind.UTC_MONTH)
    payload = calendar_month_clock_payload(clock) | change
    if change:
        with pytest.raises(ValueError, match="calendar month execution clock payload"):
            calendar_month_clock_from_payload(payload)
    else:
        assert calendar_month_clock_from_payload(payload) == clock


@pytest.mark.parametrize("field", ["kind", "fixed_seconds", "fixed_anchor_ns"])
def test_calendar_month_requires_all_fields(field):
    payload = calendar_month_clock_payload(NativeBarClock(NativeClockKind.UTC_MONTH))
    del payload[field]
    with pytest.raises(ValueError, match="calendar month execution clock payload"):
        calendar_month_clock_from_payload(payload)


class _ForeignDict(dict):
    pass


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        _ForeignDict(kind="utc_month", fixed_seconds=None, fixed_anchor_ns=None),
        {
            "kind": _ForeignKey("utc_month"),
            "fixed_seconds": None,
            "fixed_anchor_ns": None,
        },
        {"kind": "utc_month", "fixed_seconds": None, "fixed_anchor_ns": 0},
    ],
)
def test_calendar_month_rejects_non_native_shapes(payload):
    with pytest.raises(ValueError, match="calendar month execution clock payload"):
        calendar_month_clock_from_payload(payload)


def test_calendar_month_json_roundtrip():
    import json

    clock = NativeBarClock(NativeClockKind.UTC_MONTH)
    assert (
        calendar_month_clock_from_payload(
            json.loads(json.dumps(calendar_month_clock_payload(clock)))
        )
        == clock
    )
