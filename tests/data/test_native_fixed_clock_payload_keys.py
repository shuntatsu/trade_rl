"""Native clock/frequency decoder key identity; fabricated payloads only."""

import json
from fractions import Fraction

import pytest

from trade_rl.data.native_clock import NativeBarClock, NativeClockKind
from trade_rl.data.native_execution_clock import (
    execution_clock_from_payload,
    execution_clock_payload,
    frequency_from_payload,
    frequency_payload,
)


class _ForeignKey(str):
    pass


@pytest.mark.parametrize("field", ["kind", "fixed_seconds", "fixed_anchor_ns"])
def test_execution_clock_requires_native_keys(field):
    payload = execution_clock_payload(NativeBarClock(NativeClockKind.UTC_WEEK))
    payload[_ForeignKey(field)] = payload.pop(field)
    with pytest.raises(ValueError, match="native execution clock payload"):
        execution_clock_from_payload(payload)


@pytest.mark.parametrize("field", ["numerator", "denominator"])
def test_frequency_requires_native_keys(field):
    payload = frequency_payload(Fraction(365, 7))
    payload[_ForeignKey(field)] = payload.pop(field)
    with pytest.raises(ValueError, match="exact annual frequency payload"):
        frequency_from_payload(payload)


def test_native_clock_and_frequency_json_roundtrip():
    clock = NativeBarClock(NativeClockKind.UTC_WEEK)
    assert (
        execution_clock_from_payload(
            json.loads(json.dumps(execution_clock_payload(clock)))
        )
        == clock
    )
    frequency = Fraction(365, 7)
    assert (
        frequency_from_payload(json.loads(json.dumps(frequency_payload(frequency))))
        == frequency
    )
