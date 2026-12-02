"""Synthetic source-clock admission oracles; never acquire market data."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from tests.evaluation.experiments.bootstrap.test_config import _valid_payload, _write
from tests.evaluation.experiments.bootstrap.test_final_window_config import _v3_payload
from trade_rl.evaluation.experiments.bootstrap.config import (
    load_canonical_m2_bootstrap_config,
)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("data_start", "1400-01-01T00:00:00+00:00"),
        ("data_start", "2500-01-01T00:00:00+00:00"),
        ("data_stop_exclusive", "2700-01-01T00:00:00+00:00"),
        ("final_evaluation_start", "2500-01-01T00:00:00+00:00"),
        ("final_evaluation_stop_exclusive", "2500-01-01T00:00:00+00:00"),
    ],
)
def test_bootstrap_rejects_unrepresentable_source_clock(
    tmp_path: Path, field: str, raw: str, direct: bool
) -> None:
    payload = _v3_payload() if field.startswith("final_") else _valid_payload()
    changes = {field: raw}
    if field == "final_evaluation_start":
        changes["final_evaluation_stop_exclusive"] = "2501-01-01T00:00:00+00:00"
    # An out-of-range instant must not be admitted under its wrapped int64
    # nanosecond projection, even if the projected chronology looks valid.
    with pytest.raises(ValueError, match=rf"{field}.*losslessly representable"):
        if direct:
            valid = load_canonical_m2_bootstrap_config(_write(tmp_path, payload))
            replace(
                valid,
                **{
                    key: datetime.fromisoformat(value) for key, value in changes.items()
                },
            )
        else:
            payload.update(changes)
            load_canonical_m2_bootstrap_config(_write(tmp_path, payload))


@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("data_start", "2024-01-01T00:00:00.000000001+00:00"),
        ("data_start", "2024-01-01T00:00:00,000000001Z"),
        ("data_stop_exclusive", "2025-01-01T00:00:00.0000000001Z"),
        ("data_start", "2024-01-01T00:00:00+00:00:00.000001"),
        ("data_start", "2024-01-01T00:00:00-00:00:00.000001"),
        ("data_start", "2024-01-01T09:00:00+09:00:00.000000001"),
        ("final_evaluation_start", "2025-01-01T00:00:00.000000001Z"),
        ("final_evaluation_stop_exclusive", "2025-04-01T00:00:00.000000001Z"),
    ],
)
def test_bootstrap_rejects_silently_truncated_clock_text(
    tmp_path: Path, field: str, raw: str
) -> None:
    payload = _v3_payload() if field.startswith("final_") else _valid_payload()
    payload[field] = raw
    with pytest.raises(ValueError, match=rf"{field}.*losslessly representable"):
        load_canonical_m2_bootstrap_config(_write(tmp_path, payload))


@pytest.mark.parametrize(
    "raw",
    [
        "2024-01-01T00:00:00.0000000000Z",
        "2024-01-01T09:00:00+09:00",
        "2023-12-31T19:00:00-05:00",
        "2024-01-01T09:00:00.25+09:00:00.25",
        "2024-01-01T00:00:00+00:00:00.000000000",
    ],
)
def test_exact_utc_aliases_keep_existing_config_digest(
    tmp_path: Path, raw: str
) -> None:
    payload = _valid_payload()
    expected = load_canonical_m2_bootstrap_config(_write(tmp_path, payload))
    payload["data_start"] = raw
    actual = load_canonical_m2_bootstrap_config(_write(tmp_path, payload))
    assert actual.digest == expected.digest
    assert actual.data_start == expected.data_start
    assert np.datetime64(actual.data_start.replace(tzinfo=None), "ns") == (
        np.datetime64("2024-01-01T00:00:00", "ns")
    )


@pytest.mark.parametrize(
    "field",
    [
        "data_start",
        "data_stop_exclusive",
        "final_evaluation_start",
        "final_evaluation_stop_exclusive",
    ],
)
@pytest.mark.parametrize("mode", ["substitute", "raise"])
def test_direct_bootstrap_clock_rejects_datetime_subclass_before_hooks(
    tmp_path: Path, field: str, mode: str
) -> None:
    config = load_canonical_m2_bootstrap_config(_write(tmp_path, _v3_payload()))
    expected = getattr(config, field)
    assert type(expected) is datetime

    class ForeignClock(datetime):
        def astimezone(self, tz=None):
            if mode == "raise":
                pytest.fail("foreign datetime normalization executed")
            return expected

    foreign = ForeignClock.fromtimestamp(expected.timestamp() + 3600, tz=timezone.utc)
    assert foreign.timestamp() != expected.timestamp()
    with pytest.raises(ValueError, match=rf"{field} must be a datetime"):
        replace(config, **{field: foreign})


def test_direct_native_bootstrap_clock_preserves_offset_alias_digest(
    tmp_path: Path,
) -> None:
    config = load_canonical_m2_bootstrap_config(_write(tmp_path, _v3_payload()))
    offset = timezone(timedelta(hours=9))
    fields = (
        "data_start",
        "data_stop_exclusive",
        "final_evaluation_start",
        "final_evaluation_stop_exclusive",
    )
    changed = replace(
        config, **{field: getattr(config, field).astimezone(offset) for field in fields}
    )
    assert changed.to_payload() == config.to_payload()
    assert changed.digest == config.digest
