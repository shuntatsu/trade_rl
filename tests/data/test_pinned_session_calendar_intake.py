"""Independent calendar receipts and exact, complete source member admission."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from tests.data.test_native_variable_session_spot_builder import _args, _grid, _ns
from trade_rl.data import native_resampling
from trade_rl.data.build import native_spot
from trade_rl.data.native_clock import NativeBarClock, NativeClockKind
from trade_rl.data.source import NativeRawMarketSeries


def _payload():
    opens, closes = _grid()
    return {
        "schema_version": "explicit_utc_session_calendar_v1",
        "venue": "SYNTHETIC_TEST_VENUE",
        "calendar_id": "2026-session-revision-1",
        "available_at_ns": int(np.datetime64("2026-01-01", "ns").astype(np.int64)),
        "opens_ns": list(_ns(opens)),
        "closes_ns": list(_ns(closes)),
    }


def _encoded(body):
    return json.dumps(body, separators=(",", ":")).encode()


def _load(tmp_path, body=None, *, pin=None):
    from trade_rl.data.session_calendar import load_pinned_session_calendar

    raw = _encoded(_payload() if body is None else body)
    path = tmp_path / "calendar.json"
    path.write_bytes(raw)
    return load_pinned_session_calendar(
        path,
        expected_sha256=hashlib.sha256(raw).hexdigest() if pin is None else pin,
        expected_size_bytes=len(raw),
    )


def _fine():
    opens, closes = _grid()
    members = tuple(
        np.arange(
            o + np.timedelta64(15, "m"),
            c + np.timedelta64(15, "m"),
            np.timedelta64(15, "m"),
        )
        for o, c in zip(opens, closes, strict=True)
    )
    fine = np.concatenate(members).astype("datetime64[ns]")
    p = np.arange(len(fine), dtype=float) + 100.0
    values = np.column_stack(
        (p, p + 2, p - 1, p + 1, np.ones(len(p)), 2 * np.ones(len(p)))
    )
    clock = NativeBarClock(
        NativeClockKind.FIXED_ELAPSED, 900, np.datetime64("1970-01-01", "ns")
    )
    return clock, fine, values, tuple(len(x) for x in members)


def test_pinned_calendar_complete_resampling_and_dataset(tmp_path):
    calendar = _load(tmp_path)
    opens, closes = _grid()
    assert calendar.opens_ns == _ns(opens)
    assert calendar.closes_ns == _ns(closes)
    assert calendar.venue == "SYNTHETIC_TEST_VENUE"
    clock, fine, values, counts = _fine()
    bars = native_resampling.resample_complete_session_bars(
        calendar=calendar,
        source_clock=clock,
        source_closes=fine,
        source_available_at=fine,
        source_ohlcv=values,
        as_of=closes[-1],
    )
    np.testing.assert_array_equal(bars.closes, closes)
    np.testing.assert_array_equal(bars.available_at, closes)
    np.testing.assert_array_equal(bars.member_counts, counts)
    start = 0
    for row, count in zip(bars.ohlcv, counts, strict=True):
        stop = start + count
        assert tuple(row) == (
            100 + start,
            101 + stop,
            99 + start,
            100 + stop,
            count,
            2 * count,
        )
        start = stop
    args = _args()
    contract = args["sources"][0].contract
    v = bars.ohlcv
    raw = NativeRawMarketSeries(
        timestamps=bars.closes,
        available_at=bars.available_at,
        open=v[:, 0],
        high=v[:, 1],
        low=v[:, 2],
        close=v[:, 3],
        volume=v[:, 4],
        tradable=np.ones(len(v), dtype=bool),
        funding_rate=np.zeros(len(v)),
        funding_available=np.zeros(len(v), dtype=bool),
        funding_event_count=np.zeros(len(v), dtype=np.int32),
    )
    source = replace(
        args["sources"][0],
        raw=raw,
        expected_source_digest=native_spot.variable_session_spot_source_digest(
            raw, contract=contract, session_open_at=opens
        ),
    )
    args["sources"] = (source,)
    unbound = native_spot.build_native_variable_session_spot_dataset(**args)
    bound = native_spot.build_native_variable_session_spot_dataset(
        **args, session_calendar=calendar
    )
    assert bound.identity_verified
    assert bound.dataset_id != unbound.dataset_id
    np.testing.assert_array_equal(bound.features, unbound.features)
    identity = json.loads(bound.identity_payload_json)
    assert identity["session_calendar"]["source_sha256"] == calendar.source_sha256
    assert identity["session_calendar"]["calendar_id"] == calendar.calendar_id


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "extra",
        "duplicate",
        "outside",
        "shift",
        "late",
        "masked",
        "wrong_unit",
    ],
)
def test_resampling_refuses_incomplete_or_forged_members(tmp_path, case):
    calendar = _load(tmp_path)
    _, closes = _grid()
    clock, fine, values, _ = _fine()
    receipt = fine.copy()
    cutoff = closes[-1]
    if case == "missing":
        fine, receipt, values = (
            np.delete(fine, 3),
            np.delete(receipt, 3),
            np.delete(values, 3, axis=0),
        )
    elif case == "extra":
        fine, receipt, values = (
            np.insert(fine, 3, fine[3]),
            np.insert(receipt, 3, receipt[3]),
            np.insert(values, 3, values[3], axis=0),
        )
    elif case == "duplicate":
        fine[3] = fine[2]
    elif case == "outside":
        fine[0] -= np.timedelta64(15, "m")
    elif case == "shift":
        fine[3] += np.timedelta64(1, "s")
        receipt[3] += np.timedelta64(1, "s")
    elif case == "late":
        receipt[-1] += np.timedelta64(1, "ns")
    elif case == "masked":
        values = np.ma.array(values, mask=False)
    elif case == "wrong_unit":
        clock = NativeBarClock(NativeClockKind.UTC_MONTH)
    with pytest.raises(ValueError):
        native_resampling.resample_complete_session_bars(
            calendar=calendar,
            source_clock=clock,
            source_closes=fine,
            source_available_at=receipt,
            source_ohlcv=values,
            as_of=cutoff,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "other"),
        ("venue", ""),
        ("calendar_id", True),
        ("available_at_ns", True),
        ("opens_ns", [True, 2, 3]),
        ("closes_ns", []),
        ("unknown", 1),
    ],
)
def test_calendar_refuses_malformed_schema(tmp_path, field, value):
    body = _payload()
    body[field] = value
    with pytest.raises(ValueError):
        _load(tmp_path, body)


def test_calendar_pin_and_as_of_not_bypassed(tmp_path):
    body = _payload()
    body["opens_ns"][2] += 1_000_000_000
    with pytest.raises(ValueError, match="digest"):
        _load(tmp_path, body, pin=hashlib.sha256(_encoded(_payload())).hexdigest())
    calendar = _load(tmp_path, body)
    with pytest.raises(ValueError, match="calendar.*grid"):
        native_spot.build_native_variable_session_spot_dataset(
            **_args(), session_calendar=calendar
        )
    body = _payload()
    body["available_at_ns"] = body["closes_ns"][-1] + 10_000_000_000
    calendar = _load(tmp_path, body)
    with pytest.raises(ValueError, match="calendar.*as_of"):
        native_spot.build_native_variable_session_spot_dataset(
            **_args(), session_calendar=calendar
        )


@pytest.mark.parametrize(
    "mutation", ["overlap", "fractional", "zero", "nonmonotone", "overflow", "nat"]
)
def test_pinned_calendar_refuses_bad_intervals(tmp_path, mutation):
    body = _payload()
    if mutation == "overlap":
        body["opens_ns"][2] = body["closes_ns"][1] - 10**9
    elif mutation == "fractional":
        body["opens_ns"][2] += 1
    elif mutation == "zero":
        body["opens_ns"][2] = body["closes_ns"][2]
    elif mutation == "nonmonotone":
        body["closes_ns"][2] = body["closes_ns"][1]
    elif mutation == "overflow":
        body["opens_ns"][0] = 2**63
    elif mutation == "nat":
        body["opens_ns"][0] = -(2**63)
    with pytest.raises(ValueError):
        _load(tmp_path, body)


def test_calendar_file_byte_pin_schema_and_size_admission(tmp_path):
    from trade_rl.data.session_calendar import (
        PinnedSessionCalendar,
        load_pinned_session_calendar,
    )

    raw = _encoded(_payload())
    pin = hashlib.sha256(raw).hexdigest()
    path = tmp_path / "calendar.json"
    path.write_bytes(raw)
    for size in (True, 0, -1, 16 * 1024 * 1024 + 1, len(raw) - 1, len(raw) + 1):
        with pytest.raises(ValueError, match="size"):
            load_pinned_session_calendar(
                path, expected_sha256=pin, expected_size_bytes=size
            )
    for encoded in (
        b'{"venue":"a","venue":"b"}',
        raw.replace(b'"venue":', b'"\\u0076enue":"extra","venue":'),
        b"\xff",
        b"[" * 5000 + b"]" * 5000,
    ):
        with pytest.raises(ValueError):
            PinnedSessionCalendar(
                encoded, expected_sha256=hashlib.sha256(encoded).hexdigest()
            )
    with pytest.raises(ValueError, match="native bytes"):
        PinnedSessionCalendar(bytearray(raw), expected_sha256=pin)
    calendar = load_pinned_session_calendar(
        path, expected_sha256=pin, expected_size_bytes=len(raw)
    )
    original = calendar.opens_ns
    starts, _ = calendar.interval_bounds()
    starts[0] -= np.timedelta64(1, "s")
    path.write_bytes(raw + b" ")
    assert calendar.opens_ns == original
    with pytest.raises(ValueError, match="size"):
        load_pinned_session_calendar(
            path, expected_sha256=pin, expected_size_bytes=len(raw)
        )


def test_session_calendar_rejects_symlinked_receipt(tmp_path):
    import os

    from trade_rl.data.session_calendar import load_pinned_session_calendar

    if os.name == "nt":
        pytest.skip("symlink privileges not guaranteed")
    raw = _encoded(_payload())
    real = tmp_path / "real.json"
    real.write_bytes(raw)
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        load_pinned_session_calendar(
            link,
            expected_sha256=hashlib.sha256(raw).hexdigest(),
            expected_size_bytes=len(raw),
        )


def test_session_member_publication_and_calendar_revision_are_bound(tmp_path):
    calendar = _load(tmp_path)
    clock, fine, values, counts = _fine()
    _, closes = _grid()
    receipts = fine.copy()
    receipts[0] = closes[1] + np.timedelta64(1, "ns")
    bars = native_resampling.resample_complete_session_bars(
        calendar=calendar,
        source_clock=clock,
        source_closes=fine,
        source_available_at=receipts,
        source_ohlcv=values,
        as_of=closes[-1],
    )
    assert bars.available_at[0] == receipts[0]
    np.testing.assert_array_equal(bars.member_counts, counts)
    body = _payload()
    body["calendar_id"] = "2026-session-revision-2"
    revised = _load(tmp_path, body)
    a = native_spot.build_native_variable_session_spot_dataset(
        **_args(), session_calendar=calendar
    )
    b = native_spot.build_native_variable_session_spot_dataset(
        **_args(), session_calendar=revised
    )
    assert a.dataset_id != b.dataset_id
    np.testing.assert_array_equal(a.features, b.features)
    # Shift an open to a valid second boundary, but not the source clock phase.
    body["opens_ns"][0] += 10**9
    shifted = _load(tmp_path, body)
    with pytest.raises(ValueError, match="complete fixed members"):
        native_resampling.resample_complete_session_bars(
            calendar=shifted,
            source_clock=clock,
            source_closes=fine,
            source_available_at=fine,
            source_ohlcv=values,
            as_of=closes[-1],
        )


def test_complete_session_resampling_rejects_unpublished_sentinel(tmp_path):
    # A finite max datetime64 sentinel is never published, even at a max cutoff.
    calendar = _load(tmp_path)
    clock, fine, values, _ = _fine()
    receipts = fine.copy()
    receipts[-1] = np.datetime64(np.iinfo(np.int64).max, "ns")
    with pytest.raises(ValueError, match="published"):
        native_resampling.resample_complete_session_bars(
            calendar=calendar,
            source_clock=clock,
            source_closes=fine,
            source_available_at=receipts,
            source_ohlcv=values,
            as_of=np.datetime64(np.iinfo(np.int64).max, "ns"),
        )


def test_fixed_resampling_also_refuses_unpublished_sentinel():
    clock = NativeBarClock(
        NativeClockKind.FIXED_ELAPSED, 900, np.datetime64("1970-01-01", "ns")
    )
    fine = np.array(
        ["2026-01-01T00:15:00", "2026-01-01T00:30:00"], dtype="datetime64[ns]"
    )
    receipts = fine.copy()
    receipts[0] = np.datetime64(np.iinfo(np.int64).max, "ns")
    with pytest.raises(ValueError, match="published"):
        native_resampling.resample_complete_native_bars(
            source_clock=clock,
            source_closes=fine,
            source_available_at=receipts,
            source_ohlcv=np.ones((2, 6)),
            target_clock=clock,
            target_closes=fine,
            as_of=np.datetime64(np.iinfo(np.int64).max, "ns"),
        )


def test_late_calendar_revision_cannot_be_used_as_ex_ante_schedule(tmp_path):
    body = _payload()
    body["available_at_ns"] = body["opens_ns"][0] + 1
    calendar = _load(tmp_path, body)
    clock, fine, values, _ = _fine()
    _, closes = _grid()
    with pytest.raises(ValueError, match="calendar.*first open"):
        native_spot.build_native_variable_session_spot_dataset(
            **_args(), session_calendar=calendar
        )
    with pytest.raises(ValueError, match="calendar.*first open"):
        native_resampling.resample_complete_session_bars(
            calendar=calendar,
            source_clock=clock,
            source_closes=fine,
            source_available_at=fine,
            source_ohlcv=values,
            as_of=closes[-1],
        )


def test_calendar_intake_replay_from_reloaded_artifact(tmp_path):
    from tests.data.test_native_execution_dataset import native_cost
    from tests.evaluation.test_native_fixed_linear_carry import _HoldAfterEntry
    from trade_rl.data.artifacts.codec import (
        load_dataset_files,
        write_market_dataset_files,
    )
    from trade_rl.evaluation.session_returns import run_session_elapsed_portfolio_replay

    calendar = _load(tmp_path)
    opens, closes = calendar.interval_bounds()
    clock, fine, values, counts = _fine()
    values[:, :4] = 100.0
    bars = native_resampling.resample_complete_session_bars(
        calendar=calendar,
        source_clock=clock,
        source_closes=fine,
        source_available_at=fine,
        source_ohlcv=values,
        as_of=closes[-1],
    )
    args = _args(flat=True)
    source = args["sources"][0]
    raw = replace(
        source.raw,
        volume=bars.ohlcv[:, 4],
        available_at=bars.available_at,
        open=bars.ohlcv[:, 0],
        high=bars.ohlcv[:, 1],
        low=bars.ohlcv[:, 2],
        close=bars.ohlcv[:, 3],
    )
    args["sources"] = (
        replace(
            source,
            raw=raw,
            expected_source_digest=native_spot.variable_session_spot_source_digest(
                raw, contract=source.contract, session_open_at=opens
            ),
        ),
    )
    dataset = native_spot.build_native_variable_session_spot_dataset(
        **args, session_calendar=calendar
    )
    write_market_dataset_files(tmp_path / "dataset", dataset)
    loaded = load_dataset_files(tmp_path / "dataset")
    assert loaded.dataset_id == dataset.dataset_id and loaded.identity_verified
    np.testing.assert_array_equal(loaded.volume[:, 0], counts)
    assert (
        json.loads(loaded.identity_payload_json)["session_calendar"]
        == calendar.source_identity()
    )
    result = run_session_elapsed_portfolio_replay(
        loaded,
        _HoldAfterEntry(),
        start_index=0,
        stop_index=5,
        expected_boundaries_ns=calendar.closes_ns,
        expected_session_open_ns=calendar.opens_ns,
        initial_capital=1000.0,
        execution_cost=native_cost(fee_rate=0.001),
    )
    assert result.book.exact_quantities == (0,)
    # Entry target is 2.5 units, capped to two units by the first
    # actual session's two 15-minute members at one unit volume each.
    # The terminal previous-bar capacity admits both units. Only two
    # 0.2 fees are charged, and the reserved terminal row must flatten.
    assert result.ledger_evidence is not None
    rows = result.ledger_evidence.intervals.intervals
    assert rows[0].exact_quantities_after == ("2",)
    assert rows[-1].exact_quantities_after == ("0",)
    assert rows[0].interval_cost == pytest.approx(0.2)
    assert rows[-1].interval_cost == pytest.approx(0.2)
    assert result.book.cash == pytest.approx(999.6)


@pytest.mark.parametrize(
    "late, digest",
    [
        (False, "bc1d664a89190893643c083a87b6ab455a564395adf9a3a3e6b7cd6d0ae60b39"),
        (True, "83fbc21632e9439e00712fb8372d9eaf039102cb2439837a5e7d66ff9ee31599"),
    ],
)
def test_array_only_session_identity_remains_exact(late, digest):
    # Captured by executing actual previous source at e8dd9e4f.
    d = native_spot.build_native_variable_session_spot_dataset(**_args(late=late))
    assert d.dataset_id == digest
    assert "session_calendar" not in json.loads(d.identity_payload_json)


def test_long_session_resampling_visits_each_member_once(monkeypatch):
    from trade_rl.data.session_calendar import PinnedSessionCalendar

    # Three artificial 250-session years, with periodic shortened sessions.
    # The calendar is synthetic and not a representation of any venue.
    count = 750
    opens = np.datetime64("2020-01-01T09:00:00", "s") + np.arange(
        count
    ) * np.timedelta64(1, "D")
    member_counts = np.where(np.arange(count) % 11 == 0, 14, 26)
    closes = opens + member_counts * np.timedelta64(15, "m")
    body = {
        **_payload(),
        "available_at_ns": int(opens[0].astype("datetime64[ns]").astype(np.int64))
        - 10**9,
        "opens_ns": list(_ns(opens)),
        "closes_ns": list(_ns(closes)),
    }
    encoded = _encoded(body)
    calendar = PinnedSessionCalendar(
        encoded, expected_sha256=hashlib.sha256(encoded).hexdigest()
    )
    fine = np.concatenate(
        tuple(
            np.arange(
                o + np.timedelta64(15, "m"),
                c + np.timedelta64(15, "m"),
                np.timedelta64(15, "m"),
            )
            for o, c in zip(opens, closes, strict=True)
        )
    )
    prices = np.arange(len(fine), dtype=float) / 1000 + 100.0
    values = np.column_stack(
        (prices, prices + 1, prices - 1, prices, np.ones(len(fine)), prices)
    )
    clock = NativeBarClock(
        NativeClockKind.FIXED_ELAPSED, 900, np.datetime64("1970-01-01", "ns")
    )
    original = native_resampling.resample_complete_native_bars
    sizes = []

    def record(**kwargs):
        sizes.append(len(kwargs["source_closes"]))
        return original(**kwargs)

    monkeypatch.setattr(native_resampling, "resample_complete_native_bars", record)
    bars = native_resampling.resample_complete_session_bars(
        calendar=calendar,
        source_clock=clock,
        source_closes=fine,
        source_available_at=fine,
        source_ohlcv=values,
        as_of=closes[-1],
    )
    assert sizes == member_counts.tolist()
    assert sum(sizes) == len(fine)
    np.testing.assert_array_equal(bars.member_counts, member_counts)
    np.testing.assert_array_equal(bars.available_at, closes)
    stop = np.cumsum(member_counts)
    start = stop - member_counts
    np.testing.assert_array_equal(bars.ohlcv[:, 0], prices[start])
    np.testing.assert_array_equal(bars.ohlcv[:, 3], prices[stop - 1])
    np.testing.assert_array_equal(bars.ohlcv[:, 4], member_counts)
