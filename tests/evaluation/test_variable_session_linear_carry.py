"""Synthetic oracle for explicit session opens, not an inferred venue calendar."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.evaluation.test_native_fixed_linear_carry import _cost, _HoldAfterEntry
from tests.evaluation.test_session_linear_carry import _session_values
from trade_rl.data.artifacts.codec import load_dataset_files, write_market_dataset_files
from trade_rl.data.artifacts.verified_bytes import load_dataset_from_verified_bytes
from trade_rl.data.market import MarketDataset
from trade_rl.evaluation.series import SessionElapsedReturnSeries
from trade_rl.evaluation.session_returns import run_session_elapsed_portfolio_replay
from trade_rl.simulation import MarketExecutor, runtime_execution_policy_digest

_PROCESSING_MINUTES = (30, 45, 15, 60, 120, 90)


def _values():
    values = _session_values()
    times = values["timestamps"]
    values.update(
        session_open_at=times - np.array(_PROCESSING_MINUTES) * np.timedelta64(1, "m"),
        nominal_bar_hours=None,
        periods_per_year=Fraction(5 * 8760, 154),
        cash_rate=np.full(6, 0.365),
    )
    values["open"][3, 0] = 120.0
    values["high"][3, 0] = 120.0
    return values


def _dataset(values=None):
    return MarketDataset(
        **(_values() if values is None else values)
    ).with_content_identity({"fixture": "explicit-variable-session"})


def _ns(values):
    return tuple(int(t) for t in values.astype("datetime64[ns]").view(np.int64))


def _run(dataset, policy, **changes):
    return run_session_elapsed_portfolio_replay(
        dataset,
        policy,
        **(
            {
                "start_index": 0,
                "stop_index": 5,
                "expected_boundaries_ns": _ns(dataset.timestamps),
                "expected_session_open_ns": (
                    None
                    if dataset.session_open_at is None
                    else _ns(dataset.session_open_at)
                ),
                "initial_capital": 1000.0,
                "execution_cost": _cost(),
                "native_session_linear_carry": True,
            }
            | changes
        ),
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_variable_session_exact_open_carry_and_artifact_roundtrip(tmp_path, sign):
    dataset = _dataset()
    assert dataset.native_variable_session
    assert not dataset.regular_cadence
    with pytest.raises(ValueError, match="no fixed bar hours"):
        _ = dataset.bar_hours
    files = write_market_dataset_files(tmp_path, dataset)
    assert files.schema_version == "market_dataset_artifact_v7"
    from_bytes, digest = load_dataset_from_verified_bytes(
        files.manifest_path.read_bytes(), files.arrays_path.read_bytes()
    )
    assert digest == files.artifact_digest
    for restored in (load_dataset_files(tmp_path), from_bytes):
        assert restored.identity_verified and restored.dataset_id == dataset.dataset_id
        assert restored.periods_per_year == Fraction(5 * 8760, 154)
        assert np.array_equal(restored.session_open_at, dataset.session_open_at)
        assert not restored.session_open_at.flags.writeable

    policy = _HoldAfterEntry(sign)
    result = _run(from_bytes, policy)
    assert policy.calls == [0, 1, 2, 3]
    assert result.ledger_evidence is not None
    rows = result.ledger_evidence.intervals.intervals
    assert len(rows) == 5
    cash = previous_equity = Fraction(1000)
    for index, (row, hours, minutes) in enumerate(
        zip(rows, (65, 1, 1, 22, 65), _PROCESSING_MINUTES[1:], strict=True), 1
    ):
        processing = Fraction(minutes, 60)
        gap = hours - processing
        held_before = index > 1
        held_after = index < 5
        quantity = sign * Fraction(5, 4) if held_after else Fraction(0)
        gap_interest = cash * gap / 24000
        gap_borrow = Fraction(250) * gap / 24000 if held_before and sign < 0 else 0
        fee = Fraction(1, 4) if index in (1, 5) else Fraction(0)
        if index == 1:
            cash -= sign * 250
        if index == 5:
            cash += sign * 250
        cash -= fee
        processing_interest = cash * processing / 24000
        open_price = 120 if index == 3 else 100
        processing_borrow = (
            Fraction(5, 2) * open_price * processing / 24000
            if held_after and sign < 0
            else 0
        )
        funding = {1: -sign * Fraction(11, 4), 2: sign * Fraction(9, 8)}.get(
            index, Fraction(0)
        )
        interest = gap_interest + processing_interest
        borrow = gap_borrow + processing_borrow
        cash += interest + funding - borrow
        equity = cash + sign * 250 if held_after else cash
        assert row.next_index == index
        assert tuple(Fraction(q) for q in row.exact_quantities_after) == (quantity,)
        assert row.interval_cost == pytest.approx(float(fee))
        assert row.interval_funding == pytest.approx(float(funding))
        assert row.interval_cash_interest == pytest.approx(float(interest))
        assert row.interval_borrow_cost == pytest.approx(float(borrow))
        assert row.cash_after == pytest.approx(float(cash))
        assert row.portfolio_value_after == pytest.approx(float(equity))
        assert row.interval_net_return == pytest.approx(
            float(equity / previous_equity - 1)
        )
        previous_equity = equity
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == pytest.approx(float(cash))
    assert isinstance(result.returns, SessionElapsedReturnSeries)
    assert result.returns.exact_elapsed_years == Fraction(154, 8760)


def test_open_times_are_identity_and_independent_pin_not_nominal_approximation():
    first = _dataset()
    values = _values()
    values["session_open_at"][3] += np.timedelta64(5, "m")
    second = _dataset(values)
    assert first.dataset_id != second.dataset_id
    assert np.array_equal(first.timestamps, second.timestamps)
    with pytest.raises(ValueError, match="identity"):
        replace(first, session_open_at=values["session_open_at"])
    policy = _HoldAfterEntry(-1)
    with pytest.raises(ValueError, match="session open"):
        _run(second, policy, expected_session_open_ns=_ns(first.session_open_at))
    assert policy.calls == []
    assert (
        _run(first, _HoldAfterEntry(-1)).book.cash
        != _run(second, _HoldAfterEntry(-1)).book.cash
    )


@pytest.mark.parametrize(
    "bad",
    [
        "overlap",
        "equal_close",
        "nat",
        "subsecond",
        "wrong_shape",
        "numeric",
        "nominal",
        "frequency",
    ],
)
def test_invalid_variable_session_inputs(bad):
    values = _values()
    opens = values["session_open_at"]
    if bad == "overlap":
        opens[2] = values["timestamps"][1] - np.timedelta64(1, "s")
    elif bad == "equal_close":
        opens[2] = values["timestamps"][2]
    elif bad == "nat":
        opens[2] = np.datetime64("NaT")
    elif bad == "subsecond":
        opens[2] += np.timedelta64(1, "ns")
    elif bad == "wrong_shape":
        values["session_open_at"] = opens[:, None]
    elif bad == "numeric":
        values["session_open_at"] = opens.view(np.int64)
    elif bad == "nominal":
        values["nominal_bar_hours"] = 1.0
    elif bad == "frequency":
        values["periods_per_year"] = 1638
    with pytest.raises(ValueError):
        _dataset(values)


def test_variable_session_rejects_legacy_paths_and_distinguishes_policy_identity():
    dataset = _dataset()
    cost = _cost()
    with pytest.raises(ValueError, match="variable session"):
        MarketExecutor(dataset, cost)
    with pytest.raises(ValueError, match="session open"):
        _run(dataset, _HoldAfterEntry(), expected_session_open_ns=None)
    with pytest.raises(ValueError, match="variable session"):
        _run(dataset, _HoldAfterEntry(), native_session_linear_carry=False)
    with pytest.raises(ValueError, match="nominal"):
        _run(dataset, _HoldAfterEntry(), expected_nominal_bar_seconds=3600)
    executor = MarketExecutor(dataset, cost, native_session_linear_carry=True)
    old = runtime_execution_policy_digest(
        cost, funding_price_rate_present=True, native_session_linear_carry=True
    )
    assert executor.execution_policy_digest != old
    assert executor.execution_policy_digest == runtime_execution_policy_digest(
        cost,
        funding_price_rate_present=True,
        native_session_linear_carry=True,
        variable_session_opens=True,
    )


def test_variable_session_view_keeps_opens_and_recomputes_exact_frequency():
    from trade_rl.data.view import MarketDatasetView

    dataset = _dataset()
    view = MarketDatasetView(dataset, 1, 5)
    materialized = view.materialize()
    assert not materialized.identity_verified
    assert np.array_equal(materialized.session_open_at, dataset.session_open_at[1:5])
    assert materialized.periods_per_year == Fraction(3 * 8760, 24)
    assert materialized.session_gap_processing_ns(1) == (
        45 * 60 * 1_000_000_000,
        15 * 60 * 1_000_000_000,
    )
    assert materialized.with_content_identity().identity_verified


@pytest.mark.parametrize("mutation", ["missing", "modified", "numeric", "legacy"])
def test_variable_session_artifact_rejects_resealed_wrong_open_evidence(
    tmp_path, mutation
):
    from tests.data.test_market_dataset_artifact import _rewrite_artifact_arrays
    from tests.evaluation.test_session_linear_carry import _dataset as legacy_dataset

    dataset = legacy_dataset() if mutation == "legacy" else _dataset()
    files = write_market_dataset_files(tmp_path, dataset)
    with np.load(files.arrays_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if mutation == "missing":
        del arrays["session_open_at"]
    elif mutation == "modified":
        arrays["session_open_at"][3] += np.timedelta64(5, "m")
    elif mutation == "numeric":
        arrays["session_open_at"] = arrays["session_open_at"].view(np.int64)
    else:
        assert "session_open_at" not in arrays
        arrays["session_open_at"] = _dataset().session_open_at
    _rewrite_artifact_arrays(tmp_path, arrays)
    with pytest.raises(ValueError):
        load_dataset_files(tmp_path)
    with pytest.raises(ValueError):
        load_dataset_from_verified_bytes(
            files.manifest_path.read_bytes(), files.arrays_path.read_bytes()
        )


@pytest.mark.parametrize(
    "mutation",
    ["calendar", "missing_available", "missing_due", "missing_count", "missing_rate"],
)
def test_variable_session_requires_explicit_session_evidence(mutation):
    from trade_rl.data.contracts import MarketCalendarKind

    values = _values()
    if mutation == "calendar":
        values["calendar_kind"] = MarketCalendarKind.CONTINUOUS
    else:
        field = {
            "missing_available": "available_at",
            "missing_due": "funding_due",
            "missing_count": "funding_event_count",
            "missing_rate": "funding_price_rate",
        }[mutation]
        values[field] = None
    with pytest.raises(ValueError, match="variable session"):
        _dataset(values)


def test_variable_session_cannot_be_admitted_by_legacy_clock_or_executor():
    from tests.evaluation.test_session_linear_carry import _dataset as legacy_dataset
    from trade_rl.simulation.accounting import BookState

    dataset = _dataset()
    legacy = legacy_dataset()
    executor = MarketExecutor(legacy, _cost())
    executor.dataset = dataset
    with pytest.raises(ValueError, match="variable session"):
        _ = executor.execution_policy_digest

    signed = MarketExecutor(dataset, _cost(), native_session_linear_carry=True)
    book = BookState.zero(
        1, 1000.0, dataset.close[0], contract_multipliers=np.array([2.0])
    )
    with pytest.raises(ValueError, match="next-open"):
        signed.liquidate_at_close(book, index=1)
    policy = _HoldAfterEntry(-1)
    with pytest.raises(ValueError, match="session open sequence"):
        _run(legacy, policy, expected_session_open_ns=_ns(dataset.session_open_at))
    assert policy.calls == []


def test_variable_session_with_regular_closes_cannot_enter_fixed_clock_gym():
    from tests.strategies.rl.test_portfolio_env import _dataset as fixed_dataset
    from tests.strategies.rl.test_portfolio_env import _env
    from trade_rl.data.contracts import MarketCalendarKind

    base = fixed_dataset()
    opens = base.timestamps - np.timedelta64(30, "m")
    data = replace(
        base,
        calendar_kind=MarketCalendarKind.SESSION,
        periods_per_year=Fraction(8760),
        nominal_bar_hours=None,
        session_open_at=opens,
        funding_price_rate=np.zeros_like(base.close),
        funding_event_count=np.zeros_like(base.close, dtype=np.int32),
        funding_due=np.zeros_like(base.close, dtype=bool),
        identity_payload_json=None,
    ).with_content_identity()
    assert data.native_variable_session
    with pytest.raises(ValueError, match="variable session"):
        _env(data)


def test_variable_session_cannot_enter_existing_nominal_session_gym():
    from tests.strategies.rl.test_portfolio_session_elapsed import _bound
    from tests.strategies.rl.test_portfolio_session_linear_carry import (
        _dataset as fixed_session_dataset,
    )
    from tests.strategies.rl.test_portfolio_session_linear_carry import _env

    base = fixed_session_dataset()
    bound = _bound(base, 0, 5)
    duration = int((base.timestamps[-1] - base.timestamps[0]) / np.timedelta64(1, "s"))
    data = replace(
        base,
        periods_per_year=Fraction((base.n_bars - 1) * 365 * 86400, duration),
        nominal_bar_hours=None,
        session_open_at=base.timestamps - np.timedelta64(30, "m"),
        identity_payload_json=None,
    ).with_content_identity()
    with pytest.raises(ValueError, match="variable session"):
        _env(data, bound=bound)


@pytest.mark.parametrize("variable", [False, True])
def test_view_preserves_contract_multipliers_when_symbol_and_bar_counts_match(variable):
    from tests.data.test_market_dataset_v2 import kwargs
    from trade_rl.data.contracts import MarketCalendarKind, VolumeUnit
    from trade_rl.data.view import MarketDatasetView

    values = kwargs(n_bars=6, n_symbols=6)
    multipliers = np.arange(1, 7, dtype=float)
    values.update(
        volume_units=(VolumeUnit.CONTRACTS,) * 6,
        contract_multipliers=multipliers,
    )
    if variable:
        times = values["timestamps"]
        values.update(
            calendar_kind=MarketCalendarKind.SESSION,
            periods_per_year=Fraction(8760),
            session_open_at=times - np.timedelta64(30, "m"),
            available_at=np.broadcast_to(times[:, None], (6, 6)).copy(),
            funding_price_rate=np.zeros((6, 6)),
            funding_due=np.zeros((6, 6), dtype=bool),
            funding_event_count=np.zeros((6, 6), dtype=np.int32),
        )
    dataset = MarketDataset(**values).with_content_identity()
    materialized = MarketDatasetView(dataset, 1, 5).materialize()
    assert materialized.n_bars == 4
    assert materialized.symbols == dataset.symbols
    np.testing.assert_array_equal(materialized.contract_multipliers, multipliers)
    assert materialized.with_content_identity().identity_verified
