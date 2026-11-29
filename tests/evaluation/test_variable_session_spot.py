"""Synthetic explicit-session Spot replay and its fail-closed boundaries."""

from fractions import Fraction

import numpy as np
import pytest

from tests.evaluation.test_native_fixed_linear_carry import _cost, _HoldAfterEntry
from tests.evaluation.test_variable_session_linear_carry import (
    _PROCESSING_MINUTES,
    _dataset,
    _ns,
    _run,
    _values,
)
from trade_rl.data.contracts import VolumeUnit
from trade_rl.evaluation.series import SessionElapsedReturnSeries
from trade_rl.simulation import MarketExecutor, runtime_execution_policy_digest


def _spot_values():
    values = _values()
    values.update(
        volume_units=(VolumeUnit.BASE_ASSET,),
        contract_multipliers=np.ones(1),
        funding_due=np.zeros((6, 1), dtype=bool),
        funding_event_count=np.zeros((6, 1), dtype=np.int32),
        funding_rate=np.zeros((6, 1)),
        funding_price_rate=np.zeros((6, 1)),
    )
    return values


def _spot_run(dataset, policy, **changes):
    return _run(
        dataset,
        policy,
        **(
            {
                "native_session_linear_carry": False,
                "execution_cost": _cost(allow_short=False),
            }
            | changes
        ),
    )


def test_variable_spot_replay_exact_gap_cash_and_settlement():
    dataset = _dataset(_spot_values())
    policy = _HoldAfterEntry()
    result = _spot_run(dataset, policy)
    assert policy.calls == [0, 1, 2, 3]
    assert type(result.returns) is SessionElapsedReturnSeries
    assert result.returns.exact_elapsed_years == Fraction(154, 8760)
    assert result.ledger_evidence is not None
    rows = result.ledger_evidence.intervals.intervals
    cash = previous_equity = Fraction(1000)
    for index, (row, hours, minutes) in enumerate(
        zip(rows, (65, 1, 1, 22, 65), _PROCESSING_MINUTES[1:], strict=True), 1
    ):
        processing = Fraction(minutes, 60)
        gap_interest = cash * (hours - processing) / 24000
        if index == 1:
            cash -= 250
        if index == 5:
            cash += 250
        fee = Fraction(1, 4) if index in (1, 5) else 0
        cash -= fee
        interest = gap_interest + cash * processing / 24000
        cash += interest
        equity = cash + (250 if index < 5 else 0)
        assert row.cash_after == pytest.approx(float(cash))
        assert row.interval_cash_interest == pytest.approx(float(interest))
        assert row.interval_cost == pytest.approx(float(fee))
        assert row.interval_borrow_cost == row.interval_funding == 0
        assert row.interval_net_return == pytest.approx(
            float(equity / previous_equity - 1)
        )
        previous_equity = equity
    assert result.book.exact_quantities == (0,)
    assert result.book.cash == pytest.approx(float(cash))


def test_variable_spot_execution_digest_and_explicit_admission():
    dataset = _dataset(_spot_values())
    cost = _cost(allow_short=False)
    with pytest.raises(ValueError, match="variable session"):
        MarketExecutor(dataset, cost, strict_spot_cash=True)
    executor = MarketExecutor(
        dataset, cost, strict_spot_cash=True, native_variable_session_spot=True
    )
    common = {"strict_spot_cash": True, "funding_price_rate_present": True}
    assert executor.execution_policy_digest == runtime_execution_policy_digest(
        cost, **common, variable_session_opens=True
    )
    assert executor.execution_policy_digest != runtime_execution_policy_digest(
        cost, **common
    )
    policy = _HoldAfterEntry()
    with pytest.raises(ValueError, match="session open"):
        _spot_run(dataset, policy, expected_session_open_ns=None)
    assert policy.calls == []
    wrong = list(_ns(dataset.session_open_at))
    wrong[2] += 1_000_000_000
    with pytest.raises(ValueError, match="session open"):
        _spot_run(dataset, policy, expected_session_open_ns=tuple(wrong))
    assert policy.calls == []


def test_spot_executor_digest_rejects_rebound_dataset():
    from tests.evaluation.test_session_elapsed_replay import _dataset as legacy_dataset

    dataset = _dataset(_spot_values())
    executor = MarketExecutor(
        dataset,
        _cost(allow_short=False),
        strict_spot_cash=True,
        native_variable_session_spot=True,
    )
    _ = executor.execution_policy_digest
    executor.dataset = legacy_dataset()
    with pytest.raises(ValueError, match="fresh executor"):
        _ = executor.execution_policy_digest


def test_spot_executor_constructor_rejects_contract_units():
    dataset = _dataset()
    with pytest.raises(ValueError, match="Spot"):
        MarketExecutor(
            dataset,
            _cost(allow_short=False),
            strict_spot_cash=True,
            native_variable_session_spot=True,
        )


def _direct_run(dataset, policy, **changes):
    from trade_rl.evaluation.replay import run_shared_portfolio_replay

    return run_shared_portfolio_replay(
        dataset,
        policy,
        **(
            {
                "start_index": 0,
                "stop_index": 5,
                "initial_capital": 1000.0,
                "execution_cost": _cost(allow_short=False),
                "native_variable_session_spot": True,
                "strict_spot_cash": True,
                "settle_terminal_position": True,
            }
            | changes
        ),
    )


@pytest.mark.parametrize(
    "bad",
    [
        "unavailable",
        "late",
        "inactive",
        "untradable",
        "funding",
        "split",
        "dividend",
        "negative_cash",
    ],
)
def test_spot_future_inadmissible_rows_refuse_before_actor(bad):
    values = _spot_values()
    if bad in ("unavailable", "inactive", "untradable"):
        field = {
            "unavailable": "information_available",
            "inactive": "asset_active",
            "untradable": "tradable",
        }[bad]
        values[field] = np.ones((6, 1), dtype=bool)
        values[field][4, 0] = False
        if bad == "inactive":
            values["tradable"][4, 0] = False
    elif bad == "late":
        values["available_at"][4, 0] += np.timedelta64(1, "s")
    elif bad == "funding":
        # Even a zero-rate declared event is outside the Spot contract.
        values["funding_due"][4, 0] = True
        values["funding_event_count"][4, 0] = 1
    elif bad == "split":
        values["split_factor"] = np.ones((6, 1))
        values["split_factor"][4, 0] = 2.0
    elif bad == "dividend":
        values["dividend"] = np.zeros((6, 1))
        values["dividend"][4, 0] = 1.0
    else:
        values["cash_rate"][4] = -0.01
    dataset = _dataset(values)
    policy = _HoldAfterEntry()
    for run in (_spot_run, _direct_run):
        with pytest.raises(ValueError, match="complete available Spot"):
            run(dataset, policy)
        assert policy.calls == []


@pytest.mark.parametrize(
    "changes",
    [
        {"strict_spot_cash": False},
        {"settle_terminal_position": False},
        {"actor_decision_indices": (0, 2)},
        {"native_session_linear_carry": True},
        {"native_variable_session_spot": 1},
        {"execution_cost": _cost()},
        {
            "execution_cost": _cost(
                allow_short=False, processing_bar_volume_capacity=True
            )
        },
        {"execution_cost": _cost(allow_short=False, order_type="limit")},
    ],
)
def test_variable_spot_rejects_mixed_or_unsupported_replay_modes(changes):
    policy = _HoldAfterEntry()
    with pytest.raises(ValueError):
        _direct_run(_dataset(_spot_values()), policy, **changes)
    assert policy.calls == []


def test_spot_regular_close_grid_is_not_fixed_frequency(tmp_path):
    from trade_rl.data.artifacts.codec import (
        load_dataset_files,
        write_market_dataset_files,
    )
    from trade_rl.evaluation.session_returns import (
        load_session_elapsed_return_payload,
        session_elapsed_return_payload,
    )

    values = _spot_values()
    closes = values["timestamps"][0] + np.arange(6) * np.timedelta64(1, "h")
    values.update(
        timestamps=closes,
        available_at=closes[:, None].copy(),
        session_open_at=closes
        - np.array([30, 45, 15, 60, 20, 50]) * np.timedelta64(1, "m"),
        periods_per_year=Fraction(8760),
    )
    dataset = _dataset(values)
    write_market_dataset_files(tmp_path, dataset)
    restored = load_dataset_files(tmp_path)
    assert restored.dataset_id == dataset.dataset_id
    result = _spot_run(restored, _HoldAfterEntry())
    direct = _direct_run(restored, _HoldAfterEntry())
    assert type(result.returns) is SessionElapsedReturnSeries
    assert result.returns == direct.returns
    assert result.returns.periods_per_year == Fraction(8760)
    assert result.returns.exact_elapsed_years == Fraction(5, 8760)
    payload = session_elapsed_return_payload(restored, result.returns, start_index=0)
    assert load_session_elapsed_return_payload(restored, payload) == result.returns
    with pytest.raises(ValueError, match="duration-aware"):
        _ = result.returns.annualization_periods_per_year


def test_variable_spot_cost_and_profile_mutations_refuse_digest():
    from trade_rl.simulation.execution import ExecutionRuleStress

    dataset = _dataset(_spot_values())
    cost = _cost(allow_short=False)
    executor = MarketExecutor(
        dataset, cost, strict_spot_cash=True, native_variable_session_spot=True
    )
    digest = executor.execution_policy_digest
    executor.cost = _cost(allow_short=False, order_type="limit")
    with pytest.raises(ValueError, match="MARKET"):
        _ = executor.execution_policy_digest
    executor.cost = cost
    executor.rule_stress = ExecutionRuleStress(tick_size_factor=2.0)
    with pytest.raises(ValueError, match="stress"):
        _ = executor.execution_policy_digest
    executor.rule_stress = ExecutionRuleStress()
    assert executor.execution_policy_digest == digest
    with pytest.raises(ValueError, match="funding"):
        runtime_execution_policy_digest(
            cost,
            strict_spot_cash=True,
            variable_session_opens=True,
            funding_price_rate_present=False,
        )
