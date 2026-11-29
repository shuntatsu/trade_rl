from __future__ import annotations

import inspect
import math
from dataclasses import replace

import numpy as np
import pytest

from tests.strategies.test_ppo_intent import SequenceStrategy, market, pooled_market
from trade_rl.data.market import MarketDataset
from trade_rl.evaluation.directional import CloseAtEndStrategy
from trade_rl.evaluation.directional_contract import DIRECTIONAL_BASE_EXECUTION_COST
from trade_rl.evaluation.replay import run_single_symbol_replay
from trade_rl.risk import PreTradeRisk, PreTradeRiskConfig
from trade_rl.strategies.position_intent import PositionIntent
from trade_rl.strategies.rl.ppo import PPOTradingEnv
from trade_rl.strategies.rl.ppo_normalization import fit_ppo_feature_normalizer


def _flat_cost_market():
    base = market()
    flat = np.full_like(base.close, 100.0)
    return replace(
        base,
        open=flat.copy(),
        high=flat.copy(),
        low=flat.copy(),
        close=flat.copy(),
        fee_rate=np.full_like(base.close, 0.001),
        spread_rate=np.full_like(base.close, 0.002),
    )


def _with_late_mark(dataset: MarketDataset, *, row_index: int) -> MarketDataset:
    assert dataset.available_at is not None
    assert dataset.information_available is not None
    available_at = dataset.available_at.copy()
    information_available = dataset.information_available.copy()
    available_at[row_index, 0] = dataset.timestamps[row_index] + np.timedelta64(1, "h")
    information_available[row_index, 0] = False
    return replace(
        dataset,
        available_at=available_at,
        information_available=information_available,
    )


def _track_mark_price_reads(monkeypatch) -> list[str]:
    reads: list[str] = []
    original_resolved_array = MarketDataset.resolved_array

    def track(data: MarketDataset, name: str) -> np.ndarray:
        if name == "mark_price":
            reads.append(name)
        return original_resolved_array(data, name)

    monkeypatch.setattr(MarketDataset, "resolved_array", track)
    return reads


def test_ppo_constructor_does_not_read_unselected_start_marks(monkeypatch) -> None:
    dataset = _with_late_mark(_flat_cost_market(), row_index=0)
    raw_start_marks = dataset.resolved_array("mark_price")[0].copy()
    mark_price_reads = _track_mark_price_reads(monkeypatch)
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
    )

    assert env.active_symbol_index == -1
    assert env.book.portfolio_value == pytest.approx(env.initial_capital)
    assert mark_price_reads == []
    assert np.array_equal(env.book.mark_prices, np.ones_like(raw_start_marks))

    with pytest.raises(ValueError, match="decision-time mark unavailable"):
        env.reset(seed=17)

    assert env.active_symbol_index == 0
    assert mark_price_reads == []
    assert np.array_equal(env.book.mark_prices, np.ones_like(raw_start_marks))


def test_ppo_constructor_keeps_cash_book_until_on_time_round_robin_reset(
    monkeypatch,
) -> None:
    dataset = pooled_market()
    raw_start_marks = dataset.resolved_array("mark_price")[0].copy()
    mark_price_reads = _track_mark_price_reads(monkeypatch)
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        symbol_indices=(0, 1),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
    )

    assert env.active_symbol_index == -1
    assert env.book.portfolio_value == pytest.approx(env.initial_capital)
    assert mark_price_reads == []
    assert np.array_equal(env.book.mark_prices, np.ones_like(raw_start_marks))

    _, first_info = env.reset(seed=17)
    assert first_info["symbol_index"] == 0
    assert np.array_equal(env.book.mark_prices, raw_start_marks)

    _, second_info = env.reset()
    assert second_info["symbol_index"] == 1
    assert mark_price_reads


def test_ppo_step_rejects_late_target_before_advancing_or_returning() -> None:
    env = PPOTradingEnv(
        _with_late_mark(_flat_cost_market(), row_index=1),
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
    )
    env.reset(seed=19)

    with pytest.raises(ValueError, match="decision-time mark unavailable"):
        env.step(2)

    assert env.index == 0
    assert env.book.quantities[0] == pytest.approx(0.0)


def test_ppo_terminal_observation_and_settlement_reject_late_endpoint() -> None:
    delayed_endpoint = _with_late_mark(_flat_cost_market(), row_index=3)
    env = PPOTradingEnv(
        delayed_endpoint,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
    )
    env.reset(seed=23)
    env.step(2)
    env.step(2)

    with pytest.raises(ValueError, match="decision-time mark unavailable"):
        env.step(2)

    assert env.index == 2

    settling_env = PPOTradingEnv(
        delayed_endpoint,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        settle_terminal_position=True,
    )
    settling_env.reset(seed=29)
    settling_env.step(2)

    with pytest.raises(ValueError, match="decision-time mark unavailable"):
        settling_env.step(2)

    assert settling_env.index == 2


def test_terminal_settlement_matches_directional_close_at_end_economics() -> None:
    dataset = _flat_cost_market()
    replay = run_single_symbol_replay(
        dataset,
        CloseAtEndStrategy(
            SequenceStrategy((PositionIntent.LONG, PositionIntent.LONG)),
            close_index=2,
        ),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
    )
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        settle_terminal_position=True,
    )
    env.reset(seed=7)

    _, first_reward, first_terminated, _, _ = env.step(2)
    _, final_reward, final_terminated, _, final_info = env.step(2)

    assert first_terminated is False
    assert final_terminated is True
    assert final_info["intent"] is PositionIntent.LONG
    assert env.index == 3
    assert env.current_intent is PositionIntent.FLAT
    assert env.desired_quantity == pytest.approx(0.0)
    assert env.book.quantities[0] == pytest.approx(0.0)
    assert env.book.quantities[0] == pytest.approx(replay.book.quantities[0])
    assert env.book.portfolio_value == pytest.approx(replay.book.portfolio_value)
    assert env.book.total_cost == pytest.approx(replay.book.total_cost)
    assert final_info["terminal_settlement_intervals"] == 1
    assert abs(float(final_info["terminal_settlement_start_weight"])) > 0.0
    assert final_info["realized_weight"] == pytest.approx(
        final_info["terminal_settlement_start_weight"]
    )
    assert float(final_info["terminal_settlement_final_weight"]) == pytest.approx(0.0)
    assert float(final_info["terminal_settlement_cost_amount"]) > 0.0

    expected = np.log1p(replay.returns.values)
    assert first_reward == pytest.approx(expected[0])
    assert final_reward == pytest.approx(expected[1] + expected[2])


def test_terminal_settlement_option_matches_training_environment_replay() -> None:
    replay_parameters = inspect.signature(run_single_symbol_replay).parameters
    assert "settle_terminal_position" in replay_parameters, (
        "evaluation replay must support the same terminal settlement as training"
    )

    dataset = _flat_cost_market()
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        settle_terminal_position=True,
    )
    env.reset(seed=31)
    env_rewards = [env.step(2)[1], env.step(2)[1]]

    replay = run_single_symbol_replay(
        dataset,
        SequenceStrategy((PositionIntent.LONG, PositionIntent.LONG)),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        settle_terminal_position=True,
    )

    assert env_rewards == pytest.approx(
        [
            np.log1p(replay.returns.values[0]),
            np.log1p(replay.returns.values[1:]).sum(),
        ]
    )
    assert env.book.quantities[0] == pytest.approx(0.0)
    assert replay.book.quantities[0] == pytest.approx(0.0)
    assert env.book.portfolio_value == pytest.approx(replay.book.portfolio_value)
    assert env.book.total_cost == pytest.approx(replay.book.total_cost)
    assert len(replay.returns.values) == 3
    assert replay.active_order_remainders == ()

    with pytest.raises(RuntimeError, match="terminated"):
        env.step(1)


def test_terminal_settlement_reserves_latency_window_and_matches_replay() -> None:
    dataset = _flat_cost_market()
    execution_cost = replace(
        DIRECTIONAL_BASE_EXECUTION_COST,
        order_latency_bars=1,
    )
    replay = run_single_symbol_replay(
        dataset,
        CloseAtEndStrategy(
            SequenceStrategy((PositionIntent.LONG,)),
            close_index=1,
        ),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=execution_cost,
    )
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=execution_cost,
        settle_terminal_position=True,
    )
    env.reset(seed=11)

    _, reward, terminated, truncated, info = env.step(2)

    assert terminated is True
    assert truncated is False
    assert env.agent_stop_index == 1
    assert info["terminal_settlement_intervals"] == 2
    assert env.book.quantities[0] == pytest.approx(replay.book.quantities[0])
    assert env.book.portfolio_value == pytest.approx(replay.book.portfolio_value)
    assert env.book.total_cost == pytest.approx(replay.book.total_cost)
    assert reward == pytest.approx(float(np.log1p(replay.returns.values).sum()))


def test_terminal_settlement_matches_partial_fill_residual() -> None:
    base = _flat_cost_market()
    dataset = replace(
        base,
        max_participation_rate=np.full_like(base.close, 1e-6),
    )
    replay = run_single_symbol_replay(
        dataset,
        CloseAtEndStrategy(
            SequenceStrategy((PositionIntent.LONG, PositionIntent.LONG)),
            close_index=2,
        ),
        start_index=0,
        stop_index=3,
        gross_budget=0.5,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
    )
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.5,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        settle_terminal_position=True,
    )
    env.reset(seed=13)

    env.step(2)
    _, _, terminated, _, info = env.step(2)

    assert terminated is True
    assert float(info["terminal_settlement_final_weight"]) != 0.0
    assert env.book.quantities[0] == pytest.approx(replay.book.quantities[0])
    assert env.book.portfolio_value == pytest.approx(replay.book.portfolio_value)
    assert env.book.total_cost == pytest.approx(replay.book.total_cost)


def test_terminal_settlement_passes_flat_target_through_turnover_risk() -> None:
    dataset = _flat_cost_market()
    risk_config = PreTradeRiskConfig(
        max_gross=1.0,
        max_abs_weight=1.0,
        max_turnover=0.05,
        drawdown_start=1.0,
        drawdown_stop=1.0,
    )
    replay = run_single_symbol_replay(
        dataset,
        CloseAtEndStrategy(
            SequenceStrategy((PositionIntent.LONG, PositionIntent.LONG)),
            close_index=2,
        ),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        risk=PreTradeRisk(risk_config),
    )
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        risk_config=risk_config,
        settle_terminal_position=True,
    )
    env.reset(seed=17)

    env.step(2)
    _, _, terminated, _, info = env.step(2)

    assert terminated is True
    assert "max_turnover" in info["terminal_settlement_risk_reasons"]
    assert env.book.quantities[0] == pytest.approx(replay.book.quantities[0])
    assert env.book.portfolio_value == pytest.approx(replay.book.portfolio_value)


def test_terminal_settlement_normalizer_uses_only_agent_decision_rows() -> None:
    dataset = _flat_cost_market()
    normalizer = fit_ppo_feature_normalizer(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=2,
    )

    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        feature_normalizer=normalizer,
        settle_terminal_position=True,
    )

    assert env.agent_stop_index == 2

    wrong_scope = fit_ppo_feature_normalizer(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
    )
    with pytest.raises(ValueError, match="training scope"):
        PPOTradingEnv(
            dataset,
            feature_indices=(0,),
            start_index=0,
            stop_index=3,
            gross_budget=0.1,
            execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
            feature_normalizer=wrong_scope,
            settle_terminal_position=True,
        )


def test_terminal_settlement_rejects_window_without_agent_interval() -> None:
    with pytest.raises(ValueError, match="at least one agent interval"):
        PPOTradingEnv(
            _flat_cost_market(),
            feature_indices=(0,),
            start_index=0,
            stop_index=1,
            gross_budget=0.1,
            execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
            settle_terminal_position=True,
        )


def test_terminal_settlement_remains_opt_in_for_generic_env() -> None:
    dataset = _flat_cost_market()
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
    )
    env.reset(seed=23)

    info: dict[str, object] = {}
    terminated = False
    for action in (2, 2, 2):
        _, _, terminated, _, info = env.step(action)

    assert terminated is True
    assert env.current_intent is PositionIntent.LONG
    assert env.book.quantities[0] > 0.0
    assert "terminal_settlement_intervals" not in info


def test_terminal_settlement_preserves_residual_when_close_is_not_tradable() -> None:
    base = _flat_cost_market()
    tradable = base.tradable.copy()
    tradable[3, 0] = False
    dataset = replace(base, tradable=tradable)
    replay = run_single_symbol_replay(
        dataset,
        CloseAtEndStrategy(
            SequenceStrategy((PositionIntent.LONG, PositionIntent.LONG)),
            close_index=2,
        ),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
    )
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.1,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        settle_terminal_position=True,
    )
    env.reset(seed=29)

    env.step(2)
    _, _, terminated, _, info = env.step(2)

    assert terminated is True
    assert abs(float(info["terminal_settlement_final_weight"])) > 0.0
    assert env.book.quantities[0] == pytest.approx(replay.book.quantities[0])
    assert env.book.portfolio_value == pytest.approx(replay.book.portfolio_value)


def test_terminal_settlement_matches_economic_termination_path() -> None:
    base = _flat_cost_market()
    prices = np.asarray([[100.0], [100.0], [100.0], [300.0]])
    dataset = replace(
        base,
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
    )
    replay = run_single_symbol_replay(
        dataset,
        CloseAtEndStrategy(
            SequenceStrategy((PositionIntent.SHORT, PositionIntent.SHORT)),
            close_index=2,
        ),
        start_index=0,
        stop_index=3,
        gross_budget=1.0,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
    )
    env = PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=1.0,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        settle_terminal_position=True,
    )
    env.reset(seed=31)

    env.step(0)
    _, reward, terminated, _, info = env.step(0)

    assert terminated is True
    assert np.isfinite(reward)
    assert env.book.termination_reason == replay.book.termination_reason
    assert env.book.portfolio_value == pytest.approx(replay.book.portfolio_value)
    assert info["terminal_settlement_termination_reason"] == env.book.termination_reason


def _residual_env(dataset: MarketDataset) -> PPOTradingEnv:
    return PPOTradingEnv(
        dataset,
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.5,
        initial_capital=1_000.0,
        execution_cost=DIRECTIONAL_BASE_EXECUTION_COST,
        settle_terminal_position=True,
    )


def test_unsettled_terminal_residual_pays_modelled_exit_cost() -> None:
    base = _flat_cost_market()
    dataset = replace(
        base,
        max_participation_rate=np.full_like(base.close, 1e-6),
    )
    env = _residual_env(dataset)
    env.reset(seed=13)

    _, first_reward, _, _, _ = env.step(2)
    _, final_reward, terminated, truncated, info = env.step(2)

    assert terminated is True and truncated is False
    assert info["terminal_settlement_complete"] is False
    assert info["terminal_settlement_status"] == "unsettled_residual"
    notional = abs(float(env.book.position_values[0]))
    assert notional > 0.0
    exit_cost = float(info["terminal_residual_exit_cost_amount"])
    # Dataset fee plus the full dataset spread on the residual notional.
    assert exit_cost >= notional * (0.001 + 0.002) - 1e-9
    residual = info["terminal_residual"]
    assert isinstance(residual, dict)
    assert residual["symbols"][0]["method"] == "modelled_taker_exit"
    value = env.book.portfolio_value
    free_mark_total = math.log(value / env.initial_capital)
    assert first_reward + final_reward == pytest.approx(
        math.log((value - exit_cost) / env.initial_capital)
    )
    assert first_reward + final_reward < free_mark_total - 1e-6
    assert float(info["terminal_residual_log_return"]) == pytest.approx(
        math.log1p(-exit_cost / value)
    )


def test_untradable_close_residual_is_written_off() -> None:
    base = _flat_cost_market()
    tradable = base.tradable.copy()
    tradable[3, 0] = False
    env = _residual_env(replace(base, tradable=tradable))
    env.reset(seed=29)

    env.step(2)
    _, _, terminated, _, info = env.step(2)

    assert terminated is True
    assert info["terminal_settlement_complete"] is False
    residual = info["terminal_residual"]
    assert isinstance(residual, dict)
    symbol = residual["symbols"][0]
    assert symbol["method"] == "write_off"
    assert float(info["terminal_residual_exit_cost_amount"]) == pytest.approx(
        abs(float(env.book.position_values[0]))
    )


def test_fully_settled_ppo_terminal_reports_complete_and_zero_cost() -> None:
    env = _residual_env(_flat_cost_market())
    env.reset(seed=7)

    env.step(2)
    _, _, terminated, _, info = env.step(2)

    assert terminated is True
    assert env.book.quantities[0] == pytest.approx(0.0)
    assert info["terminal_settlement_complete"] is True
    assert info["terminal_settlement_status"] == "complete"
    assert info["terminal_residual_exit_cost_amount"] == 0.0
    assert info["terminal_residual_log_return"] == 0.0


def _assert_failed_episode_requires_reset(env: PPOTradingEnv) -> None:
    index = env.index
    quantities = env.book.exact_quantities
    cash = env.book.cash
    history = tuple(env.book.returns_history)
    decisions = env.minimum_hold_decision_count
    with pytest.raises(RuntimeError, match="reset required"):
        env.step(2)
    assert env.index == index
    assert env.book.exact_quantities == quantities
    assert env.book.cash == cash
    assert tuple(env.book.returns_history) == history
    assert env.minimum_hold_decision_count == decisions


@pytest.mark.parametrize("operation", ["reset", "step"])
@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt])
def test_failed_ppo_observation_requires_fresh_reset(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    error_type: type[BaseException],
) -> None:
    env = _residual_env(_flat_cost_market())

    def fail_observation() -> np.ndarray:
        raise error_type("injected observation failure")

    if operation == "step":
        env.reset(seed=17)
    with monkeypatch.context() as patch:
        patch.setattr(env, "_encoded_observation", fail_observation)
        with pytest.raises(error_type, match="injected observation failure"):
            if operation == "reset":
                env.reset(seed=17)
            else:
                env.step(2)

    # The step fault occurs after execution, not during action validation.
    assert env.index == (0 if operation == "reset" else 1)
    _assert_failed_episode_requires_reset(env)
    actual_observation, _ = env.reset(seed=17)
    clean = _residual_env(_flat_cost_market())
    expected_observation, _ = clean.reset(seed=17)
    np.testing.assert_array_equal(actual_observation, expected_observation)
    actual = env.step(2)
    expected = clean.step(2)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1:] == expected[1:]
    assert env.book.exact_quantities == clean.book.exact_quantities
    assert env.book.cash == clean.book.cash


def test_ppo_late_settlement_row_failure_cannot_be_retried_as_actor_step() -> None:
    env = _residual_env(_with_late_mark(_flat_cost_market(), row_index=3))
    env.reset(seed=19)
    env.step(2)
    with pytest.raises(ValueError, match="decision-time mark unavailable"):
        env.step(2)
    assert env.index == 2
    assert len(env.book.returns_history) == 2
    _assert_failed_episode_requires_reset(env)


def test_ppo_residual_valuation_failure_requires_fresh_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_rl.strategies.rl import ppo

    env = _residual_env(_flat_cost_market())
    env.reset(seed=23)
    env.step(2)

    def fail_valuation(*args: object, **kwargs: object) -> None:
        raise ValueError("injected terminal residual valuation failure")

    with monkeypatch.context() as patch:
        patch.setattr(ppo, "terminal_residual_exit_cost", fail_valuation)
        with pytest.raises(
            ValueError, match="injected terminal residual valuation failure"
        ):
            env.step(2)
    assert env.index == env.stop_index
    assert len(env.book.returns_history) == 3
    _assert_failed_episode_requires_reset(env)


def test_ppo_observer_failure_does_not_repeat_external_callback() -> None:
    from trade_rl.simulation.stateful.execution import StatefulExecutionObservation

    observed: list[StatefulExecutionObservation] = []

    def fail_observer(observation: StatefulExecutionObservation) -> None:
        observed.append(observation)
        raise RuntimeError("injected external observer failure")

    env = PPOTradingEnv(
        _flat_cost_market(),
        feature_indices=(0,),
        start_index=0,
        stop_index=3,
        gross_budget=0.5,
        execution_observer=fail_observer,
    )
    env.reset(seed=29)
    with pytest.raises(RuntimeError, match="injected external observer failure"):
        env.step(2)
    assert len(observed) == 1
    _assert_failed_episode_requires_reset(env)
    assert len(observed) == 1


def test_ppo_invalid_action_preflight_keeps_episode_retryable() -> None:
    env = _residual_env(_flat_cost_market())
    env.reset(seed=31)
    with pytest.raises(ValueError, match="action must be an integer"):
        env.step(3)
    assert env.index == 0
    assert env.minimum_hold_decision_count == 0
    _, _, terminated, truncated, _ = env.step(2)
    assert not terminated and not truncated
    assert env.index == 1
