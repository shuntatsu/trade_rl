"""Type-check a downstream consumer of a non-editable, installed core wheel."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_IMPORTS = """\
from datetime import datetime, UTC
from fractions import Fraction
from pathlib import Path
from typing import Any, assert_type
import numpy as np

from trade_rl.data import MarketDataset
from trade_rl.data.build import MarketDatasetBuilder
from trade_rl.data.contracts import FeatureAlignment, FeatureKind, FeatureSpec, IchimokuPeriods, InstrumentContract, MACDPeriods, MarketBuildConfig
from trade_rl.data.features import calculate_feature_events
from trade_rl.data.source import MarketDataSource, NativeRawMarketSeries, RawMarketSeries
from trade_rl.data.timestamps import utc_timestamp_ns
from trade_rl.data.features.clocked_overlay import ClockedNativeFeatureGroup, ClockedNativeSource, append_clocked_native_feature_groups
from trade_rl.data.native_clock import NativeBarClock
from trade_rl.data.session_calendar import PinnedSessionCalendar, load_pinned_session_calendar
from trade_rl.data.native_resampling import NativeResampledBars, resample_complete_session_bars
from trade_rl.data.build.native_spot import build_native_calendar_month_spot_dataset, build_native_variable_session_spot_dataset, variable_session_spot_source_digest
from trade_rl.evaluation.series import CalendarMonthReturnSeries, SessionElapsedReturnSeries
from trade_rl.evaluation.session_returns import run_session_elapsed_portfolio_replay, session_elapsed_return_payload, load_session_elapsed_return_payload
from trade_rl.evaluation.native_annualization import NativeAnnualization, evaluate_session_elapsed_annualization
from trade_rl.evaluation.native_calendar_returns import native_calendar_month_return_payload, load_native_calendar_month_return_payload
from trade_rl.data.features.indicators.ichimoku_cloud import AlignedVisibleCloud, VisibleCloud, VisibleCloudEvents, align_visible_ichimoku_cloud, visible_ichimoku_cloud, visible_ichimoku_events
from trade_rl.evaluation.replay import (
    SharedCashPortfolioReplayLedgerEvidence, SharedCashPortfolioReplayResult,
    run_shared_portfolio_replay,
)
from trade_rl.evaluation.clocked_native_replay import NativePublicationSlot, ClockedNativeReplayResult, clocked_native_decision_schedule, run_clocked_native_portfolio_replay
from trade_rl.evaluation.replay_exposure import ReplayExposureEvidence, mean_pre_interval_gross_from_ledger, AccountExposureLedger, AccountExposureRow, AccountExposureAudit, audit_account_exposure_from_ledgers
from trade_rl.evaluation.runs.external_provenance import (
    ExternalPackageInput, ExternalSourceProvenance, PackageFilePin, PackageSourcePin,
    verify_external_source_provenance,
)
from trade_rl.risk import PreTradeRisk, PreTradeRiskConfig
from trade_rl.simulation import ExecutionCostConfig, runtime_execution_policy_digest
from trade_rl.simulation.quantities import parse_quantity
from trade_rl.simulation.objectives import CalendarMonthFinancialClockContract, SessionFinancialClockContract, BoundObjectiveClock, ObjectiveContract
from trade_rl.simulation.diagnostics.fill_cash import NativeFillCashObservation
from trade_rl.simulation.training_identity import (
    training_execution_config_payload, training_execution_config_digest,
    training_risk_config_payload, training_risk_config_digest,
)
from trade_rl.strategies.rl.portfolio_env import SharedPortfolioGymEnv
from trade_rl.strategies.rl.portfolio_transform import PortfolioObservationTransform, fit_portfolio_observation_transform
from trade_rl.strategies.portfolio import (
    PortfolioDecisionSnapshot, PortfolioPolicy, PortfolioTargetProposal,
)

class ExternalPolicy:
    def decide_portfolio(self, snapshot: PortfolioDecisionSnapshot) -> PortfolioTargetProposal:
        quantity = assert_type(parse_quantity(snapshot.account.exact_quantities[0]), Fraction)
        return PortfolioTargetProposal((0.0,), hold_current_quantity_symbols=(0,) if quantity else ())

policy: PortfolioPolicy = ExternalPolicy()
"""
_POSITIVE = (
    _IMPORTS
    + """
def consume(source: MarketDataSource, instruments: tuple[InstrumentContract, ...], raw: RawMarketSeries) -> None:
    spec = FeatureSpec("ret", FeatureKind.LOG_RETURN)
    config = MarketBuildConfig(base_timeframe="1h", features=(spec,))
    market = assert_type(MarketDatasetBuilder(config).build(source, instruments), MarketDataset)
    assert raw.funding_available is not None
    events = calculate_feature_events(
        spec, open_price=raw.open, high=raw.high, low=raw.low, close=raw.close,
        volume=raw.volume, funding_rate=raw.funding_rate, funding_available=raw.funding_available,
        row_present=np.ones(raw.close.shape, dtype=np.bool_), active=raw.tradable,
    )
    assert_type(events, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]])
    result = assert_type(run_shared_portfolio_replay(
        market, policy, start_index=0, stop_index=2, execution_cost=ExecutionCostConfig(),
        risk=PreTradeRisk(PreTradeRiskConfig()), capture_ledger_evidence=True,
    ), SharedCashPortfolioReplayResult)
    assert_type(result.ledger_evidence, SharedCashPortfolioReplayLedgerEvidence | None)
    assert_type(run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, settle_terminal_position=True, actor_decision_indices=(0,)), SharedCashPortfolioReplayResult)
    if result.ledger_evidence is not None:
        assert_type(result.ledger_evidence.exposure_evidence, ReplayExposureEvidence | None)
    assert_type(mean_pre_interval_gross_from_ledger(b"", expected_ledger_digest="a"*64, expected_dataset_id="b"*64, expected_execution_policy_digest="c"*64, expected_symbols=("A",), expected_start_index=0, expected_stop_index=2), float)
    account = assert_type(AccountExposureLedger("account", b"", "a"*64, "b"*64), AccountExposureLedger)
    exposure = assert_type(audit_account_exposure_from_ledgers((account,), expected_dataset_id="c"*64, expected_symbols=("A",), expected_start_index=0, expected_stop_index=2), AccountExposureAudit)
    assert_type(exposure.rows, tuple[AccountExposureRow, ...])
    assert_type(exposure.rows[0].gross_exposure, float)
    assert_type(runtime_execution_policy_digest(ExecutionCostConfig(), funding_price_rate_present=False), str)
    assert_type(runtime_execution_policy_digest(ExecutionCostConfig(), funding_price_rate_present=True, native_fixed_linear_carry=True), str)
    assert_type(run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, settle_terminal_position=True, native_fixed_linear_carry=True), SharedCashPortfolioReplayResult)
    assert_type(runtime_execution_policy_digest(ExecutionCostConfig(), funding_price_rate_present=True, native_calendar_month_linear_carry=True), str)
    assert_type(run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, settle_terminal_position=True, native_calendar_month=True, native_calendar_month_linear_carry=True), SharedCashPortfolioReplayResult)
def external_sources(core: PackageSourcePin, research: PackageSourcePin, wheel: Path, package: Path) -> None:
    source = assert_type(ExternalPackageInput(core, wheel, package), ExternalPackageInput)
    other = ExternalPackageInput(research, wheel, package)
    result = assert_type(verify_external_source_provenance(
        source, other, runtime_config={"fee": 0.0},
        expected_core_pin_digest="a"*64, expected_research_pin_digest="b"*64,
        expected_runtime_config_digest="c"*64,
    ), ExternalSourceProvenance)
    assert_type(result.digest, str)
    assert_type(core.files, tuple[PackageFilePin, ...])
def cloud_features(raw: NativeRawMarketSeries, clock: NativeBarClock, contract: InstrumentContract) -> None:
    assert_type(visible_ichimoku_cloud(raw), VisibleCloud)
    events = assert_type(visible_ichimoku_events(raw, clock=clock, contract=contract, tenkan_period=12), VisibleCloudEvents)
    assert_type(events.available_at, np.ndarray[Any, Any])
    aligned = assert_type(align_visible_ichimoku_cloud(raw, clock=clock, contract=contract, base_timestamps=raw.timestamps, base_active=raw.tradable, max_staleness_hours=720.0), AlignedVisibleCloud)
    assert_type(aligned.available, np.ndarray[Any, Any])
    assert_type(aligned.span_a, np.ndarray[Any, Any])
def month(market: MarketDataset, native: ClockedNativeSource, clock: NativeBarClock, closes: np.ndarray[Any, Any]) -> None:
    group = ClockedNativeFeatureGroup(clock, (native,), (FeatureSpec("ret", FeatureKind.LOG_RETURN),))
    assert_type(build_native_calendar_month_spot_dataset(clock=clock, closes=closes, sources=(native,), feature_groups=(group,), as_of=np.datetime64("2024-01-01")), MarketDataset)
    result = assert_type(run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, native_calendar_month=True), SharedCashPortfolioReplayResult)
    if isinstance(result.returns, CalendarMonthReturnSeries):
        assert_type(result.returns.exact_elapsed_years, Fraction)
        payload = native_calendar_month_return_payload(market, result.returns, start_index=0)
        assert_type(load_native_calendar_month_return_payload(market, payload), CalendarMonthReturnSeries)
def session_calendar_file(path: Path, raw: NativeRawMarketSeries, contract: InstrumentContract, clock: NativeBarClock, fine: np.ndarray[Any, Any], ohlcv: np.ndarray[Any, Any]) -> None:
    calendar = assert_type(load_pinned_session_calendar(path, expected_sha256="a"*64, expected_size_bytes=100), PinnedSessionCalendar)
    assert_type(calendar.opens_ns, tuple[int, ...])
    opens, closes = calendar.interval_bounds()
    assert_type(resample_complete_session_bars(calendar=calendar, source_clock=clock, source_closes=fine, source_available_at=fine, source_ohlcv=ohlcv, as_of=np.datetime64("2024-01-01")), NativeResampledBars)
    source = ClockedNativeSource(contract, raw, variable_session_spot_source_digest(raw, contract=contract, session_open_at=opens))
    assert_type(build_native_variable_session_spot_dataset(session_open_at=opens, closes=closes, sources=(source,), feature_specs=(FeatureSpec("ret", FeatureKind.LOG_RETURN),), as_of=np.datetime64("2024-01-01"), session_calendar=calendar), MarketDataset)
def session_spot_build(raw: NativeRawMarketSeries, contract: InstrumentContract, opens: np.ndarray[Any, Any], closes: np.ndarray[Any, Any]) -> None:
    pin = assert_type(variable_session_spot_source_digest(raw, contract=contract, session_open_at=opens), str)
    source = ClockedNativeSource(contract, raw, pin)
    assert_type(build_native_variable_session_spot_dataset(session_open_at=opens, closes=closes, sources=(source,), feature_specs=(FeatureSpec("ret", FeatureKind.LOG_RETURN),), as_of=np.datetime64("2024-01-01")), MarketDataset)
def session_elapsed(market: MarketDataset, boundaries: tuple[int, ...]) -> None:
    result = assert_type(run_session_elapsed_portfolio_replay(market, policy, start_index=0, stop_index=2, expected_boundaries_ns=boundaries, expected_nominal_bar_seconds=3600, initial_capital=1000., execution_cost=ExecutionCostConfig()), SharedCashPortfolioReplayResult)
    if isinstance(result.returns, SessionElapsedReturnSeries):
        assert_type(result.returns.exact_elapsed_years, Fraction)
        assert_type(result.returns.boundaries_ns, tuple[int, ...])
        payload = session_elapsed_return_payload(market, result.returns, start_index=0)
        assert_type(load_session_elapsed_return_payload(market, payload), SessionElapsedReturnSeries)
        assert_type(evaluate_session_elapsed_annualization(result.returns.values, boundaries_ns=result.returns.boundaries_ns), NativeAnnualization)
def session_carry_learning(market: MarketDataset, bound: BoundObjectiveClock, boundaries: tuple[int, ...]) -> None:
    env = assert_type(SharedPortfolioGymEnv(market, start_index=0, stop_index=2, bound=bound, target_abs_weights=(0.25,), execution_cost=ExecutionCostConfig(), risk_config=PreTradeRiskConfig(), native_session_linear_carry=True), SharedPortfolioGymEnv)
    assert_type(env.native_session_linear_carry, bool)
    transform = assert_type(fit_portfolio_observation_transform(env), PortfolioObservationTransform)
    assert_type(transform.native_session_linear_carry, bool)
    assert_type(runtime_execution_policy_digest(ExecutionCostConfig(), funding_price_rate_present=True, native_session_linear_carry=True), str)
    assert_type(run_session_elapsed_portfolio_replay(market, policy, start_index=0, stop_index=2, expected_boundaries_ns=boundaries, expected_nominal_bar_seconds=3600, initial_capital=1000., execution_cost=ExecutionCostConfig(), native_session_linear_carry=True), SharedCashPortfolioReplayResult)
def fixed_carry_learning(market: MarketDataset, bound: BoundObjectiveClock) -> None:
    env = assert_type(SharedPortfolioGymEnv(market, start_index=0, stop_index=2, bound=bound, target_abs_weights=(0.25,), execution_cost=ExecutionCostConfig(), risk_config=PreTradeRiskConfig(), native_fixed_linear_carry=True), SharedPortfolioGymEnv)
    assert_type(env.native_fixed_linear_carry, bool)
    transform = assert_type(fit_portfolio_observation_transform(env), PortfolioObservationTransform)
    assert_type(transform.native_fixed_linear_carry, bool)
def month_carry_learning(market: MarketDataset, bound: BoundObjectiveClock) -> None:
    env = assert_type(SharedPortfolioGymEnv(market, start_index=0, stop_index=2, bound=bound, target_abs_weights=(0.25,), execution_cost=ExecutionCostConfig(), risk_config=PreTradeRiskConfig(), native_calendar_month_linear_carry=True), SharedPortfolioGymEnv)
    assert_type(env.native_calendar_month_linear_carry, bool)
    transform = assert_type(fit_portfolio_observation_transform(env), PortfolioObservationTransform)
    assert_type(transform.native_calendar_month_linear_carry, bool)
def session_learning_clock(objective: ObjectiveContract, boundaries: tuple[int, ...]) -> None:
    clock = assert_type(SessionFinancialClockContract(boundaries_ns=boundaries, nominal_bar_seconds=3600, economic_horizon_seconds=7200, rollout_steps=4, gamma=1.0, gae_lambda=0.95, reward_schema="equity_delta_v1"), SessionFinancialClockContract)
    assert_type(BoundObjectiveClock(objective, clock), BoundObjectiveClock)
    assert_type(clock.decision_interval_seconds, None)
    assert_type(clock.boundaries_ns, tuple[int, ...])
    assert_type(clock.digest, str)
def month_learning_clock(objective: ObjectiveContract) -> None:
    clock = assert_type(CalendarMonthFinancialClockContract(economic_horizon_months=2, economic_horizon_seconds=5184000, rollout_steps=4, gamma=1.0, gae_lambda=0.95, reward_schema="equity_delta_v1"), CalendarMonthFinancialClockContract)
    assert_type(BoundObjectiveClock(objective, clock), BoundObjectiveClock)
    assert_type(clock.decision_interval_seconds, None)
    assert_type(clock.digest, str)
def clock_and_training(market: MarketDataset, native: ClockedNativeSource, clock: NativeBarClock) -> None:
    spec = FeatureSpec("higher", FeatureKind.LOG_RETURN)
    periods = assert_type(IchimokuPeriods(9, 26, 52, 26), IchimokuPeriods)
    cloud = FeatureSpec("cloud", FeatureKind.ICHIMOKU_CLOUD_POSITION, alignment=FeatureAlignment.VISIBLE_DISPLACED_CLOUD, ichimoku_periods=periods)
    assert_type(cloud.ichimoku_periods, IchimokuPeriods | None)
    macd = FeatureSpec("macd", FeatureKind.MACD_HISTOGRAM, macd_periods=MACDPeriods(5, 21, 4))
    assert_type(macd.macd_periods, MACDPeriods | None)
    stochastic = FeatureSpec("stoch", FeatureKind.STOCHASTIC_D, lookback=14, stochastic_smoothing_period=5)
    assert_type(stochastic.stochastic_smoothing_period, int | None)
    adx = FeatureSpec("adx", FeatureKind.ADX_CAUSAL, lookback=14)
    assert_type(adx.requires_complete_native_rows, bool)
    assert_type(ClockedNativeFeatureGroup(clock, (native,), (adx,)), ClockedNativeFeatureGroup)
    assert_type(ClockedNativeFeatureGroup(clock, (native,), (macd, stochastic)), ClockedNativeFeatureGroup)
    assert_type(ClockedNativeFeatureGroup(clock, (native,), (cloud,)), ClockedNativeFeatureGroup)
    group = ClockedNativeFeatureGroup(clock, (native,), (spec,))
    assert_type(append_clocked_native_feature_groups(market, groups=(group,)), MarketDataset)
    assert_type(clocked_native_decision_schedule(market, group, start_index=0, stop_index=2), tuple[NativePublicationSlot, ...])
    scheduled = assert_type(run_clocked_native_portfolio_replay(market, policy, decision_group=group, start_index=0, stop_index=2, initial_capital=1000.0, execution_cost=ExecutionCostConfig()), ClockedNativeReplayResult)
    assert_type(run_clocked_native_portfolio_replay(market, policy, decision_group=group, start_index=0, stop_index=2, initial_capital=1000.0, execution_cost=ExecutionCostConfig(), execution_mode="linear_carry", terminal_reserve_bars=1, continue_pending_orders=True), ClockedNativeReplayResult)
    assert_type(scheduled.replay, SharedCashPortfolioReplayResult)
    assert_type(scheduled.policy_decision_indices, tuple[int, ...])
    assert_type(scheduled.slots, tuple[NativePublicationSlot, ...])
    assert_type(scheduled.slots[0].close_ns, int)
    assert_type(scheduled.slots[0].available_at_ns, int)
    assert_type(scheduled.slots[0].decision_index, int | None)
    assert_type(scheduled.slots[0].decision_time_ns, int | None)
    assert_type(training_execution_config_payload(ExecutionCostConfig()), dict[str, object])
    assert_type(training_execution_config_digest(ExecutionCostConfig()), str)
    assert_type(training_risk_config_payload(PreTradeRiskConfig()), dict[str, object])
    assert_type(training_risk_config_digest(PreTradeRiskConfig()), str)
    assert_type(utc_timestamp_ns(datetime(2024, 1, 1, tzinfo=UTC)), int)
    assert_type(utc_timestamp_ns(np.datetime64("2024-01-01")), int)
    rows: list[NativeFillCashObservation] = []
    assert_type(run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, fill_cash_observer=rows.append), SharedCashPortfolioReplayResult)
    assert_type(rows[0].fills[0].quantity_after, str)
"""
)
_NEGATIVE = (
    _IMPORTS
    + """
class WrongPolicy:
    def decide_portfolio(self, snapshot: PortfolioDecisionSnapshot) -> int:
        return 1

bad_policy: PortfolioPolicy = WrongPolicy()  # expect: assignment
parse_quantity(1.5)  # expect: arg-type
PortfolioTargetProposal(("wrong",))  # expect: arg-type
FeatureSpec("ret", FeatureKind.LOG_RETURN, lookback="wrong")  # expect: arg-type
IchimokuPeriods(tenkan_period="9")  # expect: arg-type
MACDPeriods(slow_period="26")  # expect: arg-type
CalendarMonthFinancialClockContract(economic_horizon_months="2", economic_horizon_seconds=5184000, rollout_steps=4, gamma=1.0, gae_lambda=0.95, reward_schema="equity_delta_v1")  # expect: arg-type
FeatureSpec("macd", FeatureKind.MACD_LINE, macd_periods={"fast_period": 3})  # expect: arg-type
FeatureSpec("stoch", FeatureKind.STOCHASTIC_D, stochastic_smoothing_period="3")  # expect: arg-type
FeatureSpec("cloud", FeatureKind.ICHIMOKU_CLOUD_POSITION, ichimoku_periods={"tenkan_period": 9})  # expect: arg-type
ExecutionCostConfig(fee_rate="wrong")  # expect: arg-type
runtime_execution_policy_digest(ExecutionCostConfig(), funding_price_rate_present="unknown")  # expect: arg-type
runtime_execution_policy_digest(ExecutionCostConfig())  # expect: call-arg
mean_pre_interval_gross_from_ledger("bad", expected_ledger_digest="a"*64, expected_dataset_id="b"*64, expected_execution_policy_digest="c"*64, expected_symbols=("A",), expected_start_index=0, expected_stop_index=2)  # expect: arg-type
AccountExposureLedger("account", "bad", "a"*64, "b"*64)  # expect: arg-type
audit_account_exposure_from_ledgers([], expected_dataset_id="c"*64, expected_symbols=("A",), expected_start_index=0, expected_stop_index=2)  # expect: arg-type
PreTradeRiskConfig(max_gross="wrong")  # expect: arg-type
PackageFilePin("file.py", "bad", "a"*64)  # expect: arg-type
training_execution_config_digest(PreTradeRiskConfig())  # expect: arg-type
training_risk_config_payload(ExecutionCostConfig())  # expect: arg-type
utc_timestamp_ns("2024-01-01")  # expect: arg-type
def bad_clock_group(clock: NativeBarClock, spec: FeatureSpec, market: MarketDataset) -> None:
    ClockedNativeFeatureGroup(clock, ("bad",), (spec,))  # expect: arg-type
    clocked_native_decision_schedule(market, clock, start_index=0, stop_index=2)  # expect: arg-type
    run_clocked_native_portfolio_replay(market, policy, decision_group=ClockedNativeFeatureGroup(clock, (), (spec,)), start_index=0, stop_index=2, initial_capital=1000.0, execution_cost=ExecutionCostConfig(), execution_mode="unknown")  # expect: arg-type
    run_clocked_native_portfolio_replay(market, policy, decision_group=clock, start_index=0, stop_index=2, initial_capital=1000.0, execution_cost=ExecutionCostConfig())  # expect: arg-type
    run_clocked_native_portfolio_replay(market, WrongPolicy(), decision_group=ClockedNativeFeatureGroup(clock, (), (spec,)), start_index=0, stop_index=2, initial_capital=1000.0, execution_cost=ExecutionCostConfig())  # expect: arg-type
    run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, fill_cash_observer=7)  # expect: arg-type
def bad_cloud(raw: RawMarketSeries, native: NativeRawMarketSeries, clock: NativeBarClock, contract: InstrumentContract) -> None:
    visible_ichimoku_events(raw, clock=clock, contract=contract)  # expect: arg-type
    visible_ichimoku_events(native, clock=clock, contract=contract, displacement="bad")  # expect: arg-type
    align_visible_ichimoku_cloud(native, clock=clock, contract=contract, base_timestamps=native.timestamps, base_active=native.tradable)  # expect: call-arg
    align_visible_ichimoku_cloud(native, clock=clock, contract=contract, base_timestamps=native.timestamps, base_active=native.tradable, max_staleness_hours="bad")  # expect: arg-type
def bad_external(pin: PackageSourcePin, path: Path, source: ExternalPackageInput) -> None:
    ExternalPackageInput(pin, "bad", path)  # expect: arg-type
    verify_external_source_provenance(source, source, runtime_config={}, expected_core_pin_digest="a"*64, expected_research_pin_digest="b"*64)  # expect: call-arg
def bad_calendar_file(path: Path, clock: NativeBarClock, fine: np.ndarray[Any, Any]) -> None:
    load_pinned_session_calendar(path, expected_sha256="a"*64, expected_size_bytes="100")  # expect: arg-type
    resample_complete_session_bars(calendar={}, source_clock=clock, source_closes=fine, source_available_at=fine, source_ohlcv=fine, as_of=np.datetime64("2024-01-01"))  # expect: arg-type
def bad_session_build(raw: NativeRawMarketSeries, contract: InstrumentContract, opens: np.ndarray[Any, Any], closes: np.ndarray[Any, Any]) -> None:
    variable_session_spot_source_digest(raw, contract=contract, session_open_at=[])  # expect: arg-type
    build_native_variable_session_spot_dataset(session_open_at=opens, closes=closes, sources=[], feature_specs=(FeatureSpec("ret", FeatureKind.LOG_RETURN),), as_of=np.datetime64("2024-01-01"))  # expect: arg-type
def bad_session(market: MarketDataset) -> None:
    SessionFinancialClockContract(boundaries_ns=[0,1,2], nominal_bar_seconds=1, economic_horizon_seconds=2, rollout_steps=4, gamma=1.0, gae_lambda=0.95, reward_schema="equity_delta_v1")  # expect: arg-type
    run_session_elapsed_portfolio_replay(market, policy, start_index=0, stop_index=2, expected_boundaries_ns=[0,1,2], expected_nominal_bar_seconds=3600, initial_capital=1000., execution_cost=ExecutionCostConfig())  # expect: arg-type
    evaluate_session_elapsed_annualization((0.01,), boundaries_ns=("0","1"))  # expect: arg-type
def bad_fixed_carry_learning(market: MarketDataset, bound: BoundObjectiveClock) -> None:
    SharedPortfolioGymEnv(market, start_index=0, stop_index=2, bound=bound, target_abs_weights=(0.25,), execution_cost=ExecutionCostConfig(), risk_config=PreTradeRiskConfig(), native_fixed_linear_carry="yes")  # expect: arg-type
    SharedPortfolioGymEnv(market, start_index=0, stop_index=2, bound=bound, target_abs_weights=(0.25,), execution_cost=ExecutionCostConfig(), risk_config=PreTradeRiskConfig(), native_calendar_month_linear_carry="yes")  # expect: arg-type
    SharedPortfolioGymEnv(market, start_index=0, stop_index=2, bound=bound, target_abs_weights=(0.25,), execution_cost=ExecutionCostConfig(), risk_config=PreTradeRiskConfig(), native_session_linear_carry="yes")  # expect: arg-type
def bad_replay(market: MarketDataset) -> None:
    run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, native_calendar_month="yes")  # expect: arg-type
    run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, native_fixed_linear_carry="yes")  # expect: arg-type
    run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, native_calendar_month_linear_carry="yes")  # expect: arg-type
    run_shared_portfolio_replay(market, policy, start_index=0, stop_index=2, native_session_linear_carry="yes")  # expect: arg-type
    run_shared_portfolio_replay(market, WrongPolicy(), start_index=0, stop_index=2)  # expect: arg-type
"""
)


def verify_installed_typing(target_python: Path) -> None:
    target_python = target_python.absolute()
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"MYPYPATH", "PYTHONPATH", "MYPY_CACHE_DIR"}
    }
    with tempfile.TemporaryDirectory(prefix="trade-rl-downstream-") as temporary:
        root = Path(temporary)
        subprocess.run(
            [
                str(target_python),
                "-I",
                "-c",
                "import sys, trade_rl; from pathlib import Path; "
                "p = Path(trade_rl.__file__).resolve(); "
                "assert p.is_relative_to(Path(sys.prefix).resolve()); "
                "assert p.with_name('py.typed').read_bytes() == b''",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        (root / "mypy.ini").write_text("[mypy]\n", encoding="utf-8")
        for filename, source in (
            ("positive.py", _POSITIVE),
            ("negative.py", _NEGATIVE),
        ):
            (root / filename).write_text(source, encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "mypy",
                    "--strict",
                    "--config-file",
                    str(root / "mypy.ini"),
                    "--python-executable",
                    str(target_python),
                    "--no-incremental",
                    "--no-pretty",
                    "--no-error-summary",
                    "--show-error-codes",
                    "--no-color-output",
                    filename,
                ],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
            )
            expected = [
                (line, match.group(1))
                for line, value in enumerate(source.splitlines(), start=1)
                if (match := re.search(r"# expect: ([a-z-]+)$", value))
            ]
            observed = re.findall(
                rf"^{filename}:(\d+): error: .* \[([a-z-]+)\]$",
                result.stdout,
                re.MULTILINE,
            )
            error_lines = [
                line for line in result.stdout.splitlines() if ": error:" in line
            ]
            if (
                result.returncode != (1 if expected else 0)
                or sorted((int(line), code) for line, code in observed)
                != sorted(expected)
                or len(error_lines) != len(expected)
                or result.stderr
            ):
                raise RuntimeError(
                    f"{filename}: unexpected downstream type-check result "
                    f"(expected {expected}, exit {result.returncode}):\n"
                    f"{result.stdout}{result.stderr}"
                )
            print(
                f"{filename}: downstream typing verified ({len(expected)} expected errors)"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target_python", type=Path)
    verify_installed_typing(parser.parse_args().target_python)
