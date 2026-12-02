"""Lean per-symbol strategy replay on the canonical execution ledger."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Literal

import numpy as np

from trade_rl.data.market import MarketDataset, _require_available_marks_at_row
from trade_rl.data.market_order_rules import MarketOrderProfile
from trade_rl.evaluation.evidence import ExecutionDiagnostics
from trade_rl.evaluation.native_calendar_returns import (
    calendar_month_returns_for_replay,
)
from trade_rl.evaluation.replay_exposure import (
    EXPOSURE_LEDGER_SCHEMA,
    PreIntervalMarkEvidence,
    ReplayExposureEvidence,
)
from trade_rl.evaluation.series import (
    ReturnKind,
    ReturnSeries,
    SessionElapsedReturnSeries,
)
from trade_rl.risk import PreTradeRisk
from trade_rl.risk.pretrade import (
    RiskConstrainedTarget,
    should_rebind_strategy_proposal,
)
from trade_rl.simulation import (
    BookState,
    EconomicTerminationReason,
    ExecutionCostConfig,
    ExecutionResult,
    MarketExecutor,
)
from trade_rl.simulation.accounting import target_quantity_from_weight
from trade_rl.simulation.diagnostics.fill_cash import NativeFillCashObservation
from trade_rl.simulation.diagnostics.funding import FundingBoundaryEvidence
from trade_rl.simulation.liquidity import SymbolCapacityEvidence
from trade_rl.simulation.margin import FixedMarginSchedule
from trade_rl.simulation.native_transition import (
    PendingContinuationStatus,
    _validate_pending_continuation_config,
    execute_native_target_transition,
    validate_risk_execution_compatibility,
)
from trade_rl.simulation.orders.model import OrderEvent
from trade_rl.simulation.stateful.execution import StatefulExecutionObservation
from trade_rl.simulation.stateful.portfolio_session import (
    SharedPortfolioSession,
    resolve_agent_stop_index,
)
from trade_rl.strategies.interface import SingleSymbolStrategy, StrategyObservation
from trade_rl.strategies.portfolio import (
    PortfolioPolicy,
    PortfolioTargetProposal,
)
from trade_rl.strategies.portfolio_observation import (
    build_portfolio_decision_snapshot,
)
from trade_rl.strategies.position_duration import (
    constrain_intent_for_minimum_hold,
    next_position_age_bars,
)
from trade_rl.strategies.position_intent import (
    PositionIntent,
    target_weight_for_intent,
)
from trade_rl.strategies.rl.intent import PPO_OBSERVATION_SCHEMA_V3


@dataclass(frozen=True, slots=True)
class ReplayDecision:
    index: int
    intent: PositionIntent
    changed_intent: bool
    target_weight: float
    effective_intent: PositionIntent = PositionIntent.FLAT
    minimum_hold_suppressed: bool = False
    minimum_hold_unlocked: bool = False
    position_age_bars: int = 0
    position_age_bars_after: int = 0
    position_quantity_before: float = 0.0
    position_quantity_after: float = 0.0
    risk_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SingleSymbolReplayResult:
    book: BookState
    returns: ReturnSeries
    diagnostics: ExecutionDiagnostics
    decisions: tuple[ReplayDecision, ...]
    active_order_remainders: tuple[tuple[str, float], ...] = ()
    terminal_order_reasons: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class SharedCashReplayDecision:
    """One simultaneous multi-symbol decision before shared execution."""

    index: int
    intents: tuple[PositionIntent, ...]
    changed_intents: tuple[bool, ...]
    proposal_weights: tuple[float, ...]
    target_weights: tuple[float, ...]
    risk_reasons: tuple[str, ...]
    effective_intents: tuple[PositionIntent, ...] = ()
    minimum_hold_suppressed: tuple[bool, ...] = ()
    minimum_hold_unlocked: tuple[bool, ...] = ()
    position_age_bars_before: tuple[int, ...] = ()
    position_age_bars_after: tuple[int, ...] = ()
    position_quantity_before: tuple[float, ...] = ()
    position_quantity_after: tuple[float, ...] = ()

    def to_mapping(self) -> dict[str, object]:
        return {
            "changed_intents": self.changed_intents,
            "effective_intents": tuple(
                intent.value for intent in self.effective_intents
            ),
            "index": self.index,
            "intents": tuple(intent.value for intent in self.intents),
            "minimum_hold_suppressed": self.minimum_hold_suppressed,
            "minimum_hold_unlocked": self.minimum_hold_unlocked,
            "position_age_bars_after": self.position_age_bars_after,
            "position_age_bars_before": self.position_age_bars_before,
            "position_quantity_after": self.position_quantity_after,
            "position_quantity_before": self.position_quantity_before,
            "proposal_weights": self.proposal_weights,
            "risk_reasons": self.risk_reasons,
            "target_weights": self.target_weights,
        }


@dataclass(frozen=True, slots=True)
class SharedCashLedgerIntervalEvidence:
    """Observer-only evidence for one completed shared-cash execution interval."""

    start_index: int
    next_index: int
    exact_quantities_before: tuple[str, ...]
    exact_quantities_after: tuple[str, ...]
    cash_before: float
    cash_after: float
    portfolio_value_before: float
    portfolio_value_after: float
    total_cost_before: float
    total_cost_after: float
    funding_pnl_before: float
    funding_pnl_after: float
    borrow_cost_before: float
    borrow_cost_after: float
    turnover_total_before: float
    turnover_total_after: float
    max_drawdown_before: float
    max_drawdown_after: float
    interval_cost: float
    interval_funding: float
    interval_borrow_cost: float
    interval_dividend: float
    interval_cash_interest: float
    interval_net_return: float
    termination_reason: str | None
    order_events: tuple[OrderEvent, ...]
    capacity_events: tuple[SymbolCapacityEvidence, ...]
    funding_events: tuple[FundingBoundaryEvidence, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "borrow_cost_after": self.borrow_cost_after,
            "borrow_cost_before": self.borrow_cost_before,
            "cash_after": self.cash_after,
            "cash_before": self.cash_before,
            "capacity_events": tuple(asdict(event) for event in self.capacity_events),
            "exact_quantities_after": self.exact_quantities_after,
            "exact_quantities_before": self.exact_quantities_before,
            "funding_events": tuple(
                event.to_mapping() for event in self.funding_events
            ),
            "funding_pnl_after": self.funding_pnl_after,
            "funding_pnl_before": self.funding_pnl_before,
            "interval_borrow_cost": self.interval_borrow_cost,
            "interval_cash_interest": self.interval_cash_interest,
            "interval_cost": self.interval_cost,
            "interval_dividend": self.interval_dividend,
            "interval_funding": self.interval_funding,
            "interval_net_return": self.interval_net_return,
            "max_drawdown_after": self.max_drawdown_after,
            "max_drawdown_before": self.max_drawdown_before,
            "next_index": self.next_index,
            "order_events": tuple(
                event.canonical_payload() for event in self.order_events
            ),
            "portfolio_value_after": self.portfolio_value_after,
            "portfolio_value_before": self.portfolio_value_before,
            "start_index": self.start_index,
            "termination_reason": self.termination_reason,
            "total_cost_after": self.total_cost_after,
            "total_cost_before": self.total_cost_before,
            "turnover_total_after": self.turnover_total_after,
            "turnover_total_before": self.turnover_total_before,
        }


@dataclass(frozen=True, slots=True)
class SharedCashReplayLedgerEvidence:
    """Canonical observer trace for one shared-cash replay."""

    dataset_id: str
    execution_policy_digest: str
    start_index: int
    stop_index: int
    intervals: tuple[SharedCashLedgerIntervalEvidence, ...]
    terminal_exact_quantities: tuple[str, ...]
    final_cash: float
    final_portfolio_value: float
    final_total_cost: float
    final_funding_pnl: float
    final_borrow_cost: float
    final_turnover_total: float
    final_max_drawdown: float
    termination_reason: str | None
    active_order_remainders: tuple[tuple[str, float], ...]
    terminal_order_reasons: tuple[tuple[str, str], ...]
    decisions: tuple[SharedCashReplayDecision, ...] = ()
    schema_version: str = "shared_cash_replay_ledger_v1"

    def to_mapping(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "active_order_remainders": self.active_order_remainders,
            "dataset_id": self.dataset_id,
            "execution_policy_digest": self.execution_policy_digest,
            "final_borrow_cost": self.final_borrow_cost,
            "final_cash": self.final_cash,
            "final_funding_pnl": self.final_funding_pnl,
            "final_max_drawdown": self.final_max_drawdown,
            "final_portfolio_value": self.final_portfolio_value,
            "final_total_cost": self.final_total_cost,
            "final_turnover_total": self.final_turnover_total,
            "intervals": tuple(interval.to_mapping() for interval in self.intervals),
            "schema_version": self.schema_version,
            "start_index": self.start_index,
            "stop_index": self.stop_index,
            "terminal_exact_quantities": self.terminal_exact_quantities,
            "terminal_order_reasons": self.terminal_order_reasons,
            "termination_reason": self.termination_reason,
        }
        if self.schema_version == "shared_cash_replay_ledger_v2":
            payload["decisions"] = tuple(
                decision.to_mapping() for decision in self.decisions
            )
        return payload


@dataclass(frozen=True, slots=True)
class SharedCashReplayResult:
    """One shared-account multi-symbol replay result."""

    book: BookState
    returns: ReturnSeries
    diagnostics: ExecutionDiagnostics
    decisions: tuple[SharedCashReplayDecision, ...]
    ledger_evidence: SharedCashReplayLedgerEvidence | None = None


@dataclass(frozen=True, slots=True)
class SharedCashPortfolioReplayDecision:
    """One full-vector portfolio proposal and its native risk result."""

    index: int
    proposal_weights: tuple[float, ...]
    target_weights: tuple[float, ...]
    risk_reasons: tuple[str, ...]
    requested_hold_symbols: tuple[int, ...]
    effective_hold_symbols: tuple[int, ...]

    @property
    def pending_continuation_status(self) -> PendingContinuationStatus | None:
        # V1/V2 readers use dataclass field closure, not just to_mapping().
        return None

    def to_mapping(self) -> dict[str, object]:
        return {
            "effective_hold_symbols": self.effective_hold_symbols,
            "index": self.index,
            "proposal_weights": self.proposal_weights,
            "requested_hold_symbols": self.requested_hold_symbols,
            "risk_reasons": self.risk_reasons,
            "target_weights": self.target_weights,
        }


@dataclass(frozen=True, slots=True)
class SparsePortfolioContinuationDecision(SharedCashPortfolioReplayDecision):
    """A v3 non-actor row; leave the v1/v2 decision field closure intact."""

    continuation_status: PendingContinuationStatus

    def __post_init__(self) -> None:
        status: object = self.continuation_status
        if type(status) is not str or status not in (
            "continued",
            "risk_fallback",
            "hold",
        ):
            raise ValueError("invalid pending continuation status")

    @property
    def pending_continuation_status(self) -> PendingContinuationStatus:
        return self.continuation_status

    def to_mapping(self) -> dict[str, object]:
        payload = SharedCashPortfolioReplayDecision.to_mapping(self)
        payload["pending_continuation_status"] = self.continuation_status
        return payload


@dataclass(frozen=True, slots=True)
class SharedCashPortfolioReplayLedgerEvidence:
    """Shared native execution evidence with explicit numeric portfolio actions."""

    intervals: SharedCashReplayLedgerEvidence
    decisions: tuple[SharedCashPortfolioReplayDecision, ...]
    exposure_evidence: ReplayExposureEvidence | None = None

    def _common_mapping(self) -> dict[str, object]:
        payload = self.intervals.to_mapping()
        payload.pop("decisions", None)
        payload["schema_version"] = "shared_cash_portfolio_replay_ledger_v1"
        payload["portfolio_decisions"] = tuple(
            decision.to_mapping() for decision in self.decisions
        )
        if self.exposure_evidence is not None:
            payload["schema_version"] = EXPOSURE_LEDGER_SCHEMA
            payload["pre_interval_exposure"] = self.exposure_evidence.to_mapping()
        return payload

    def to_mapping(self) -> dict[str, object]:
        if any(d.pending_continuation_status is not None for d in self.decisions):
            raise ValueError(
                "pending continuation evidence requires sparse actor ledger"
            )
        return self._common_mapping()


@dataclass(frozen=True, slots=True, kw_only=True)
class SparsePortfolioReplayLedgerEvidence(SharedCashPortfolioReplayLedgerEvidence):
    """V3 schedule/continuation evidence, separate from the closed v1/v2 DTO."""

    scheduled_actor_indices: tuple[int, ...]

    def to_mapping(self) -> dict[str, object]:
        if self.exposure_evidence is not None:
            raise ValueError("sparse actor ledger does not admit exposure evidence")
        planned = self.scheduled_actor_indices
        if (
            type(planned) is not tuple
            or any(type(idx) is not int for idx in planned)
            or tuple(sorted(set(planned))) != planned
        ):
            raise ValueError("invalid sparse actor ledger schedule")
        planned_set = frozenset(planned)
        actual = tuple(
            d.index for d in self.decisions if d.pending_continuation_status is None
        )
        if actual != tuple(
            d.index for d in self.decisions if d.index in planned_set
        ) or any(
            d.pending_continuation_status
            not in (None, "continued", "risk_fallback", "hold")
            for d in self.decisions
        ):
            raise ValueError("sparse actor ledger decisions differ from schedule")
        payload = self._common_mapping()
        payload["schema_version"] = "shared_cash_portfolio_replay_ledger_v3"
        payload["scheduled_actor_indices"] = planned
        payload["actor_decision_indices"] = actual
        return payload


@dataclass(frozen=True, slots=True)
class NativeReplayAdvance:
    """Observed post-execution frontier, before fallible replay diagnostics.

    This is not a completed replay, a persisted checkpoint, or evidence that
    an unobserved internal transition committed. Negative equity is retained.
    """

    native_advances: int
    next_index: int
    portfolio_value: float
    max_drawdown: float


@dataclass(frozen=True, slots=True)
class SharedCashPortfolioReplayResult:
    """One-bar portfolio-policy replay on the shared native execution loop."""

    book: BookState
    returns: ReturnSeries
    diagnostics: ExecutionDiagnostics
    decisions: tuple[SharedCashPortfolioReplayDecision, ...]
    ledger_evidence: SharedCashPortfolioReplayLedgerEvidence | None = None


class ScriptedReplayAction(Enum):
    """Explicit shared-replay action that is not a directional intent."""

    HOLD_QUANTITY = "hold_quantity"


@dataclass(frozen=True, slots=True)
class _ScriptedReplayStrategy:
    actions: tuple[PositionIntent | ScriptedReplayAction | None, ...]
    start_index: int
    minimum_hold_bars: int = 0

    def action_at(self, index: int) -> PositionIntent | ScriptedReplayAction | None:
        offset = index - self.start_index
        if not 0 <= offset < len(self.actions):
            raise RuntimeError("scripted replay advanced outside its validated actions")
        return self.actions[offset]

    def decide(self, observation: StrategyObservation) -> PositionIntent:
        del observation
        raise RuntimeError("scripted replay actions must bypass strategy decisions")


class _ExecutedEntryPrices:
    """Track actual average fill prices for currently open signed positions."""

    def __init__(self, n_symbols: int) -> None:
        self._quantities = np.zeros(n_symbols, dtype=np.float64)
        self._average_prices = np.zeros(n_symbols, dtype=np.float64)

    def ingest(
        self,
        events: Sequence[OrderEvent],
        quantities: np.ndarray,
        *,
        terminated: bool = False,
        settled: np.ndarray | None = None,
    ) -> None:
        for event in events:
            filled = float(event.filled_quantity)
            if filled == 0.0:
                continue
            price = event.execution_price
            if price is None:
                raise RuntimeError("filled order event is missing its execution price")
            symbol_index = event.symbol_index
            if not 0 <= symbol_index < self._quantities.size:
                raise RuntimeError("fill event references an unknown symbol")
            previous = float(self._quantities[symbol_index])
            following = previous + filled
            previous_average = float(self._average_prices[symbol_index])
            if following == 0.0:
                self._average_prices[symbol_index] = 0.0
                following = 0.0
            elif previous == 0.0 or (previous > 0.0) != (following > 0.0):
                self._average_prices[symbol_index] = float(price)
            elif (previous > 0.0) == (filled > 0.0):
                self._average_prices[symbol_index] = (
                    abs(previous) * previous_average + abs(filled) * float(price)
                ) / abs(following)
            self._quantities[symbol_index] = following

        actual = np.asarray(quantities, dtype=np.float64)
        if actual.shape != self._quantities.shape:
            raise RuntimeError("execution fill events diverged from book quantities")
        if settled is not None:
            # a position on an asset that is inactive at the processing bar is settled by
            # the book itself (no fill event); the tracker follows only that exact case
            mask = np.asarray(settled, dtype=np.bool_)
            if mask.shape != self._quantities.shape:
                raise RuntimeError("settlement mask does not match the fill tracker")
            closed = mask & (actual == 0.0)
            self._quantities[closed] = 0.0
            self._average_prices[closed] = 0.0
        if not np.allclose(actual, self._quantities, rtol=1e-9, atol=1e-12):
            if terminated:
                self._quantities = actual.copy()
                self._average_prices.fill(0.0)
                return
            raise RuntimeError("execution fill events diverged from book quantities")
        self._quantities = actual.copy()
        self._average_prices[actual == 0.0] = 0.0

    def apply_split(self, split_factor: np.ndarray) -> None:
        factors = np.asarray(split_factor, dtype=np.float64)
        if factors.shape != self._quantities.shape or not np.isfinite(factors).all():
            raise RuntimeError("split factors do not match the fill tracker roster")
        if np.any(factors <= 0.0):
            raise RuntimeError("split factors must be positive")
        self._quantities *= factors
        self._average_prices /= factors

    def mark_gross_return(
        self,
        symbol_index: int,
        *,
        quantity: float,
        mark_price: float,
    ) -> float | None:
        tracked_quantity = float(self._quantities[symbol_index])
        if quantity == 0.0:
            if tracked_quantity != 0.0:
                raise RuntimeError("flat book quantity diverged from fill tracker")
            return None
        if not math.isclose(quantity, tracked_quantity, rel_tol=1e-9, abs_tol=0.0):
            raise RuntimeError("book quantity diverged from execution fill tracker")
        entry_price = float(self._average_prices[symbol_index])
        if entry_price <= 0.0:
            raise RuntimeError("open position is missing its executed entry price")
        direction = 1.0 if quantity > 0.0 else -1.0
        return direction * (mark_price - entry_price) / entry_price


def _desired_quantity_from_weight(
    book: BookState,
    target_weight: float,
    *,
    symbol_index: int,
) -> float:
    multipliers = book.contract_multipliers
    if multipliers is None:
        raise RuntimeError("book contract multipliers are unavailable")
    return target_quantity_from_weight(
        target_weight,
        equity=float(book.portfolio_value),
        price=float(book.mark_prices[symbol_index]),
        contract_multiplier=float(multipliers[symbol_index]),
    )


def _weight_for_desired_quantity(
    book: BookState,
    desired_quantity: float,
    *,
    symbol_index: int,
) -> float:
    if book.portfolio_value <= 0.0:
        return 0.0
    multipliers = np.asarray(book.contract_multipliers, dtype=np.float64)
    return float(
        desired_quantity
        * book.mark_prices[symbol_index]
        * multipliers[symbol_index]
        / book.portfolio_value
    )


def _cached_same_intent_target_weight(
    book: BookState,
    desired_quantity: float,
    *,
    symbol_index: int,
    current_quantity: float,
    position_age_bars: int,
    minimum_hold_bars: int,
    minimum_hold_locked: bool,
) -> float | None:
    if minimum_hold_locked or (
        current_quantity != 0.0 and position_age_bars < minimum_hold_bars
    ):
        return None
    return _weight_for_desired_quantity(
        book,
        desired_quantity,
        symbol_index=symbol_index,
    )


def _validate_risk_execution_compatibility(
    risk: PreTradeRisk,
    executor: MarketExecutor,
) -> None:
    validate_risk_execution_compatibility(risk, executor)


def _protective_exit_pending(strategy: SingleSymbolStrategy) -> bool:
    pending = getattr(strategy, "protective_exit_pending", False)
    if not isinstance(pending, bool):
        raise TypeError("protective_exit_pending must be boolean when provided")
    return pending


def _observation(
    dataset: MarketDataset,
    *,
    index: int,
    symbol_index: int,
    book: BookState,
    current_intent: PositionIntent,
    intent_gross_budget: float | None,
    same_intent_target_weight: float | None = None,
    position_age_bars: int = 0,
    gross_position_return: float | None = None,
) -> StrategyObservation:
    return StrategyObservation(
        index=index,
        timestamp=dataset.timestamps[index],
        symbol=dataset.symbols[symbol_index],
        features=dataset.features[index, symbol_index],
        feature_available=dataset.feature_available[index, symbol_index],
        feature_staleness=dataset.resolved_array("feature_staleness")[
            index, symbol_index
        ],
        global_features=dataset.global_features[index],
        global_feature_available=dataset.resolved_array("global_feature_available")[
            index
        ],
        current_intent=current_intent,
        current_weight=float(book.weights[symbol_index]),
        current_position_quantity=float(book.quantities[symbol_index]),
        intent_gross_budget=intent_gross_budget,
        same_intent_target_weight=same_intent_target_weight,
        position_age_bars=position_age_bars,
        gross_position_return=gross_position_return,
    )


def run_single_symbol_replay(
    dataset: MarketDataset,
    strategy: SingleSymbolStrategy,
    *,
    symbol_index: int = 0,
    start_index: int,
    stop_index: int,
    gross_budget: float,
    initial_capital: float = 100_000.0,
    execution_cost: ExecutionCostConfig | None = None,
    risk: PreTradeRisk | None = None,
    minimum_hold_bars: int | None = None,
    settle_terminal_position: bool = False,
) -> SingleSymbolReplayResult:
    """Replay one selected symbol while every other symbol remains flat.

    ``stop_index`` is exclusive. The full source dataset and canonical executor
    remain intact, but observation, desired quantity, and target exposure are
    restricted to ``symbol_index``. This allows the same frozen strategy to be
    evaluated independently on every symbol without inventing sliced datasets.
    """

    if dataset.native_calendar_month:
        raise ValueError("calendar month execution requires explicit portfolio replay")
    if (
        isinstance(symbol_index, bool)
        or not isinstance(symbol_index, int)
        or not 0 <= symbol_index < dataset.n_symbols
    ):
        raise ValueError("symbol_index must identify an existing dataset symbol")
    if (
        isinstance(start_index, bool)
        or not isinstance(start_index, int)
        or isinstance(stop_index, bool)
        or not isinstance(stop_index, int)
        or not 0 <= start_index < stop_index < dataset.n_bars
    ):
        raise ValueError("replay range must satisfy 0 <= start < stop < n_bars")
    if not math.isfinite(initial_capital) or initial_capital <= 0.0:
        raise ValueError("initial_capital must be finite and positive")
    if not isinstance(settle_terminal_position, bool):
        raise ValueError("settle_terminal_position must be boolean")
    resolved_minimum_hold_bars = (
        getattr(strategy, "minimum_hold_bars", 0)
        if minimum_hold_bars is None
        else minimum_hold_bars
    )
    if (
        isinstance(resolved_minimum_hold_bars, bool)
        or not isinstance(resolved_minimum_hold_bars, int)
        or resolved_minimum_hold_bars < 0
    ):
        raise ValueError("minimum_hold_bars must be a non-negative integer")
    strategy_observation_schema = getattr(strategy, "observation_schema", None)
    if (
        resolved_minimum_hold_bars > 0
        and strategy_observation_schema is not None
        and strategy_observation_schema != PPO_OBSERVATION_SCHEMA_V3
    ):
        raise ValueError("PPO minimum hold requires the age-aware observation")
    target_weight_for_intent(PositionIntent.LONG, gross_budget=gross_budget)

    _require_available_marks_at_row(
        dataset,
        row_index=start_index,
        selected_symbol_indices=(symbol_index,),
    )
    initial_prices = dataset.resolved_array("mark_price")[start_index]
    book = BookState.zero(
        dataset.n_symbols,
        initial_capital,
        initial_prices,
        contract_multipliers=dataset.contract_multipliers,
    )
    executed_entry_prices = _ExecutedEntryPrices(dataset.n_symbols)
    latest_execution_observation: StatefulExecutionObservation | None = None

    def observe_execution(observation: StatefulExecutionObservation) -> None:
        nonlocal latest_execution_observation
        latest_execution_observation = observation

    resolved_execution_cost = execution_cost or ExecutionCostConfig.zero()
    agent_stop_index = resolve_agent_stop_index(
        start_index=start_index,
        stop_index=stop_index,
        execution_cost=resolved_execution_cost,
        settle_terminal_position=settle_terminal_position,
    )
    executor = MarketExecutor(
        dataset,
        resolved_execution_cost,
        execution_observer=observe_execution,
    )
    risk_controller = risk or PreTradeRisk.default_for_execution(
        max_leverage=executor.cost.max_leverage,
        allow_leverage=executor.initial_margin_policy is not None,
    )
    _validate_risk_execution_compatibility(risk_controller, executor)
    current_intent = PositionIntent.FLAT
    position_age_bars = 0
    minimum_hold_locked = False
    desired_quantity = 0.0
    decisions: list[ReplayDecision] = []
    returns: list[float] = []
    index = start_index

    while index < agent_stop_index:
        _require_available_marks_at_row(
            dataset,
            row_index=index,
            selected_symbol_indices=(symbol_index,),
            held_quantities=book.quantities,
        )
        quantity_before = float(book.quantities[symbol_index])
        position_age_before = position_age_bars
        observation = _observation(
            dataset,
            index=index,
            symbol_index=symbol_index,
            book=book,
            current_intent=current_intent,
            intent_gross_budget=gross_budget,
            same_intent_target_weight=_cached_same_intent_target_weight(
                book,
                desired_quantity,
                symbol_index=symbol_index,
                current_quantity=quantity_before,
                position_age_bars=position_age_before,
                minimum_hold_bars=resolved_minimum_hold_bars,
                minimum_hold_locked=minimum_hold_locked,
            ),
            position_age_bars=position_age_bars,
            gross_position_return=executed_entry_prices.mark_gross_return(
                symbol_index,
                quantity=quantity_before,
                mark_price=float(book.mark_prices[symbol_index]),
            ),
        )
        requested_intent = strategy.decide(observation)
        if not isinstance(requested_intent, PositionIntent):
            raise TypeError("strategy.decide must return PositionIntent")
        hold_decision = constrain_intent_for_minimum_hold(
            requested_intent,
            current_quantity=quantity_before,
            position_age_bars=position_age_bars,
            minimum_hold_bars=resolved_minimum_hold_bars,
            allow_protective_exit=_protective_exit_pending(strategy),
        )
        minimum_hold_unlocked = minimum_hold_locked and not hold_decision.suppressed
        intent = hold_decision.effective_intent
        changed_intent = intent is not current_intent
        if hold_decision.target_quantity_override is not None:
            desired_quantity = hold_decision.target_quantity_override
        elif changed_intent or minimum_hold_unlocked:
            proposal_weight = target_weight_for_intent(
                intent,
                gross_budget=gross_budget,
            )
            desired_quantity = _desired_quantity_from_weight(
                book,
                proposal_weight,
                symbol_index=symbol_index,
            )
        proposal_weight = _weight_for_desired_quantity(
            book,
            desired_quantity,
            symbol_index=symbol_index,
        )
        proposal_weights = np.zeros(dataset.n_symbols, dtype=np.float64)
        proposal_weights[symbol_index] = proposal_weight
        constrained = risk_controller.constrain(
            proposal_weights,
            current=book.weights,
            drawdown=book.max_drawdown,
        )
        target_weight = float(constrained.weights[symbol_index])
        if should_rebind_strategy_proposal(constrained):
            desired_quantity = _desired_quantity_from_weight(
                book,
                target_weight,
                symbol_index=symbol_index,
            )
        _require_available_marks_at_row(
            dataset,
            row_index=index + 1,
            selected_symbol_indices=(symbol_index,),
            held_quantities=book.quantities,
        )
        execution = executor.execute_interval(
            book,
            constrained.weights,
            start_index=index,
            bars=1,
        )
        if execution.next_index <= index:
            raise RuntimeError("execution did not advance replay index")
        if latest_execution_observation is None:
            raise RuntimeError("execution observer did not emit interval fills")
        split_factors = dataset.resolved_array("split_factor")[execution.next_index]
        desired_quantity *= float(split_factors[symbol_index])
        executed_entry_prices.apply_split(split_factors)
        executed_entry_prices.ingest(
            latest_execution_observation.order_events,
            execution.book.quantities,
            terminated=execution.termination_reason is not None,
        )
        book = execution.book
        position_age_bars = next_position_age_bars(
            position_age_bars,
            previous_quantity=quantity_before,
            filled_quantity=float(book.quantities[symbol_index]),
        )
        decisions.append(
            ReplayDecision(
                index=index,
                intent=requested_intent,
                changed_intent=changed_intent,
                target_weight=target_weight,
                effective_intent=intent,
                minimum_hold_suppressed=hold_decision.suppressed,
                minimum_hold_unlocked=minimum_hold_unlocked,
                position_age_bars=position_age_before,
                position_age_bars_after=position_age_bars,
                position_quantity_before=quantity_before,
                position_quantity_after=float(book.quantities[symbol_index]),
                risk_reasons=tuple(constrained.reasons),
            )
        )
        returns.append(execution.interval_net_return)
        current_intent = intent
        minimum_hold_locked = (
            hold_decision.suppressed and float(book.quantities[symbol_index]) != 0.0
        )
        index = execution.next_index
        if book.termination_reason is not None:
            break

    if (
        settle_terminal_position
        and book.termination_reason is None
        and index >= agent_stop_index
    ):
        current_intent = PositionIntent.FLAT
        desired_quantity = 0.0
        while index < stop_index and book.termination_reason is None:
            _require_available_marks_at_row(
                dataset,
                row_index=index,
                selected_symbol_indices=(symbol_index,),
                held_quantities=book.quantities,
            )
            quantity_before = float(book.quantities[symbol_index])
            flat_target = np.zeros(dataset.n_symbols, dtype=np.float64)
            constrained = risk_controller.constrain(
                flat_target,
                current=book.weights,
                drawdown=book.max_drawdown,
            )
            _require_available_marks_at_row(
                dataset,
                row_index=index + 1,
                selected_symbol_indices=(symbol_index,),
                held_quantities=book.quantities,
            )
            execution = executor.execute_interval(
                book,
                constrained.weights,
                start_index=index,
                bars=1,
            )
            if execution.next_index <= index:
                raise RuntimeError("terminal settlement did not advance replay")
            if latest_execution_observation is None:
                raise RuntimeError("execution observer did not emit interval fills")
            executed_entry_prices.apply_split(
                dataset.resolved_array("split_factor")[execution.next_index]
            )
            executed_entry_prices.ingest(
                latest_execution_observation.order_events,
                execution.book.quantities,
                terminated=execution.termination_reason is not None,
            )
            book = execution.book
            position_age_bars = next_position_age_bars(
                position_age_bars,
                previous_quantity=quantity_before,
                filled_quantity=float(book.quantities[symbol_index]),
            )
            returns.append(execution.interval_net_return)
            index = execution.next_index

    termination_reasons: tuple[str, ...] = ()
    reason = book.termination_reason
    if reason is not None:
        reason_value = (
            reason.value if isinstance(reason, EconomicTerminationReason) else reason
        )
        termination_reasons = (reason_value,)
    diagnostics = ExecutionDiagnostics(
        turnover_total=book.turnover_total,
        total_cost=book.total_cost,
        funding_pnl=book.funding_pnl,
        borrow_cost=book.borrow_cost,
        n_trades=book.n_trades,
        rebalance_events=book.rebalance_events,
        termination_reasons=termination_reasons,
    )
    return SingleSymbolReplayResult(
        book=book.clone(),
        returns=ReturnSeries(
            values=tuple(returns),
            kind=ReturnKind.BASE_BAR,
            periods_per_year=dataset.periods_per_year,
        ),
        diagnostics=diagnostics,
        decisions=tuple(decisions),
        active_order_remainders=(
            ()
            if latest_execution_observation is None
            else latest_execution_observation.active_order_remainders
        ),
        terminal_order_reasons=(
            ()
            if latest_execution_observation is None
            else latest_execution_observation.terminal_order_reasons
        ),
    )


def _run_shared_cash_replay_core(
    dataset: MarketDataset,
    strategies: Sequence[SingleSymbolStrategy] | None,
    *,
    start_index: int,
    stop_index: int,
    gross_budget: float | None,
    initial_capital: float = 100_000.0,
    execution_cost: ExecutionCostConfig | None = None,
    risk: PreTradeRisk | None = None,
    market_order_profile: MarketOrderProfile | None = None,
    margin_schedule: FixedMarginSchedule | None = None,
    minimum_hold_bars: int | Sequence[int] | None = None,
    settle_terminal_position: bool = False,
    capture_ledger_evidence: bool = False,
    _portfolio_policy: PortfolioPolicy | None = None,
    _actor_decision_indices: tuple[int, ...] | None = None,
    _exposure_rows: list[PreIntervalMarkEvidence] | None = None,
    terminal_reserve_bars: int | None = None,
    insolvency_valuation: Literal["floor_zero", "retain_debt"] = "floor_zero",
    hold_unchanged_risk_target: bool = False,
    strict_spot_cash: bool = False,
    native_calendar_month: bool = False,
    native_fixed_linear_carry: bool = False,
    native_calendar_month_linear_carry: bool = False,
    native_session_linear_carry: bool = False,
    native_variable_session_spot: bool = False,
    on_native_advance: Callable[[NativeReplayAdvance], None] | None = None,
    fill_cash_observer: Callable[[NativeFillCashObservation], None] | None = None,
) -> tuple[SharedCashReplayResult, tuple[SharedCashPortfolioReplayDecision, ...]]:
    """Replay all symbols against one shared cash, risk and execution book.

    Every strategy observes the same pre-execution book snapshot for a decision
    bar. The complete proposal vector is then constrained once and executed once,
    so no symbol can consume cash or risk budget before another symbol decides.
    ``strategies`` must contain one distinct instance per dataset symbol to avoid
    hidden mutable strategy state leaking across symbols.
    """

    portfolio_mode = _portfolio_policy is not None
    if type(native_fixed_linear_carry) is not bool or (
        native_fixed_linear_carry
        and (not portfolio_mode or not settle_terminal_position)
    ):
        raise ValueError(
            "native fixed linear carry requires explicit settled portfolio replay"
        )
    if type(native_calendar_month_linear_carry) is not bool or (
        native_calendar_month_linear_carry
        and (
            not portfolio_mode
            or not settle_terminal_position
            or not native_calendar_month
            or _actor_decision_indices is not None
        )
    ):
        raise ValueError(
            "native calendar month linear carry requires explicit settled portfolio replay without a sparse schedule"
        )
    if type(native_session_linear_carry) is not bool or (
        native_session_linear_carry
        and (
            not portfolio_mode
            or not settle_terminal_position
            or _actor_decision_indices is not None
        )
    ):
        raise ValueError(
            "native session linear carry requires explicit settled portfolio replay without a sparse schedule"
        )
    if type(native_variable_session_spot) is not bool or (
        native_variable_session_spot
        and (
            not portfolio_mode
            or not settle_terminal_position
            or _actor_decision_indices is not None
            or strict_spot_cash is not True
        )
    ):
        raise ValueError(
            "variable session Spot requires explicit settled strict Spot portfolio replay without a sparse schedule"
        )
    if (
        type(native_calendar_month) is not bool
        or native_calendar_month != dataset.native_calendar_month
        or (native_calendar_month and not portfolio_mode)
    ):
        raise ValueError(
            "calendar month execution requires explicit matching portfolio replay opt-in"
        )
    if fill_cash_observer is not None and (
        not portfolio_mode or not callable(fill_cash_observer)
    ):
        raise ValueError("fill_cash_observer requires portfolio replay and a callable")
    if type(strict_spot_cash) is not bool or (strict_spot_cash and not portfolio_mode):
        raise ValueError(
            "strict_spot_cash requires portfolio replay and a boolean mode"
        )
    if portfolio_mode:
        if strategies is not None or gross_budget is not None:
            raise ValueError(
                "portfolio replay cannot receive symbol strategies or a gross budget"
            )
        if not callable(getattr(_portfolio_policy, "decide_portfolio", None)):
            raise TypeError("portfolio policy must define decide_portfolio")
        strategy_tuple: tuple[SingleSymbolStrategy, ...] = ()
    else:
        if strategies is None or gross_budget is None:
            raise ValueError(
                "shared-cash replay requires strategies and a gross budget"
            )
        strategy_tuple = tuple(strategies)
        if len(strategy_tuple) != dataset.n_symbols:
            raise ValueError(
                "shared-cash replay requires one strategy per dataset symbol"
            )
        if len({id(strategy) for strategy in strategy_tuple}) != len(strategy_tuple):
            raise ValueError(
                "shared-cash replay requires a distinct strategy instance per symbol"
            )
    if (
        isinstance(start_index, bool)
        or not isinstance(start_index, int)
        or isinstance(stop_index, bool)
        or not isinstance(stop_index, int)
        or not 0 <= start_index < stop_index < dataset.n_bars
    ):
        raise ValueError("replay range must satisfy 0 <= start < stop < n_bars")
    start_index = int(start_index)
    stop_index = int(stop_index)
    if not math.isfinite(initial_capital) or initial_capital <= 0.0:
        raise ValueError("initial_capital must be finite and positive")
    if not isinstance(settle_terminal_position, bool):
        raise ValueError("settle_terminal_position must be boolean")
    if portfolio_mode:
        if minimum_hold_bars is not None:
            raise ValueError("portfolio replay does not accept per-symbol minimum hold")
        hold_bars_by_symbol = (0,) * dataset.n_symbols
    elif minimum_hold_bars is None:
        hold_bars_by_symbol = tuple(
            getattr(strategy, "minimum_hold_bars", 0) for strategy in strategy_tuple
        )
    elif isinstance(minimum_hold_bars, bool):
        raise ValueError("minimum_hold_bars must be a non-negative integer")
    elif isinstance(minimum_hold_bars, int):
        hold_bars_by_symbol = (minimum_hold_bars,) * dataset.n_symbols
    elif isinstance(minimum_hold_bars, Sequence):
        if isinstance(minimum_hold_bars, (str, bytes)):
            raise ValueError("minimum_hold_bars must contain non-negative integers")
        hold_bars_by_symbol = tuple(minimum_hold_bars)
        if len(hold_bars_by_symbol) != dataset.n_symbols:
            raise ValueError("minimum_hold_bars must match the dataset symbol roster")
    else:
        raise ValueError("minimum_hold_bars must be an integer or one value per symbol")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in hold_bars_by_symbol
    ):
        raise ValueError("minimum_hold_bars must contain non-negative integers")
    if not portfolio_mode:
        for strategy, hold_bars in zip(
            strategy_tuple, hold_bars_by_symbol, strict=True
        ):
            observation_schema = getattr(strategy, "observation_schema", None)
            if (
                hold_bars > 0
                and observation_schema is not None
                and observation_schema != PPO_OBSERVATION_SCHEMA_V3
            ):
                raise ValueError("PPO minimum hold requires the age-aware observation")
    if not portfolio_mode:
        assert gross_budget is not None
        target_weight_for_intent(PositionIntent.LONG, gross_budget=gross_budget)
        resolved_gross_budget = gross_budget
    else:
        resolved_gross_budget = 0.0

    resolved_execution_cost = execution_cost or ExecutionCostConfig.zero()
    agent_stop_index = resolve_agent_stop_index(
        start_index=start_index,
        stop_index=stop_index,
        execution_cost=resolved_execution_cost,
        settle_terminal_position=settle_terminal_position,
        terminal_reserve_bars=terminal_reserve_bars,
    )
    sparse_actor_indices: frozenset[int] | None = None
    if _actor_decision_indices is not None:
        if not portfolio_mode or not settle_terminal_position:
            raise ValueError(
                "sparse actor schedule requires portfolio terminal settlement"
            )
        if (
            type(_actor_decision_indices) is not tuple
            or any(
                type(idx) is not int or not start_index <= idx < agent_stop_index
                for idx in _actor_decision_indices
            )
            or tuple(sorted(set(_actor_decision_indices))) != _actor_decision_indices
        ):
            raise ValueError(
                "actor decision indices must be unique increasing native integers in the actor window"
            )
        _validate_pending_continuation_config(resolved_execution_cost)
        sparse_actor_indices = frozenset(_actor_decision_indices)
    roster_symbol_indices = tuple(range(dataset.n_symbols))
    _require_available_marks_at_row(
        dataset,
        row_index=start_index,
        selected_symbol_indices=roster_symbol_indices,
    )
    executed_entry_prices = _ExecutedEntryPrices(dataset.n_symbols)
    execution_observation: StatefulExecutionObservation | None = None
    execution_observation_count = 0

    def retain_latest_execution_observation(
        observation: StatefulExecutionObservation,
    ) -> None:
        nonlocal execution_observation, execution_observation_count
        execution_observation = observation
        execution_observation_count += 1

    portfolio_session: SharedPortfolioSession | None = None
    executor: MarketExecutor | None = None
    if portfolio_mode:
        portfolio_session = SharedPortfolioSession(
            dataset,
            start_index=start_index,
            stop_index=stop_index,
            initial_capital=initial_capital,
            execution_cost=execution_cost,
            risk=risk,
            market_order_profile=market_order_profile,
            margin_schedule=margin_schedule,
            settle_terminal_position=settle_terminal_position,
            terminal_reserve_bars=terminal_reserve_bars,
            insolvency_valuation=insolvency_valuation,
            hold_unchanged_risk_target=hold_unchanged_risk_target,
            strict_spot_cash=strict_spot_cash,
            native_calendar_month=native_calendar_month,
            native_fixed_linear_carry=native_fixed_linear_carry,
            native_calendar_month_linear_carry=native_calendar_month_linear_carry,
            native_session_linear_carry=native_session_linear_carry,
            native_variable_session_spot=native_variable_session_spot,
            execution_observer=retain_latest_execution_observation,
            fill_cash_observer=fill_cash_observer,
        )
        if portfolio_session.agent_stop_index != agent_stop_index:
            raise RuntimeError("portfolio session agent stop differs from replay")
        book = portfolio_session.book
        risk_controller = portfolio_session.risk_controller
        execution_policy_digest = portfolio_session.execution_policy_digest
    else:
        initial_prices = dataset.resolved_array("mark_price")[start_index]
        book = BookState.zero(
            dataset.n_symbols,
            initial_capital,
            initial_prices,
            contract_multipliers=dataset.contract_multipliers,
        )
        executor = MarketExecutor(
            dataset,
            resolved_execution_cost,
            market_order_profile=market_order_profile,
            margin_schedule=margin_schedule,
            execution_observer=retain_latest_execution_observation,
        )
        risk_controller = risk or PreTradeRisk.default_for_execution(
            max_leverage=executor.cost.max_leverage,
            allow_leverage=executor.initial_margin_policy is not None,
        )
        _validate_risk_execution_compatibility(risk_controller, executor)
        execution_policy_digest = executor.execution_policy_digest
    current_intents = [PositionIntent.FLAT for _ in range(dataset.n_symbols)]
    position_age_bars = [0 for _ in range(dataset.n_symbols)]
    minimum_hold_locked = [False for _ in range(dataset.n_symbols)]
    exact_hold_active = [False for _ in range(dataset.n_symbols)]
    desired_quantities = np.zeros(dataset.n_symbols, dtype=np.float64)
    decisions: list[SharedCashReplayDecision] = []
    returns: list[float] = []
    ledger_intervals: list[SharedCashLedgerIntervalEvidence] = []
    active_order_remainders: tuple[tuple[str, float], ...] = ()
    terminal_order_reasons: tuple[tuple[str, str], ...] = ()
    portfolio_decisions: list[SharedCashPortfolioReplayDecision] = []
    index = start_index

    def execute_and_record(
        proposal_weights: np.ndarray,
        *,
        interval_index: int,
        hold_current_quantity_symbols: tuple[int, ...] = (),
        emergency_flatten_mask: np.ndarray | None = None,
        no_new_intent: bool = False,
    ) -> tuple[
        RiskConstrainedTarget,
        ExecutionResult,
        tuple[int, ...],
        PendingContinuationStatus | None,
    ]:
        nonlocal active_order_remainders, book, terminal_order_reasons
        _require_available_marks_at_row(
            dataset,
            row_index=interval_index + 1,
            selected_symbol_indices=roster_symbol_indices,
            held_quantities=book.quantities,
        )
        observations_before = execution_observation_count
        exact_quantities_before = tuple(str(value) for value in book.exact_quantities)
        cash_before = float(book.cash)
        portfolio_value_before = float(book.portfolio_value)
        total_cost_before = float(book.total_cost)
        funding_pnl_before = float(book.funding_pnl)
        borrow_cost_before = float(book.borrow_cost)
        turnover_total_before = float(book.turnover_total)
        max_drawdown_before = float(book.max_drawdown)
        exposure_row = None
        if _exposure_rows is not None:
            multipliers = book.contract_multipliers
            if multipliers is None:
                raise RuntimeError(
                    "native exposure evidence requires contract multipliers"
                )
            exposure_row = PreIntervalMarkEvidence(
                start_index=interval_index,
                timestamp_ns=int(
                    dataset.timestamps[interval_index]
                    .astype("datetime64[ns]")
                    .astype(np.int64)
                ),
                mark_prices=tuple(float(value) for value in book.mark_prices),
                contract_multipliers=tuple(float(value) for value in multipliers),
            )
        continuation_status: PendingContinuationStatus | None = None
        if portfolio_session is not None:
            if interval_index != portfolio_session.current_index:
                raise RuntimeError("portfolio session index differs from replay")
            if no_new_intent:
                if emergency_flatten_mask is not None or hold_current_quantity_symbols:
                    raise RuntimeError(
                        "pending continuation cannot be a target or terminal transition"
                    )
                risk_target, execution, effective_holds, continuation_status = (
                    portfolio_session.advance_without_new_intent()
                )
            elif emergency_flatten_mask is None:
                risk_target, execution, effective_holds = portfolio_session.advance(
                    proposal_weights,
                    hold_current_quantity_symbols=hold_current_quantity_symbols,
                )
            else:
                risk_target, execution, effective_holds = (
                    portfolio_session.settle_next_interval()
                )
        else:
            assert executor is not None
            if no_new_intent:
                raise RuntimeError("pending continuation requires a portfolio session")
            risk_target, execution, effective_holds = execute_native_target_transition(
                executor,
                book,
                risk_controller,
                proposal_weights,
                start_index=interval_index,
                hold_current_quantity_symbols=hold_current_quantity_symbols,
                emergency_flatten_mask=emergency_flatten_mask,
            )
        if execution.next_index <= interval_index:
            raise RuntimeError("execution did not advance replay index")
        if (
            execution_observation_count != observations_before + 1
            or execution_observation is None
        ):
            raise RuntimeError("execution observer did not emit exactly one interval")
        stateful_evidence = execution_observation
        if stateful_evidence.next_index != execution.next_index:
            raise RuntimeError("execution observer index differs from replay result")
        # The native advance returned and its observer identity is consistent.
        # Report that fact before diagnostics, ledger construction, or the
        # final ReturnSeries can fail. No mutable account is exposed.
        if on_native_advance is not None:
            on_native_advance(
                NativeReplayAdvance(
                    native_advances=execution.next_index - start_index,
                    next_index=execution.next_index,
                    portfolio_value=float(execution.book.portfolio_value),
                    max_drawdown=float(execution.book.max_drawdown),
                )
            )
        split_factors = dataset.resolved_array("split_factor")[execution.next_index]
        desired_quantities[:] *= split_factors
        executed_entry_prices.apply_split(split_factors)
        executed_entry_prices.ingest(
            stateful_evidence.order_events,
            execution.book.quantities,
            terminated=execution.termination_reason is not None,
            settled=~dataset.resolved_array("asset_active")[execution.next_index],
        )
        if capture_ledger_evidence:
            if execution_observation_count != len(ledger_intervals) + 1:
                raise RuntimeError(
                    "execution observer did not emit exactly one interval"
                )
            ledger_intervals.append(
                SharedCashLedgerIntervalEvidence(
                    start_index=interval_index,
                    next_index=execution.next_index,
                    exact_quantities_before=exact_quantities_before,
                    exact_quantities_after=tuple(
                        str(value) for value in execution.book.exact_quantities
                    ),
                    cash_before=cash_before,
                    cash_after=float(execution.book.cash),
                    portfolio_value_before=portfolio_value_before,
                    portfolio_value_after=float(execution.book.portfolio_value),
                    total_cost_before=total_cost_before,
                    total_cost_after=float(execution.book.total_cost),
                    funding_pnl_before=funding_pnl_before,
                    funding_pnl_after=float(execution.book.funding_pnl),
                    borrow_cost_before=borrow_cost_before,
                    borrow_cost_after=float(execution.book.borrow_cost),
                    turnover_total_before=turnover_total_before,
                    turnover_total_after=float(execution.book.turnover_total),
                    max_drawdown_before=max_drawdown_before,
                    max_drawdown_after=float(execution.book.max_drawdown),
                    interval_cost=float(execution.interval_cost),
                    interval_funding=float(execution.interval_funding),
                    interval_borrow_cost=float(execution.interval_borrow_cost),
                    interval_dividend=float(execution.interval_dividend),
                    interval_cash_interest=float(execution.interval_cash_interest),
                    interval_net_return=float(execution.interval_net_return),
                    termination_reason=execution.termination_reason,
                    order_events=stateful_evidence.order_events,
                    capacity_events=stateful_evidence.capacity_evidence,
                    funding_events=stateful_evidence.funding_evidence,
                )
            )
            active_order_remainders = stateful_evidence.active_order_remainders
            terminal_order_reasons = stateful_evidence.terminal_order_reasons
        if _exposure_rows is not None:
            assert exposure_row is not None
            _exposure_rows.append(exposure_row)
        book = execution.book
        returns.append(execution.interval_net_return)
        return risk_target, execution, effective_holds, continuation_status

    while index < agent_stop_index:
        _require_available_marks_at_row(
            dataset,
            row_index=index,
            selected_symbol_indices=roster_symbol_indices,
            held_quantities=book.quantities,
        )
        if portfolio_mode:
            assert _portfolio_policy is not None
            assert portfolio_session is not None
            decision_index = index
            quantities_before = tuple(float(value) for value in book.quantities)
            if sparse_actor_indices is not None and index not in sparse_actor_indices:
                constrained, execution, effective_holds, continuation_status = (
                    execute_and_record(
                        book.weights,
                        interval_index=decision_index,
                        no_new_intent=True,
                    )
                )
                assert continuation_status is not None
                assert constrained.proposal_weights is not None
                recorded_proposal = tuple(
                    float(value) for value in constrained.proposal_weights
                )
                requested_holds = (
                    () if continuation_status == "continued" else roster_symbol_indices
                )
            else:
                snapshot = build_portfolio_decision_snapshot(
                    dataset,
                    index=index,
                    agent_stop_index=agent_stop_index,
                    book=portfolio_session.book,
                    active_orders=portfolio_session.active_orders,
                    risk_config=risk_controller.config,
                )
                proposal = _portfolio_policy.decide_portfolio(snapshot)
                if not isinstance(proposal, PortfolioTargetProposal):
                    raise TypeError(
                        "portfolio policy must return a PortfolioTargetProposal"
                    )
                # Reconstruct the DTO so even an instance modified through low-level
                # means is checked before the shared executor can mutate its book.
                proposal = PortfolioTargetProposal(
                    target_weights=proposal.target_weights,
                    hold_current_quantity_symbols=(
                        proposal.hold_current_quantity_symbols
                    ),
                )
                if len(proposal.target_weights) != dataset.n_symbols:
                    raise ValueError(
                        "portfolio target vector must match dataset symbols"
                    )
                if any(
                    symbol_index >= dataset.n_symbols
                    for symbol_index in proposal.hold_current_quantity_symbols
                ):
                    raise ValueError(
                        "portfolio HOLD symbols must be in the symbol roster"
                    )
                if any(
                    proposal.target_weights[symbol_index]
                    != snapshot.account.weights[symbol_index]
                    for symbol_index in proposal.hold_current_quantity_symbols
                ):
                    raise ValueError(
                        "portfolio HOLD target must equal current book weight"
                    )

                constrained, execution, effective_holds, continuation_status = (
                    execute_and_record(
                        np.asarray(proposal.target_weights, dtype=np.float64),
                        interval_index=decision_index,
                        hold_current_quantity_symbols=proposal.hold_current_quantity_symbols,
                    )
                )
                recorded_proposal = proposal.target_weights
                requested_holds = proposal.hold_current_quantity_symbols
            target_weights = tuple(float(value) for value in constrained.weights)
            if continuation_status is None:
                portfolio_decisions.append(
                    SharedCashPortfolioReplayDecision(
                        index=decision_index,
                        proposal_weights=recorded_proposal,
                        target_weights=target_weights,
                        risk_reasons=constrained.reasons,
                        requested_hold_symbols=requested_holds,
                        effective_hold_symbols=effective_holds,
                    )
                )
            else:
                portfolio_decisions.append(
                    SparsePortfolioContinuationDecision(
                        index=decision_index,
                        proposal_weights=recorded_proposal,
                        target_weights=target_weights,
                        risk_reasons=constrained.reasons,
                        requested_hold_symbols=requested_holds,
                        effective_hold_symbols=effective_holds,
                        continuation_status=continuation_status,
                    )
                )
            for symbol_index in range(dataset.n_symbols):
                position_age_bars[symbol_index] = next_position_age_bars(
                    position_age_bars[symbol_index],
                    previous_quantity=quantities_before[symbol_index],
                    filled_quantity=float(book.quantities[symbol_index]),
                )
            index = execution.next_index
            if book.termination_reason is not None:
                break
            continue

        intents: list[PositionIntent] = []
        effective_intents: list[PositionIntent] = []
        changed_intents: list[bool] = []
        suppressed: list[bool] = []
        unlocked: list[bool] = []
        ages_before = tuple(position_age_bars)
        quantities_before = tuple(float(value) for value in book.quantities)
        for symbol_index, strategy in enumerate(strategy_tuple):
            scripted_strategy = (
                strategy if isinstance(strategy, _ScriptedReplayStrategy) else None
            )
            action = (
                scripted_strategy.action_at(index)
                if scripted_strategy is not None
                else None
            )
            observation = _observation(
                dataset,
                index=index,
                symbol_index=symbol_index,
                book=book,
                current_intent=current_intents[symbol_index],
                intent_gross_budget=resolved_gross_budget,
                same_intent_target_weight=_cached_same_intent_target_weight(
                    book,
                    float(desired_quantities[symbol_index]),
                    symbol_index=symbol_index,
                    current_quantity=quantities_before[symbol_index],
                    position_age_bars=position_age_bars[symbol_index],
                    minimum_hold_bars=hold_bars_by_symbol[symbol_index],
                    minimum_hold_locked=minimum_hold_locked[symbol_index],
                ),
                position_age_bars=position_age_bars[symbol_index],
                gross_position_return=executed_entry_prices.mark_gross_return(
                    symbol_index,
                    quantity=quantities_before[symbol_index],
                    mark_price=float(book.mark_prices[symbol_index]),
                ),
            )
            if scripted_strategy is not None and action is None:
                requested_intent = current_intents[symbol_index]
                effective_intent = current_intents[symbol_index]
                changed_intent = False
                minimum_hold_suppressed = False
                minimum_hold_unlocked = False
            else:
                if (
                    scripted_strategy is not None
                    and action is ScriptedReplayAction.HOLD_QUANTITY
                ):
                    exact_quantity = book.exact_quantities[symbol_index]
                    requested_intent = (
                        PositionIntent.LONG
                        if exact_quantity > 0
                        else (
                            PositionIntent.SHORT
                            if exact_quantity < 0
                            else PositionIntent.FLAT
                        )
                    )
                    exact_hold_active[symbol_index] = True
                    desired_quantities[symbol_index] = float(
                        book.quantities[symbol_index]
                    )
                elif scripted_strategy is not None:
                    if not isinstance(action, PositionIntent):
                        raise RuntimeError("validated scripted action changed type")
                    requested_intent = action
                    exact_hold_active[symbol_index] = False
                else:
                    requested_intent = strategy.decide(observation)
                    if not isinstance(requested_intent, PositionIntent):
                        raise TypeError("strategy.decide must return PositionIntent")
                hold_decision = constrain_intent_for_minimum_hold(
                    requested_intent,
                    current_quantity=quantities_before[symbol_index],
                    position_age_bars=position_age_bars[symbol_index],
                    minimum_hold_bars=hold_bars_by_symbol[symbol_index],
                    allow_protective_exit=_protective_exit_pending(strategy),
                )
                effective_intent = hold_decision.effective_intent
                changed_intent = effective_intent is not current_intents[symbol_index]
                minimum_hold_suppressed = hold_decision.suppressed
                minimum_hold_unlocked = (
                    minimum_hold_locked[symbol_index] and not hold_decision.suppressed
                )
                if hold_decision.target_quantity_override is not None:
                    desired_quantities[symbol_index] = (
                        hold_decision.target_quantity_override
                    )
                elif changed_intent or minimum_hold_unlocked:
                    proposal_weight = target_weight_for_intent(
                        effective_intent,
                        gross_budget=resolved_gross_budget,
                    )
                    desired_quantities[symbol_index] = _desired_quantity_from_weight(
                        book,
                        proposal_weight,
                        symbol_index=symbol_index,
                    )
            intents.append(requested_intent)
            effective_intents.append(effective_intent)
            changed_intents.append(changed_intent)
            suppressed.append(minimum_hold_suppressed)
            unlocked.append(minimum_hold_unlocked)

        proposal_weights = np.asarray(
            [
                (
                    float(book.weights[symbol_index])
                    if exact_hold_active[symbol_index]
                    else _weight_for_desired_quantity(
                        book,
                        desired_quantities[symbol_index],
                        symbol_index=symbol_index,
                    )
                )
                for symbol_index in range(dataset.n_symbols)
            ],
            dtype=np.float64,
        )
        exact_hold_symbols = tuple(
            symbol_index
            for symbol_index, hold_active in enumerate(exact_hold_active)
            if hold_active
        )
        decision_index = index
        pre_execution_book = book
        constrained, execution, effective_hold_symbols, _ = execute_and_record(
            proposal_weights,
            interval_index=decision_index,
            hold_current_quantity_symbols=exact_hold_symbols,
        )
        split_factors = dataset.resolved_array("split_factor")[execution.next_index]
        if should_rebind_strategy_proposal(constrained):
            desired_quantities[:] = np.asarray(
                [
                    _desired_quantity_from_weight(
                        pre_execution_book,
                        float(constrained.weights[symbol_index]),
                        symbol_index=symbol_index,
                    )
                    for symbol_index in range(dataset.n_symbols)
                ],
                dtype=np.float64,
            )
            desired_quantities[:] *= split_factors
        effective_hold_set = set(effective_hold_symbols)
        for symbol_index, hold_active in enumerate(exact_hold_active):
            if not hold_active or symbol_index in effective_hold_set:
                continue
            exact_hold_active[symbol_index] = False
            desired_quantities[symbol_index] = _desired_quantity_from_weight(
                pre_execution_book,
                float(constrained.weights[symbol_index]),
                symbol_index=symbol_index,
            ) * float(split_factors[symbol_index])
        for symbol_index in range(dataset.n_symbols):
            position_age_bars[symbol_index] = next_position_age_bars(
                position_age_bars[symbol_index],
                previous_quantity=quantities_before[symbol_index],
                filled_quantity=float(book.quantities[symbol_index]),
            )
            minimum_hold_locked[symbol_index] = (
                suppressed[symbol_index] and float(book.quantities[symbol_index]) != 0.0
            )
        decisions.append(
            SharedCashReplayDecision(
                index=decision_index,
                intents=tuple(intents),
                changed_intents=tuple(changed_intents),
                proposal_weights=tuple(float(value) for value in proposal_weights),
                target_weights=tuple(float(value) for value in constrained.weights),
                risk_reasons=constrained.reasons,
                effective_intents=tuple(effective_intents),
                minimum_hold_suppressed=tuple(suppressed),
                minimum_hold_unlocked=tuple(unlocked),
                position_age_bars_before=ages_before,
                position_age_bars_after=tuple(position_age_bars),
                position_quantity_before=quantities_before,
                position_quantity_after=tuple(
                    float(value) for value in book.quantities
                ),
            )
        )
        current_intents = effective_intents
        index = execution.next_index
        if book.termination_reason is not None:
            break

    if (
        settle_terminal_position
        and book.termination_reason is None
        and index >= agent_stop_index
    ):
        flat_proposal = np.zeros(dataset.n_symbols, dtype=np.float64)
        while index < stop_index and book.termination_reason is None:
            _require_available_marks_at_row(
                dataset,
                row_index=index,
                selected_symbol_indices=roster_symbol_indices,
                held_quantities=book.quantities,
            )
            quantities_before = tuple(float(value) for value in book.quantities)
            emergency_flatten_mask = np.zeros(dataset.n_symbols, dtype=np.bool_)
            emergency_flatten_mask[list(roster_symbol_indices)] = (
                book.quantities[list(roster_symbol_indices)] != 0.0
            )
            _, execution, _, _ = execute_and_record(
                flat_proposal,
                interval_index=index,
                emergency_flatten_mask=emergency_flatten_mask,
            )
            for symbol_index in range(dataset.n_symbols):
                position_age_bars[symbol_index] = next_position_age_bars(
                    position_age_bars[symbol_index],
                    previous_quantity=quantities_before[symbol_index],
                    filled_quantity=float(book.quantities[symbol_index]),
                )
            index = execution.next_index

    termination_reasons: tuple[str, ...] = ()
    reason = book.termination_reason
    if reason is not None:
        reason_value = (
            reason.value if isinstance(reason, EconomicTerminationReason) else reason
        )
        termination_reasons = (reason_value,)
    diagnostics = ExecutionDiagnostics(
        turnover_total=book.turnover_total,
        total_cost=book.total_cost,
        funding_pnl=book.funding_pnl,
        borrow_cost=book.borrow_cost,
        n_trades=book.n_trades,
        rebalance_events=book.rebalance_events,
        termination_reasons=termination_reasons,
    )
    ledger_evidence = None
    if capture_ledger_evidence:
        if not ledger_intervals:
            raise RuntimeError("captured replay produced no execution interval")
        terminal_reason = (
            None
            if book.termination_reason is None
            else (
                book.termination_reason.value
                if isinstance(book.termination_reason, EconomicTerminationReason)
                else str(book.termination_reason)
            )
        )
        ledger_evidence = SharedCashReplayLedgerEvidence(
            dataset_id=dataset.dataset_id,
            execution_policy_digest=execution_policy_digest,
            start_index=start_index,
            stop_index=stop_index,
            intervals=tuple(ledger_intervals),
            terminal_exact_quantities=tuple(
                str(value) for value in book.exact_quantities
            ),
            final_cash=float(book.cash),
            final_portfolio_value=float(book.portfolio_value),
            final_total_cost=float(book.total_cost),
            final_funding_pnl=float(book.funding_pnl),
            final_borrow_cost=float(book.borrow_cost),
            final_turnover_total=float(book.turnover_total),
            final_max_drawdown=float(book.max_drawdown),
            termination_reason=terminal_reason,
            active_order_remainders=active_order_remainders,
            terminal_order_reasons=terminal_order_reasons,
            decisions=tuple(decisions),
            schema_version=(
                "shared_cash_replay_ledger_v2"
                if settle_terminal_position or any(hold_bars_by_symbol)
                else "shared_cash_replay_ledger_v1"
            ),
        )
    return (
        SharedCashReplayResult(
            book=book.clone(),
            returns=(
                calendar_month_returns_for_replay(
                    dataset, tuple(returns), start_index=start_index
                )
                if native_calendar_month
                else SessionElapsedReturnSeries.from_boundaries(
                    tuple(returns),
                    boundaries_ns=tuple(
                        int(x)
                        for x in dataset.timestamps[
                            start_index : start_index + len(returns) + 1
                        ]
                        .astype("datetime64[ns]")
                        .view(np.int64)
                    ),
                )
                if native_session_linear_carry or native_variable_session_spot
                else ReturnSeries(
                    values=tuple(returns),
                    kind=ReturnKind.BASE_BAR,
                    periods_per_year=dataset.periods_per_year,
                )
            ),
            diagnostics=diagnostics,
            decisions=tuple(decisions),
            ledger_evidence=ledger_evidence,
        ),
        tuple(portfolio_decisions),
    )


def run_shared_cash_replay(
    dataset: MarketDataset,
    strategies: Sequence[SingleSymbolStrategy],
    *,
    start_index: int,
    stop_index: int,
    gross_budget: float,
    initial_capital: float = 100_000.0,
    execution_cost: ExecutionCostConfig | None = None,
    risk: PreTradeRisk | None = None,
    market_order_profile: MarketOrderProfile | None = None,
    margin_schedule: FixedMarginSchedule | None = None,
    minimum_hold_bars: int | Sequence[int] | None = None,
    settle_terminal_position: bool = False,
    capture_ledger_evidence: bool = False,
) -> SharedCashReplayResult:
    """Replay per-symbol intents through the established shared-cash loop."""

    result, _ = _run_shared_cash_replay_core(
        dataset,
        strategies,
        start_index=start_index,
        stop_index=stop_index,
        gross_budget=gross_budget,
        initial_capital=initial_capital,
        execution_cost=execution_cost,
        risk=risk,
        market_order_profile=market_order_profile,
        margin_schedule=margin_schedule,
        minimum_hold_bars=minimum_hold_bars,
        settle_terminal_position=settle_terminal_position,
        capture_ledger_evidence=capture_ledger_evidence,
    )
    return result


def run_shared_portfolio_replay(
    dataset: MarketDataset,
    policy: PortfolioPolicy,
    *,
    start_index: int,
    stop_index: int,
    initial_capital: float = 100_000.0,
    execution_cost: ExecutionCostConfig | None = None,
    risk: PreTradeRisk | None = None,
    market_order_profile: MarketOrderProfile | None = None,
    margin_schedule: FixedMarginSchedule | None = None,
    settle_terminal_position: bool = False,
    capture_ledger_evidence: bool = False,
    capture_exposure_evidence: bool = False,
    actor_decision_indices: tuple[int, ...] | None = None,
    terminal_reserve_bars: int | None = None,
    insolvency_valuation: Literal["floor_zero", "retain_debt"] = "floor_zero",
    hold_unchanged_risk_target: bool = False,
    strict_spot_cash: bool = False,
    native_calendar_month: bool = False,
    native_fixed_linear_carry: bool = False,
    native_calendar_month_linear_carry: bool = False,
    native_session_linear_carry: bool = False,
    native_variable_session_spot: bool = False,
    on_native_advance: Callable[[NativeReplayAdvance], None] | None = None,
    fill_cash_observer: Callable[[NativeFillCashObservation], None] | None = None,
) -> SharedCashPortfolioReplayResult:
    """Call one simultaneous portfolio policy once for each actor interval.

    With settlement enabled, a fixed terminal_reserve_bars may extend the
    latency-aware default; only the native flatten path can advance that tail.
    The optional retained-debt and final-risk equality HOLD conventions
    preserve the independent-account native boundary. A retained-debt terminal
    loss outside ReturnSeries' domain fails rather than returning a clipped
    successful result. An optional synchronous observer receives immutable
    facts after each returned native advance, before fallible diagnostics.
    Observer exceptions abort replay; unobserved internal state is not claimed.
    Strict spot cash is opt-in: native fills must preserve nonnegative cash
    and inventory at their actual execution price including costs. It refuses
    nonzero funding and negative non-trade cash flows on processed rows.
    With capture_exposure_evidence=True and ledger capture enabled, emit
    native pre-interval marks and multipliers in an opt-in v2 ledger.
    An optional fill_cash_observer receives separate actual order-fill cash
    and cost transitions after each successful native execution invocation.
    It excludes carry and non-order settlements; failure aborts replay.
    Explicit actor_decision_indices schedules only those actual fine actor
    indices and uses risk-checked no-new-intent continuation on the other
    actor intervals. Terminal settlement is required; sparse v3 ledger rows
    distinguish actual actor calls from continuation and risk fallback.
    Exposure evidence v2 is not combined with this opt-in mode.
    The native_calendar_month opt-in requires a verified UTC-month Dataset
    and emits duration-bound returns. The separate native_fixed_linear_carry
    opt-in admits verified fixed contract-unit Datasets with at most one
    declared close-assigned funding event per processing row and available
    borrow. It uses post-open quantities for funding and post-open marked
    short notional for actual-duration borrow. It is not intrabar or venue
    event reconstruction. Calendar month linear carry is a distinct opt-in
    with the same declared close-event model and actual calendar durations,
    requiring native_calendar_month=True. It excludes sparse schedules,
    profiles and rule stress. Native session linear carry uses the same close
    event, with pre-open gap carry on previous inventory and post-open
    processing carry, actual session returns and an explicit nominal bar
    duration. The separate session wrapper pins an independent boundary list.
    Variable-session Spot is separately opt-in, uses strict Spot cash,
    the declared opens, duration-bound returns and terminal settlement.
    The session elapsed wrapper independently pins both grids.
    Terminal settlement is required for all signed modes.
    Defaults preserve existing replay behavior and v1 ledger bytes.
    """

    if execution_cost is not None and not isinstance(
        execution_cost, ExecutionCostConfig
    ):
        raise TypeError("execution_cost must be an ExecutionCostConfig or None")
    if risk is not None and not isinstance(risk, PreTradeRisk):
        raise TypeError("risk must be a PreTradeRisk or None")

    if on_native_advance is not None and not callable(on_native_advance):
        raise TypeError("on_native_advance must be callable")
    if fill_cash_observer is not None and not callable(fill_cash_observer):
        raise TypeError("fill_cash_observer must be callable")

    if type(capture_exposure_evidence) is not bool or (
        capture_exposure_evidence and capture_ledger_evidence is not True
    ):
        raise ValueError("exposure evidence requires explicit ledger capture")
    if actor_decision_indices is not None and capture_exposure_evidence:
        raise ValueError("sparse actor schedule does not admit exposure evidence")
    exposure_rows: list[PreIntervalMarkEvidence] | None = (
        [] if capture_exposure_evidence else None
    )
    result, decisions = _run_shared_cash_replay_core(
        dataset,
        None,
        start_index=start_index,
        stop_index=stop_index,
        gross_budget=None,
        initial_capital=initial_capital,
        execution_cost=execution_cost,
        risk=risk,
        market_order_profile=market_order_profile,
        margin_schedule=margin_schedule,
        minimum_hold_bars=None,
        settle_terminal_position=settle_terminal_position,
        capture_ledger_evidence=capture_ledger_evidence,
        _portfolio_policy=policy,
        _actor_decision_indices=actor_decision_indices,
        _exposure_rows=exposure_rows,
        terminal_reserve_bars=terminal_reserve_bars,
        insolvency_valuation=insolvency_valuation,
        hold_unchanged_risk_target=hold_unchanged_risk_target,
        strict_spot_cash=strict_spot_cash,
        native_calendar_month=native_calendar_month,
        native_fixed_linear_carry=native_fixed_linear_carry,
        native_calendar_month_linear_carry=native_calendar_month_linear_carry,
        native_session_linear_carry=native_session_linear_carry,
        native_variable_session_spot=native_variable_session_spot,
        on_native_advance=on_native_advance,
        fill_cash_observer=fill_cash_observer,
    )
    ledger: SharedCashPortfolioReplayLedgerEvidence | None = None
    if result.ledger_evidence is not None:
        if actor_decision_indices is not None:
            ledger = SparsePortfolioReplayLedgerEvidence(
                intervals=result.ledger_evidence,
                decisions=decisions,
                scheduled_actor_indices=actor_decision_indices,
            )
        else:
            ledger = SharedCashPortfolioReplayLedgerEvidence(
                intervals=result.ledger_evidence,
                decisions=decisions,
                exposure_evidence=(
                    None
                    if exposure_rows is None
                    else ReplayExposureEvidence(
                        symbols=dataset.symbols, rows=tuple(exposure_rows)
                    )
                ),
            )
    return SharedCashPortfolioReplayResult(
        book=result.book,
        returns=result.returns,
        diagnostics=result.diagnostics,
        decisions=decisions,
        ledger_evidence=ledger,
    )


def run_scripted_shared_cash_replay(
    dataset: MarketDataset,
    actions_by_symbol: Mapping[
        str, Sequence[PositionIntent | ScriptedReplayAction | None]
    ],
    *,
    start_index: int,
    stop_index: int,
    gross_budget: float,
    initial_capital: float = 100_000.0,
    execution_cost: ExecutionCostConfig | None = None,
    risk: PreTradeRisk | None = None,
    market_order_profile: MarketOrderProfile | None = None,
    minimum_hold_bars: int | Sequence[int] | None = None,
    settle_terminal_position: bool = False,
    capture_ledger_evidence: bool = False,
) -> SharedCashReplayResult:
    """Replay a prevalidated per-symbol action script through shared execution.

    One action is required for each native agent interval. ``None`` means the
    actor has no new decision and leaves the current target and pending order
    intact. ``HOLD_QUANTITY`` pins an unchanged, risk-approved target to the
    book's exact signed quantity and cancels any remaining order.
    """

    if not isinstance(dataset, MarketDataset):
        raise TypeError("dataset must be a MarketDataset")
    if not isinstance(actions_by_symbol, Mapping):
        raise TypeError("actions_by_symbol must be a symbol-to-actions mapping")
    if (
        isinstance(start_index, bool)
        or not isinstance(start_index, int)
        or isinstance(stop_index, bool)
        or not isinstance(stop_index, int)
        or not 0 <= start_index < stop_index < dataset.n_bars
    ):
        raise ValueError("replay range must satisfy 0 <= start < stop < n_bars")
    start_index = int(start_index)
    stop_index = int(stop_index)
    if not isinstance(settle_terminal_position, bool):
        raise ValueError("settle_terminal_position must be boolean")
    if execution_cost is not None and not isinstance(
        execution_cost, ExecutionCostConfig
    ):
        raise TypeError("execution_cost must be an ExecutionCostConfig or None")
    resolved_execution_cost = (
        ExecutionCostConfig.zero() if execution_cost is None else execution_cost
    )
    agent_stop_index = resolve_agent_stop_index(
        start_index=start_index,
        stop_index=stop_index,
        execution_cost=resolved_execution_cost,
        settle_terminal_position=settle_terminal_position,
    )
    if any(not isinstance(symbol, str) for symbol in actions_by_symbol):
        raise ValueError("scripted action symbols must be dataset symbol names")
    if set(actions_by_symbol) != set(dataset.symbols):
        raise ValueError(
            "scripted actions must match the complete dataset symbol roster"
        )

    decisions_required = agent_stop_index - start_index
    scripted_strategies: list[_ScriptedReplayStrategy] = []
    for symbol in dataset.symbols:
        source_actions = actions_by_symbol[symbol]
        if isinstance(source_actions, (str, bytes)) or not isinstance(
            source_actions, Sequence
        ):
            raise TypeError("each scripted action schedule must be a sequence")
        actions = tuple(source_actions)
        if len(actions) != decisions_required:
            raise ValueError(
                "each scripted action schedule must cover every agent interval"
            )
        if any(
            action is not None
            and not isinstance(action, (PositionIntent, ScriptedReplayAction))
            for action in actions
        ):
            raise ValueError("unsupported scripted action")
        scripted_strategies.append(
            _ScriptedReplayStrategy(actions=actions, start_index=start_index)
        )

    return run_shared_cash_replay(
        dataset,
        tuple(scripted_strategies),
        start_index=start_index,
        stop_index=stop_index,
        gross_budget=gross_budget,
        initial_capital=initial_capital,
        execution_cost=resolved_execution_cost,
        risk=risk,
        market_order_profile=market_order_profile,
        minimum_hold_bars=minimum_hold_bars,
        settle_terminal_position=settle_terminal_position,
        capture_ledger_evidence=capture_ledger_evidence,
    )


__all__ = [
    "ReplayDecision",
    "SharedCashLedgerIntervalEvidence",
    "SharedCashReplayDecision",
    "SharedCashReplayLedgerEvidence",
    "SharedCashReplayResult",
    "ScriptedReplayAction",
    "SingleSymbolReplayResult",
    "run_scripted_shared_cash_replay",
    "run_shared_cash_replay",
    "run_single_symbol_replay",
]
