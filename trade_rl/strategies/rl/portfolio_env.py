"""Opt-in joint portfolio Gym adapter over the native shared-account session."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime
from numbers import Real
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from trade_rl.data.market import MarketDataset
from trade_rl.data.market_order_rules import MarketOrderProfile
from trade_rl.risk.pretrade import (
    PreTradeRisk,
    PreTradeRiskConfig,
    RiskConstrainedTarget,
)
from trade_rl.simulation.accounting import BookState, EconomicTerminationReason
from trade_rl.simulation.execution import (
    ExecutionCostConfig,
    _preflight_native_learning_execution_window,
    _preflight_session_execution_window,
)
from trade_rl.simulation.margin import (
    STRICT_CROSS_MARGIN,
    CrossMarginPolicy,
    FixedMarginSchedule,
)
from trade_rl.simulation.native_transition import _require_risk_execution_limits
from trade_rl.simulation.objectives.binding import BoundObjectiveClock
from trade_rl.simulation.objectives.clock import (
    CalendarMonthFinancialClockContract,
    SessionFinancialClockContract,
)
from trade_rl.simulation.objectives.contract import net_equity_increment
from trade_rl.simulation.orders.model import (
    PendingOrder,
)
from trade_rl.simulation.stateful.portfolio_session import SharedPortfolioSession
from trade_rl.simulation.terminal_residual import TerminalResidualExitCost
from trade_rl.strategies.portfolio import (
    PortfolioDecisionSnapshot,
    PortfolioPendingOrderSnapshot,
)
from trade_rl.strategies.portfolio_observation import (
    build_portfolio_decision_snapshot,
)
from trade_rl.strategies.portfolio_policy_codec import (
    ACTION_CODES,
    ACTION_FLAT,
    ACTION_HOLD,
    ACTION_LONG,
    ACTION_SHORT,
    ACTIVE_ORDER_FIELDS,
    PORTFOLIO_GYM_OBSERVATION_KEYS,
    PORTFOLIO_GYM_OBSERVATION_SCHEMA,
    PORTFOLIO_STATE_FIELDS,
    RISK_STATE_FIELDS,
    ExposureActionGrid,
    decode_portfolio_action_codes,
    encode_portfolio_active_orders,
    encode_portfolio_decision_snapshot,
    portfolio_action_to_proposal,
)

if TYPE_CHECKING:
    from trade_rl.simulation.stateful.execution import StatefulExecutionObservation

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _finite_real(value: object, *, field: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{field} must be a real non-boolean number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{field} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _utc_datetime_ns(value: datetime) -> int:
    normalized = value.astimezone(UTC)
    elapsed = normalized - _EPOCH
    seconds = elapsed.days * 86_400 + elapsed.seconds
    return seconds * 1_000_000_000 + elapsed.microseconds * 1_000


def _market_timestamp_ns(dataset: MarketDataset, index: int) -> int:
    timestamp = np.datetime64(dataset.timestamps[index], "ns")
    if np.isnat(timestamp):
        raise ValueError("dataset timestamp is NaT")
    return int(timestamp.astype(np.int64))


def _integer_index(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    return int(value)


def _float_box(shape: tuple[int, ...]) -> spaces.Box:
    return spaces.Box(low=-np.inf, high=np.inf, shape=shape, dtype=np.float64)


class SharedPortfolioGymEnv(gym.Env):
    """One joint action per native interval over a single shared account.

    This is an opt-in execution adapter, not a trainer or a second accounting
    engine. Gym's seed controls only Gym's own RNG; each reset creates a fresh
    native session with the fixed execution seed in ``execution_cost``.
    """

    metadata = {"render_modes": []}
    observation_schema = PORTFOLIO_GYM_OBSERVATION_SCHEMA
    observation_keys = PORTFOLIO_GYM_OBSERVATION_KEYS

    def __init__(
        self,
        dataset: MarketDataset,
        *,
        start_index: int,
        stop_index: int,
        bound: BoundObjectiveClock,
        target_abs_weights: tuple[float, ...],
        execution_cost: ExecutionCostConfig,
        risk_config: PreTradeRiskConfig,
        market_order_profile: MarketOrderProfile | None = None,
        native_fixed_linear_carry: bool = False,
        native_calendar_month_linear_carry: bool = False,
        native_session_linear_carry: bool = False,
        exposure_action_grid: ExposureActionGrid | None = None,
        margin_schedule: FixedMarginSchedule | None = None,
        execution_observer: Callable[[StatefulExecutionObservation], None]
        | None = None,
    ) -> None:
        super().__init__()
        if type(native_fixed_linear_carry) is not bool:
            raise ValueError("native_fixed_linear_carry must be boolean")
        if type(native_calendar_month_linear_carry) is not bool:
            raise ValueError("native_calendar_month_linear_carry must be boolean")
        if type(native_session_linear_carry) is not bool:
            raise ValueError("native_session_linear_carry must be boolean")
        if not isinstance(dataset, MarketDataset):
            raise TypeError("dataset must be a MarketDataset")
        if not isinstance(bound, BoundObjectiveClock):
            raise TypeError("bound must be a BoundObjectiveClock")
        if not isinstance(execution_cost, ExecutionCostConfig):
            raise TypeError("execution_cost must be an ExecutionCostConfig")
        if not isinstance(risk_config, PreTradeRiskConfig):
            raise TypeError("risk_config must be a PreTradeRiskConfig")
        if market_order_profile is not None and not isinstance(
            market_order_profile, MarketOrderProfile
        ):
            raise TypeError("market_order_profile must be verified or None")
        if execution_observer is not None and not callable(execution_observer):
            raise TypeError("execution_observer must be callable")

        resolved_start = _integer_index(start_index, field="start_index")
        resolved_stop = _integer_index(stop_index, field="stop_index")
        if not 0 <= resolved_start < resolved_stop < dataset.n_bars:
            raise ValueError("range must satisfy 0 <= start < stop < n_bars")
        if type(target_abs_weights) is not tuple or len(target_abs_weights) != (
            dataset.n_symbols
        ):
            raise TypeError("target_abs_weights must be a symbol-aligned tuple")
        resolved_weights = tuple(
            _finite_real(value, field="target_abs_weights")
            for value in target_abs_weights
        )
        if any(value < 0.0 for value in resolved_weights):
            raise ValueError("target_abs_weights must be non-negative")

        objective = bound.objective
        clock = bound.clock
        if objective.capital.account_mode != "shared_portfolio":
            raise ValueError("the joint environment requires shared_portfolio capital")
        if len(objective.capital.initial_equities) != 1:
            raise ValueError("the joint environment requires exactly one capital book")
        if objective.terminal_valuation != "settled":
            raise ValueError("the joint environment requires a settled endpoint")
        if not clock.terminal_profit_aligned:
            raise ValueError("the joint environment requires gamma-one equity deltas")
        if risk_config.drawdown_stop > objective.maximum_drawdown:
            raise ValueError("risk drawdown stop exceeds the objective maximum")

        self._validate_financial_window(dataset, resolved_start, resolved_stop, bound)
        agent_stop = resolved_stop - execution_cost.order_latency_bars - 1
        if agent_stop <= resolved_start:
            raise ValueError(
                "window must leave at least one actor decision before close"
            )
        if market_order_profile is not None:
            market_order_profile.validate_dataset(dataset)

        self.dataset = dataset
        self.start_index = resolved_start
        self.stop_index = resolved_stop
        self.bound = bound
        self.target_abs_weights = resolved_weights
        if (
            exposure_action_grid is not None
            and type(exposure_action_grid) is not ExposureActionGrid
        ):
            raise ValueError("exposure action grid must use the native contract")
        self._exposure_action_grid = exposure_action_grid
        self._dynamic_context = (
            (dataset, bound, execution_cost, risk_config, exposure_action_grid)
            if exposure_action_grid is not None
            else None
        )
        self.execution_cost = execution_cost
        self.risk_config = risk_config
        self.market_order_profile = market_order_profile
        self.execution_observer = execution_observer
        self.initial_capital = objective.capital.total_initial_capital
        self._native_fixed_linear_carry = native_fixed_linear_carry
        self._native_calendar_month_linear_carry = native_calendar_month_linear_carry
        self._native_session_linear_carry = native_session_linear_carry
        self._session_elapsed_mode = isinstance(
            bound.clock, SessionFinancialClockContract
        )
        self._variable_session_mode = isinstance(
            bound.clock, SessionFinancialClockContract
        ) and bool(bound.clock.session_open_ns)
        self._native_execution_dataset = (
            dataset
            if dataset.native_clock is not None or self._session_elapsed_mode
            else None
        )
        if (
            margin_schedule is not None
            and type(margin_schedule) is not FixedMarginSchedule
        ):
            raise ValueError("margin schedule must be native")
        self._margin_schedule = margin_schedule
        if margin_schedule is not None:
            # A native in-memory table may be larger than the persisted roster
            # contract. Refuse it before reset rather than creating an
            # unpublishable training attempt.
            FixedMarginSchedule.from_payload(
                margin_schedule.payload(), expected_digest=margin_schedule.digest
            )
        self._tiered_context = (
            self._tiered_context_identity() if margin_schedule is not None else None
        )
        self._validate_native_learning_window()
        n_symbols = dataset.n_symbols
        n_features = len(dataset.feature_names)
        n_global_features = len(dataset.global_feature_names)

        self.action_space = spaces.MultiDiscrete(
            np.asarray(self.action_counts, dtype=np.int64)
        )
        int64_min = np.iinfo(np.int64).min
        int64_max = np.iinfo(np.int64).max
        self.observation_space = spaces.Dict(
            OrderedDict(
                (
                    ("features", _float_box((n_symbols, n_features))),
                    (
                        "feature_available",
                        spaces.MultiBinary((n_symbols, n_features)),
                    ),
                    ("feature_staleness", _float_box((n_symbols, n_features))),
                    ("global_features", _float_box((n_global_features,))),
                    (
                        "global_feature_available",
                        spaces.MultiBinary((n_global_features,)),
                    ),
                    ("account", _float_box((n_symbols, 4))),
                    ("portfolio", _float_box((len(PORTFOLIO_STATE_FIELDS),))),
                    ("risk", _float_box((len(RISK_STATE_FIELDS),))),
                    (
                        "active_orders",
                        _float_box((n_symbols, len(ACTIVE_ORDER_FIELDS))),
                    ),
                    (
                        "clock",
                        spaces.Box(
                            low=np.full(4, int64_min, dtype=np.int64),
                            high=np.full(4, int64_max, dtype=np.int64),
                            dtype=np.int64,
                        ),
                    ),
                    ("terminal", spaces.MultiBinary(1)),
                )
            )
        )
        self._session: SharedPortfolioSession | None = None
        self._episode_done = True
        self._episode_poisoned = False
        self._capturing_execution_observations: (
            list[StatefulExecutionObservation] | None
        ) = None

    @property
    def exposure_action_grid(self) -> ExposureActionGrid | None:
        return self._exposure_action_grid

    @property
    def action_counts(self) -> tuple[int, ...]:
        grid = self.exposure_action_grid
        return (
            (len(ACTION_CODES),) * self.dataset.n_symbols
            if grid is None
            else grid.action_counts
        )

    def _require_exposure_action_binding(self) -> None:
        grid = self.exposure_action_grid
        original = self._dynamic_context
        if original is None:
            if grid is not None:
                raise ValueError(
                    "dynamic exposure cannot be enabled after construction"
                )
            return
        current = (
            self.dataset,
            self.bound,
            self.execution_cost,
            self.risk_config,
            grid,
        )
        if any(a is not b for a, b in zip(current, original, strict=True)):
            raise ValueError("dynamic exposure context changed after construction")
        if type(grid) is not ExposureActionGrid:
            raise ValueError("invalid exposure action grid")
        grid.require_limits(
            symbols=self.dataset.symbols,
            target_abs_weights=self.target_abs_weights,
            max_leverage=self.execution_cost.max_leverage,
            margin_mode=self.execution_cost.margin_mode,
            allow_short=self.execution_cost.allow_short,
            max_gross=self.risk_config.max_gross,
            max_abs_weight=self.risk_config.max_abs_weight,
        )
        space = getattr(self, "action_space", None)
        if space is not None and (
            type(space) is not spaces.MultiDiscrete
            or space.dtype != np.dtype(np.int64)
            or not np.array_equal(
                space.nvec, np.asarray(self.action_counts, dtype=np.int64)
            )
            or not np.array_equal(
                space.start, np.zeros(self.dataset.n_symbols, dtype=np.int64)
            )
        ):
            raise ValueError("dynamic exposure action space differs from its grid")

    @property
    def margin_schedule(self) -> FixedMarginSchedule | None:
        return self._margin_schedule

    @property
    def margin_schedule_digest(self) -> str | None:
        return None if self.margin_schedule is None else self.margin_schedule.digest

    def _tiered_context_identity(self) -> tuple[object, ...]:
        return (
            self.dataset,
            self.bound,
            self.execution_cost,
            self.risk_config,
            self.market_order_profile,
            self.target_abs_weights,
            self.exposure_action_grid,
            self.margin_schedule,
            self.start_index,
            self.stop_index,
            self.initial_capital,
            self.native_fixed_linear_carry,
            self.native_calendar_month_linear_carry,
            self.native_session_linear_carry,
        )

    def _require_margin_schedule_binding(self) -> None:
        schedule = self.margin_schedule
        original = self._tiered_context
        if original is None:
            if schedule is not None:
                raise ValueError("margin schedule cannot be enabled after construction")
            return
        if any(
            a is not b
            for a, b in zip(self._tiered_context_identity(), original, strict=True)
        ):
            raise ValueError("margin schedule context changed after construction")
        if (
            type(schedule) is not FixedMarginSchedule
            or not self.dataset.identity_verified
        ):
            raise ValueError(
                "margin schedule requires a native schedule and verified Dataset"
            )
        if self.execution_cost.margin_mode != STRICT_CROSS_MARGIN:
            raise ValueError("margin schedule requires cross_strict")
        if schedule.quote_currency != self.bound.objective.capital.currency:
            raise ValueError("margin schedule quote currency differs from objective")
        schedule.require_dataset(
            dataset_id=self.dataset.dataset_id,
            symbols=self.dataset.symbols,
            first_ns=int(self.dataset.timestamps[0].astype(np.int64)),
            last_ns=int(self.dataset.timestamps[-1].astype(np.int64)),
        )
        CrossMarginPolicy(
            self.execution_cost.max_leverage,
            self.execution_cost.maintenance_margin_rate,
            self.execution_cost.collateral_haircut,
            schedule=schedule,
        )
        _require_risk_execution_limits(
            self.risk_config, float(self.execution_cost.max_leverage)
        )
        space = getattr(self, "action_space", None)
        if space is not None and (
            type(space) is not spaces.MultiDiscrete
            or space.dtype != np.dtype(np.int64)
            or not np.array_equal(
                space.nvec, np.asarray(self.action_counts, dtype=np.int64)
            )
            or not np.array_equal(
                space.start, np.zeros(self.dataset.n_symbols, dtype=np.int64)
            )
        ):
            raise ValueError("tiered margin action space differs from contract")

    @property
    def native_fixed_linear_carry(self) -> bool:
        """Immutable opt-in to the declared signed fixed-grid execution model."""
        return self._native_fixed_linear_carry

    @property
    def native_calendar_month_linear_carry(self) -> bool:
        """Immutable opt-in to declared signed UTC-month execution."""
        return self._native_calendar_month_linear_carry

    @property
    def native_session_linear_carry(self) -> bool:
        """Immutable opt-in to declared signed session execution."""
        return self._native_session_linear_carry

    @staticmethod
    def _validate_financial_window(
        dataset: MarketDataset, start: int, stop: int, bound: BoundObjectiveClock
    ) -> None:
        clock = bound.clock
        objective = bound.objective
        monthly = isinstance(clock, CalendarMonthFinancialClockContract)
        if monthly != dataset.native_calendar_month:
            raise ValueError(
                "calendar month execution is not supported by fixed-clock Gym; requires matching calendar month Dataset and clock"
            )
        if not 0 <= start < stop < dataset.n_bars:
            raise ValueError("financial window is outside the Dataset")
        start_ns = _market_timestamp_ns(dataset, start)
        stop_ns = _market_timestamp_ns(dataset, stop)
        native_interval_ns = _market_timestamp_ns(dataset, start + 1) - start_ns
        # Native Dataset construction already validates a complete immutable
        # grid. Legacy datasets retain the full regular-window check.
        if dataset.native_clock is None and not isinstance(
            clock, SessionFinancialClockContract
        ):
            timestamps = tuple(
                _market_timestamp_ns(dataset, index) for index in range(start, stop + 1)
            )
            intervals_ns = tuple(
                current - previous
                for previous, current in zip(
                    timestamps[:-1], timestamps[1:], strict=True
                )
            )
            if not intervals_ns or any(interval <= 0 for interval in intervals_ns):
                raise ValueError("dataset timestamps must increase across the window")
            if len(set(intervals_ns)) != 1:
                raise ValueError(
                    "dataset window must use one regular whole-second cadence"
                )
        if dataset.native_variable_session != (
            isinstance(clock, SessionFinancialClockContract)
            and bool(clock.session_open_ns)
        ):
            raise ValueError(
                "variable session Dataset requires matching explicit open-grid clock"
            )
        if isinstance(clock, SessionFinancialClockContract):
            session_timestamps = dataset.timestamps[start : stop + 1].astype(
                "datetime64[ns]"
            )
            actual = tuple(int(x) for x in session_timestamps.view(np.int64))
            if actual != clock.boundaries_ns:
                raise ValueError(
                    "session financial clock boundaries differ from the Dataset"
                )
        elif monthly:
            assert isinstance(clock, CalendarMonthFinancialClockContract)
            if clock.economic_horizon_months != stop - start:
                raise ValueError("calendar month horizon must match the Dataset window")
        else:
            if native_interval_ns <= 0 or native_interval_ns % 1_000_000_000:
                raise ValueError(
                    "dataset window must use one regular whole-second cadence"
                )
            native_interval = native_interval_ns // 1_000_000_000
            if (
                clock.decision_interval_seconds != native_interval
                or clock.execution_interval_seconds != native_interval
                or clock.reward_interval_seconds != native_interval
            ):
                raise ValueError(
                    "financial clock must match one native interval per step"
                )
        if start_ns != _utc_datetime_ns(objective.evaluation_start):
            raise ValueError("objective start must match the dataset start row")
        if stop_ns != _utc_datetime_ns(objective.evaluation_stop_exclusive):
            raise ValueError("objective stop must match the dataset stop row")
        if clock.economic_horizon_seconds * 1_000_000_000 != stop_ns - start_ns:
            raise ValueError("financial horizon must match the native index window")

    def _require_native_execution_binding(self) -> None:
        # Bind the mode to the original immutable Dataset. A mutable Gym
        # attribute must not disable native admission by selecting a legacy
        # Dataset with a copied ID, or enter native mode after construction.
        if (
            self._native_execution_dataset is not None
            or self.dataset.native_clock is not None
            or self.dataset.native_variable_session
        ) and self.dataset is not self._native_execution_dataset:
            raise ValueError(
                "native fixed Gym requires its original verified Dataset identity; "
                "create a fresh environment for a different Dataset"
            )

    def _validate_native_learning_window(self) -> None:
        # Recheck admission at reset, fit and bundle loading because the
        # Gym environment's configuration attributes are mutable.
        self._require_native_execution_binding()
        self._require_exposure_action_binding()
        self._require_margin_schedule_binding()
        clock = self.bound.clock
        if self._session_elapsed_mode != isinstance(
            clock, SessionFinancialClockContract
        ):
            raise ValueError(
                "session financial clock mode cannot change within an environment"
            )
        if self._variable_session_mode != (
            isinstance(clock, SessionFinancialClockContract)
            and bool(clock.session_open_ns)
        ):
            raise ValueError(
                "variable session clock mode cannot change within an environment"
            )
        if isinstance(clock, SessionFinancialClockContract):
            if (
                self.native_fixed_linear_carry
                or self.native_calendar_month_linear_carry
                or self.market_order_profile is not None
            ):
                raise ValueError(
                    "session learning excludes fixed/calendar carry and separate order profiles"
                )
            _preflight_session_execution_window(
                self.dataset,
                self.execution_cost,
                start_index=self.start_index,
                stop_index=self.stop_index,
                expected_boundaries_ns=clock.boundaries_ns,
                expected_nominal_bar_seconds=clock.nominal_bar_seconds,
                expected_session_open_ns=clock.session_open_ns or None,
                native_session_linear_carry=self.native_session_linear_carry,
                native_variable_session_spot=(
                    self._variable_session_mode and not self.native_session_linear_carry
                ),
            )
        else:
            if self.native_session_linear_carry:
                raise ValueError(
                    "native session linear carry requires a session financial clock"
                )
            _preflight_native_learning_execution_window(
                self.dataset,
                self.execution_cost,
                start_index=self.start_index,
                stop_index=self.stop_index,
                native_calendar_month=isinstance(
                    self.bound.clock, CalendarMonthFinancialClockContract
                ),
                native_fixed_linear_carry=self.native_fixed_linear_carry,
                native_calendar_month_linear_carry=self.native_calendar_month_linear_carry,
                market_order_profile_present=self.market_order_profile is not None,
            )
        if self.dataset.native_clock is not None or self._session_elapsed_mode:
            _require_risk_execution_limits(
                self.risk_config, float(self.execution_cost.max_leverage)
            )
            try:
                self._validate_financial_window(
                    self.dataset, self.start_index, self.stop_index, self.bound
                )
            except ValueError as error:
                raise ValueError(
                    "native Gym financial clock must match the Dataset window"
                ) from error
            if (
                self.dataset.native_calendar_month
                or self.native_fixed_linear_carry
                or self._session_elapsed_mode
            ) and (
                self.bound.objective.terminal_valuation != "settled"
                or not self.bound.clock.terminal_profit_aligned
                or self.bound.objective.capital.account_mode != "shared_portfolio"
                or self.initial_capital
                != self.bound.objective.capital.total_initial_capital
                or self.risk_config.drawdown_stop
                > self.bound.objective.maximum_drawdown
                or self.stop_index - self.execution_cost.order_latency_bars - 1
                <= self.start_index
            ):
                raise ValueError(
                    (
                        "calendar month"
                        if self.dataset.native_calendar_month
                        else "session elapsed"
                        if self._session_elapsed_mode
                        else "native fixed linear carry"
                    )
                    + " Gym objective or terminal window differs"
                )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, object]]:
        if options:
            raise ValueError("reset options are not supported")
        self._validate_native_learning_window()
        super().reset(seed=seed)
        session = SharedPortfolioSession(
            self.dataset,
            start_index=self.start_index,
            stop_index=self.stop_index,
            initial_capital=self.initial_capital,
            execution_cost=self.execution_cost,
            risk=PreTradeRisk(self.risk_config),
            market_order_profile=self.market_order_profile,
            margin_schedule=self.margin_schedule,
            settle_terminal_position=True,
            strict_spot_cash=self._session_elapsed_mode
            and not self.native_session_linear_carry,
            execution_observer=self.execution_observer,
            execution_trace_observer=self._capture_execution_trace,
            native_calendar_month=self.dataset.native_calendar_month,
            native_fixed_linear_carry=self.native_fixed_linear_carry,
            native_calendar_month_linear_carry=self.native_calendar_month_linear_carry,
            native_session_linear_carry=self.native_session_linear_carry,
            native_variable_session_spot=(
                self._variable_session_mode and not self.native_session_linear_carry
            ),
        )
        self._session = session
        self._episode_done = False
        self._episode_poisoned = False
        observation = self._encode_snapshot(self._snapshot())
        return observation, {
            "current_index": self._session.current_index,
            "observation_schema": self.observation_schema,
            "execution_seed": self.execution_cost.random_seed,
        }

    def step(
        self, action: object
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, object]]:
        session = self._require_live_session()
        codes = self._validated_action(action)
        snapshot = self._snapshot()
        target_weights, hold_symbols = self._proposal(codes, snapshot)
        equity_before = session.book.portfolio_value
        cash_before = float(session.book.cash)
        quantities_before = tuple(str(value) for value in session.book.exact_quantities)
        intervals_advanced = 0
        effective_holds: tuple[int, ...] = ()
        mutated = False
        execution_observations: list[StatefulExecutionObservation] = []
        transitions: list[dict[str, object]] = []
        self._capturing_execution_observations = execution_observations
        try:
            start_index = session.current_index
            risk_target, _, effective_holds = session.advance(
                target_weights,
                hold_current_quantity_symbols=hold_symbols,
            )
            mutated = True
            intervals_advanced = 1
            transitions.append(
                self._decision_trace_transition(
                    kind="actor_action",
                    start_index=start_index,
                    risk_target=risk_target,
                    execution_observations=execution_observations,
                    expected_observation_count=1,
                )
            )
            while session.can_settle_terminal:
                start_index = session.current_index
                previous_observation_count = len(execution_observations)
                risk_target, _, _ = session.settle_next_interval()
                intervals_advanced += 1
                transitions.append(
                    self._decision_trace_transition(
                        kind="terminal_settlement",
                        start_index=start_index,
                        risk_target=risk_target,
                        execution_observations=execution_observations,
                        expected_observation_count=previous_observation_count + 1,
                    )
                )

            book = session.book
            terminated = session.finished
            residual_exit_cost = 0.0
            if terminated:
                residual = session.terminal_residual_exit_cost()
                residual_exit_cost = residual.total_exit_cost
                terminal_state = self._terminal_state(session, book, residual)
                settlement_complete = bool(terminal_state["settlement_complete"])
                endpoint_valid = bool(terminal_state["objective_endpoint_valid"])
                observation = self._terminal_observation()
                self._episode_done = True
            else:
                terminal_state = None
                settlement_complete = False
                endpoint_valid = False
                observation = self._encode_snapshot(self._snapshot())
            # Inventory the reserved settlement could not flatten is never
            # credited at a free mark: the terminal reward deducts its
            # conservative modelled exit cost (or full write-off).
            reward = net_equity_increment(
                equity_before,
                book.portfolio_value - residual_exit_cost,
                initial_capital=self.initial_capital,
            )
            equity_after = float(book.portfolio_value)
            decision_trace = {
                "schema": "shared_portfolio_decision_trace_v1",
                "raw_action_codes": list(codes),
                "proposal_weights": list(target_weights),
                "transitions": transitions,
                "account_delta": {
                    "cash_before": cash_before,
                    "cash_after": float(book.cash),
                    "equity_before": float(equity_before),
                    "equity_after": equity_after,
                    "equity_delta": equity_after - equity_before,
                    "quantities_before": list(quantities_before),
                    "quantities_after": [str(value) for value in book.exact_quantities],
                },
            }
            return (
                observation,
                reward,
                terminated,
                False,
                {
                    "current_index": session.current_index,
                    "elapsed_intervals": intervals_advanced,
                    "raw_action": codes,
                    "target_weights": target_weights,
                    "effective_hold_symbols": effective_holds,
                    "decision_trace": decision_trace,
                    "terminal_state": terminal_state,
                    "settlement_complete": settlement_complete,
                    "objective_endpoint_valid": endpoint_valid,
                    "terminal_residual_exit_cost": residual_exit_cost,
                },
            )
        except BaseException:
            if mutated or session.poisoned:
                self._episode_poisoned = True
                self._episode_done = True
            raise
        finally:
            self._capturing_execution_observations = None

    def _capture_execution_trace(
        self, observation: StatefulExecutionObservation
    ) -> None:
        """Retain the native interval facts using archive-suffix semantics."""
        capture = self._capturing_execution_observations
        if capture is None:
            raise RuntimeError("execution trace capture is not active")
        capture.append(observation)

    @staticmethod
    def _decision_trace_transition(
        *,
        kind: str,
        start_index: int,
        risk_target: RiskConstrainedTarget,
        execution_observations: list[StatefulExecutionObservation],
        expected_observation_count: int,
    ) -> dict[str, object]:
        if len(execution_observations) != expected_observation_count:
            raise RuntimeError("native execution trace observation count is invalid")
        observation = execution_observations[-1]
        if observation.next_index != start_index + 1:
            raise RuntimeError("native execution trace index is inconsistent")
        proposal_weights = risk_target.proposal_weights
        pretrade_weights = risk_target.pretrade_weights
        if proposal_weights is None or pretrade_weights is None:
            raise RuntimeError("risk target is missing pipeline-stage weights")
        return {
            "kind": kind,
            "start_index": start_index,
            "next_index": observation.next_index,
            "proposal_weights": [float(value) for value in proposal_weights],
            "pretrade_weights": [float(value) for value in pretrade_weights],
            "approved_weights": [float(value) for value in risk_target.weights],
            "reasons": list(risk_target.reasons),
            "was_constrained": bool(risk_target.was_constrained),
            "risk_scale": float(risk_target.risk_scale),
            "requested_turnover": float(risk_target.requested_turnover),
            "constrained_turnover": float(risk_target.constrained_turnover),
            "execution_observation": {
                "next_index": observation.next_index,
                "order_events": [
                    event.canonical_payload() for event in observation.order_events
                ],
                "active_order_remainders": [
                    {
                        "order_id": order_id,
                        "remaining_quantity": float(remaining_quantity),
                    }
                    for order_id, remaining_quantity in observation.active_order_remainders
                ],
                "terminal_order_reasons": [
                    {"order_id": order_id, "reason": reason}
                    for order_id, reason in observation.terminal_order_reasons
                ],
            },
        }

    def _require_live_session(self) -> SharedPortfolioSession:
        if self._session is None:
            raise RuntimeError("reset must be called before step")
        if self._episode_poisoned:
            raise RuntimeError("the session failed after possible state mutation")
        if self._episode_done:
            raise RuntimeError("the episode has ended; call reset for a new episode")
        return self._session

    def _validated_action(self, action: object) -> tuple[int, ...]:
        self._require_exposure_action_binding()
        self._require_margin_schedule_binding()
        grid = self.exposure_action_grid
        if grid is not None:
            return grid.decode(action)
        return decode_portfolio_action_codes(action, n_symbols=self.dataset.n_symbols)

    def _snapshot(self) -> PortfolioDecisionSnapshot:
        session = self._require_live_session()
        return build_portfolio_decision_snapshot(
            self.dataset,
            index=session.current_index,
            agent_stop_index=session.agent_stop_index,
            book=session.book,
            active_orders=session.active_orders,
            risk_config=self.risk_config,
        )

    def _proposal(
        self,
        codes: tuple[int, ...],
        snapshot: PortfolioDecisionSnapshot,
    ) -> tuple[tuple[float, ...], tuple[int, ...]]:
        grid = self.exposure_action_grid
        proposal = (
            portfolio_action_to_proposal(codes, snapshot, self.target_abs_weights)
            if grid is None
            else grid.proposal(codes, snapshot)
        )
        return proposal.target_weights, proposal.hold_current_quantity_symbols

    def _encode_snapshot(
        self, snapshot: PortfolioDecisionSnapshot
    ) -> dict[str, np.ndarray]:
        return encode_portfolio_decision_snapshot(snapshot)

    def _encode_active_orders(
        self, active_orders: tuple[PortfolioPendingOrderSnapshot, ...]
    ) -> np.ndarray:
        return encode_portfolio_active_orders(self.dataset.n_symbols, active_orders)

    def _terminal_observation(self) -> dict[str, np.ndarray]:
        spaces_by_key = cast(spaces.Dict, self.observation_space).spaces
        observation: dict[str, np.ndarray] = {}
        for key, space in spaces_by_key.items():
            if space.shape is None or space.dtype is None:
                raise RuntimeError(
                    "observation spaces must have a fixed shape and dtype"
                )
            observation[key] = np.zeros(space.shape, dtype=space.dtype)
        observation["terminal"][0] = 1
        return observation

    def _terminal_state(
        self,
        session: SharedPortfolioSession,
        book: BookState,
        residual: TerminalResidualExitCost,
    ) -> dict[str, object]:
        reason = book.termination_reason
        reason_text = (
            None
            if reason is None
            else reason.value
            if isinstance(reason, EconomicTerminationReason)
            else str(reason)
        )
        orders = tuple(
            self._pending_order_facts(order) for order in session.active_orders
        )
        flat = all(quantity == 0 for quantity in book.exact_quantities)
        settlement_complete = (
            session.current_index == self.stop_index and flat and not orders
        )
        endpoint_valid = settlement_complete and not book.insolvent and reason is None
        if book.insolvent or reason is not None:
            status = "economic_termination"
        elif settlement_complete:
            status = "complete"
        elif not flat:
            status = "unsettled_residual"
        else:
            status = "unsettled_orders"
        return {
            "current_index": session.current_index,
            "cash": float(book.cash),
            "portfolio_value": float(book.portfolio_value),
            "peak_value": float(book.peak_value),
            "max_drawdown": float(book.max_drawdown),
            "total_cost": float(book.total_cost),
            "funding_pnl": float(book.funding_pnl),
            "borrow_cost": float(book.borrow_cost),
            "quantities": tuple(float(value) for value in book.quantities),
            "exact_quantities": tuple(str(value) for value in book.exact_quantities),
            "active_orders": orders,
            "insolvent": bool(book.insolvent),
            "termination_reason": reason_text,
            "settlement_complete": settlement_complete,
            "objective_endpoint_valid": endpoint_valid,
            "settlement_status": status,
            "terminal_residual_exit_cost": residual.total_exit_cost,
            "settled_portfolio_value": float(book.portfolio_value)
            - residual.total_exit_cost,
            "terminal_residual": residual.payload(),
        }

    @staticmethod
    def _pending_order_facts(order: PendingOrder) -> dict[str, object]:
        intent = order.intent
        return {
            "symbol_index": int(intent.symbol_index),
            "order_type": intent.order_type.value,
            "time_in_force": intent.time_in_force.value,
            "requested_quantity": float(intent.requested_quantity),
            "remaining_quantity": float(order.remaining_quantity),
            "status": order.status.value,
            "submit_index": int(intent.submit_index),
            "eligible_index": int(intent.eligible_index),
            "last_processed_index": order.last_processed_index,
            "trigger_index": order.trigger_index,
            "expiry_index": intent.expiry_index,
            "reduce_only": bool(intent.reduce_only),
            "limit_price": intent.limit_price,
            "stop_price": intent.stop_price,
            "submission_reference_price": intent.submission_reference_price,
        }


__all__ = [
    "ACTION_CODES",
    "ACTION_FLAT",
    "ACTION_HOLD",
    "ACTION_LONG",
    "ACTION_SHORT",
    "ACTIVE_ORDER_FIELDS",
    "PORTFOLIO_GYM_OBSERVATION_KEYS",
    "PORTFOLIO_GYM_OBSERVATION_SCHEMA",
    "PORTFOLIO_STATE_FIELDS",
    "RISK_STATE_FIELDS",
    "SharedPortfolioGymEnv",
]
