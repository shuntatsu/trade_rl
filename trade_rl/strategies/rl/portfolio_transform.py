"""Opt-in, fit-scope-bound observations for the shared-portfolio Gym adapter."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, datetime, timedelta
from numbers import Real
from typing import cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from trade_rl._validation import (
    _ordered_ns_durations,
    _require_session_open_grid,
    require_sha256,
)
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.market import MarketDataset
from trade_rl.risk.pretrade import PreTradeRiskConfig
from trade_rl.simulation.accounting import EconomicTerminationReason
from trade_rl.simulation.execution import ExecutionCostConfig
from trade_rl.simulation.objectives.binding import BoundObjectiveClock
from trade_rl.simulation.objectives.clock import (
    SessionFinancialClockContract,
    _calendar_month_endpoint,
)
from trade_rl.simulation.orders.model import OrderStatus, OrderType, TimeInForce
from trade_rl.strategies.rl.portfolio_env import (
    ACTIVE_ORDER_FIELDS,
    PORTFOLIO_GYM_OBSERVATION_KEYS,
    PORTFOLIO_GYM_OBSERVATION_SCHEMA,
    PORTFOLIO_STATE_FIELDS,
    RISK_STATE_FIELDS,
    SharedPortfolioGymEnv,
)
from trade_rl.strategies.rl.ppo_normalization import (
    PPOFeatureNormalizer,
    fit_ppo_feature_normalizer,
)

# v2 anchors the account mark channel on the fit-start mark. v1 centred it on
# the mean log mark over the whole actor fit window, so each training
# observation encoded where the price sat relative to its future average.
PORTFOLIO_OBSERVATION_TRANSFORM_SCHEMA = "shared_portfolio_observation_transform_v2"
_MONTH_TRANSFORM_SCHEMA = "shared_portfolio_calendar_month_observation_transform_v2"
_CARRY_TRANSFORM_SCHEMA = "shared_portfolio_fixed_linear_carry_observation_transform_v2"
_MONTH_CARRY_TRANSFORM_SCHEMA = (
    "shared_portfolio_calendar_month_linear_carry_observation_transform_v2"
)
_SESSION_TRANSFORM_SCHEMA = "shared_portfolio_session_observation_transform_v2"
_SESSION_CARRY_TRANSFORM_SCHEMA = (
    "shared_portfolio_session_linear_carry_observation_transform_v2"
)
_VARIABLE_SESSION_TRANSFORM_SCHEMA = (
    "shared_portfolio_variable_session_observation_transform_v1"
)
_VARIABLE_SESSION_CARRY_TRANSFORM_SCHEMA = (
    "shared_portfolio_variable_session_linear_carry_observation_transform_v1"
)
_VARIABLE_SESSION_TRANSFORM_SCHEMAS = (
    _VARIABLE_SESSION_TRANSFORM_SCHEMA,
    _VARIABLE_SESSION_CARRY_TRANSFORM_SCHEMA,
)
# JSON schema values may be unhashable before validation.
_LEGACY_TRANSFORM_SCHEMAS = (
    "shared_portfolio_observation_transform_v1",
    "shared_portfolio_calendar_month_observation_transform_v1",
    "shared_portfolio_fixed_linear_carry_observation_transform_v1",
    "shared_portfolio_calendar_month_linear_carry_observation_transform_v1",
    "shared_portfolio_session_observation_transform_v1",
    "shared_portfolio_session_linear_carry_observation_transform_v1",
)
_LEGACY_TRANSFORMED_OBSERVATION_SCHEMA = "shared_portfolio_dict_transform_v1"
_SESSION_RUNTIME_BINDING_SCHEMA = (
    "shared_portfolio_session_observation_runtime_binding_v1"
)
_VARIABLE_SESSION_RUNTIME_BINDING_SCHEMA = (
    "shared_portfolio_variable_session_observation_runtime_binding_v1"
)
_MONTH_RUNTIME_BINDING_SCHEMA = (
    "shared_portfolio_calendar_month_observation_runtime_binding_v1"
)
PORTFOLIO_OBSERVATION_RUNTIME_BINDING_SCHEMA = (
    "shared_portfolio_observation_runtime_binding_v1"
)
PORTFOLIO_SCENARIO_OBSERVATION_RUNTIME_BINDING_SCHEMA = (
    "shared_portfolio_scenario_observation_runtime_binding_v2"
)
PORTFOLIO_TRANSFORMED_OBSERVATION_SCHEMA = "shared_portfolio_dict_transform_v2"
PORTFOLIO_TRANSFORMED_OBSERVATION_KEYS = PORTFOLIO_GYM_OBSERVATION_KEYS

_FLOAT_KEYS = (
    "features",
    "feature_staleness",
    "global_features",
    "account",
    "portfolio",
    "risk",
    "active_orders",
)
_BINARY_KEYS = ("feature_available", "global_feature_available", "terminal")
_REASON_NAMES = ("none", *(reason.value for reason in EconomicTerminationReason))
_ORDER_TYPES = tuple(item.value for item in OrderType)
_TIME_IN_FORCE = tuple(item.value for item in TimeInForce)
_ORDER_STATUSES = tuple(item.value for item in OrderStatus)
_ORDER_WIDTH = len(ACTIVE_ORDER_FIELDS)
_ACTIVE_ORDER_OUTPUT_FIELDS = (
    "present",
    *(f"order_type_{name}" for name in _ORDER_TYPES),
    *(f"time_in_force_{name}" for name in _TIME_IN_FORCE),
    *(f"status_{name}" for name in _ORDER_STATUSES),
    "requested_marked_notional_over_capital",
    "remaining_marked_notional_over_capital",
    "reduce_only",
    "submit_offset_fraction",
    "eligible_offset_fraction",
    "has_last_processed_index",
    "last_processed_offset_fraction",
    "has_trigger_index",
    "trigger_offset_fraction",
    "has_expiry_index",
    "expiry_offset_fraction",
    "has_limit_price",
    "limit_log_ratio_to_submission",
    "has_stop_price",
    "stop_log_ratio_to_submission",
    "has_submission_reference_price",
    "submission_log_ratio_to_mark",
)
_PORTFOLIO_OUTPUT_FIELDS = (
    "cash_over_initial_capital",
    "equity_over_initial_capital",
    "peak_equity_over_initial_capital",
    "max_drawdown",
    "turnover_total",
    "total_cost_over_initial_capital",
    "funding_pnl_over_initial_capital",
    "borrow_cost_over_initial_capital",
    "margin_used_over_initial_capital",
    "maintenance_margin_rate",
    "maintenance_requirement_over_initial_capital",
    "margin_deficit_over_initial_capital",
    "insolvent",
    *(f"termination_{name}" for name in _REASON_NAMES),
)
_ACCOUNT_OUTPUT_FIELDS = (
    "signed_marked_notional_over_initial_capital",
    "weight",
    "log_mark_relative_to_fit_start_mark",
    "log_contract_multiplier",
)
_CLOCK_OUTPUT_FIELDS = (
    "elapsed_actor_fraction",
    "remaining_actor_fraction",
    "elapsed_utc_horizon_fraction",
)
_OUTPUT_LAYOUT: dict[str, object] = {
    "account": list(_ACCOUNT_OUTPUT_FIELDS),
    "portfolio": list(_PORTFOLIO_OUTPUT_FIELDS),
    "risk": list(RISK_STATE_FIELDS),
    "active_orders": list(_ACTIVE_ORDER_OUTPUT_FIELDS),
    "clock": list(_CLOCK_OUTPUT_FIELDS),
    "order_type_codes": {name: index + 1 for index, name in enumerate(_ORDER_TYPES)},
    "time_in_force_codes": {
        name: index + 1 for index, name in enumerate(_TIME_IN_FORCE)
    },
    "order_status_codes": {
        name: index + 1 for index, name in enumerate(_ORDER_STATUSES)
    },
    "termination_reason_codes": {
        name: index for index, name in enumerate(_REASON_NAMES)
    },
}
_RAW_DTYPES = {
    "features": np.dtype(np.float64),
    "feature_available": np.dtype(np.int8),
    "feature_staleness": np.dtype(np.float64),
    "global_features": np.dtype(np.float64),
    "global_feature_available": np.dtype(np.int8),
    "account": np.dtype(np.float64),
    "portfolio": np.dtype(np.float64),
    "risk": np.dtype(np.float64),
    "active_orders": np.dtype(np.float64),
    "clock": np.dtype(np.int64),
    "terminal": np.dtype(np.int8),
}
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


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


def _native_int(value: object, *, field: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be a native integer")
    return value


def _datetime_ns(value: datetime) -> int:
    normalized = value.astimezone(UTC)
    elapsed = normalized - _UTC_EPOCH
    return (
        elapsed.days * 86_400 + elapsed.seconds
    ) * 1_000_000_000 + elapsed.microseconds * 1_000


def _native_timestamp_ns_after(
    start_ns: int, steps: int, interval_seconds: int | None
) -> int:
    """Exact fixed duration or UTC calendar steps, never an average month."""
    if interval_seconds is not None:
        return start_ns + steps * interval_seconds * 1_000_000_000
    seconds, remainder = divmod(start_ns, 1_000_000_000)
    if remainder or not -(2**63) < start_ns < 2**63:
        raise ValueError(
            "calendar month timestamp must be an exact finite UTC boundary"
        )
    try:
        start = _UTC_EPOCH + timedelta(seconds=seconds)
        end = _calendar_month_endpoint(start, steps)
    except (OverflowError, ValueError) as error:
        raise ValueError("invalid calendar month timestamp or step count") from error
    result = _datetime_ns(end)
    if not -(2**63) < result < 2**63:
        raise ValueError("calendar month timestamp exceeds finite nanoseconds")
    return result


def _validate_native_duration(
    start_ns: int,
    steps: int,
    horizon_seconds: int,
    interval_seconds: int | None,
    *,
    session_boundaries_ns: tuple[int, ...] = (),
) -> None:
    if type(session_boundaries_ns) is not tuple:
        raise ValueError("session boundaries must be an immutable tuple")
    if session_boundaries_ns:
        durations = _ordered_ns_durations(session_boundaries_ns)
        if (
            interval_seconds is not None
            or len(durations) != steps
            or session_boundaries_ns[0] != start_ns
            or any(x % 1_000_000_000 for x in session_boundaries_ns)
            or sum(durations) != horizon_seconds * 1_000_000_000
        ):
            raise ValueError("session boundaries differ from the native window")
        return
    if interval_seconds is not None:
        _native_int(interval_seconds, field="native_interval_seconds")
        if interval_seconds <= 0:
            raise ValueError("native interval must be positive")
    if horizon_seconds <= 0:
        raise ValueError("native horizon must be positive")
    if (
        _native_timestamp_ns_after(start_ns, steps, interval_seconds) - start_ns
        != horizon_seconds * 1_000_000_000
    ):
        raise ValueError("native horizon must match its index window")


def _session_clock_boundaries(bound: BoundObjectiveClock) -> tuple[int, ...]:
    clock = bound.clock
    return (
        clock.boundaries_ns if isinstance(clock, SessionFinancialClockContract) else ()
    )


def _session_clock_opens(bound: BoundObjectiveClock) -> tuple[int, ...]:
    clock = bound.clock
    return (
        clock.session_open_ns
        if isinstance(clock, SessionFinancialClockContract)
        else ()
    )


def _session_payload_opens(value: dict[str, object]) -> tuple[int, ...]:
    raw = value.get("session_open_ns")
    if type(raw) is not list or not raw or any(type(x) is not int for x in raw):
        raise ValueError("variable session payload requires native integer opens")
    return tuple(raw)


def _session_payload_boundaries(
    value: dict[str, object], schema: str
) -> tuple[int, ...]:
    if value.get("schema") != schema:
        return ()
    raw = value.get("session_boundaries_ns")
    if type(raw) is not list or not raw or any(type(x) is not int for x in raw):
        raise ValueError("session payload requires native integer boundaries")
    return tuple(raw)


def _dataset_timestamp_ns(env: SharedPortfolioGymEnv, index: int) -> int:
    return int(env.dataset.timestamps[index].astype("datetime64[ns]").astype(np.int64))


def _digest(value: object) -> str:
    return content_digest(value)


def _float32(values: np.ndarray, *, field: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{field} exceeds finite float32 range")
    return result


def _log_marked_notional(
    quantity: float, price: float, multiplier: float, capital: float, *, field: str
) -> float:
    if quantity == 0.0:
        return 0.0
    log_magnitude = (
        math.log(abs(quantity))
        + math.log(price)
        + math.log(multiplier)
        - math.log(capital)
    )
    if log_magnitude > math.log(_FLOAT32_MAX):
        raise ValueError(f"{field} exceeds finite float32 range")
    magnitude = math.exp(log_magnitude)
    if not math.isfinite(magnitude):
        raise ValueError(f"{field} is not finite")
    return math.copysign(magnitude, quantity)


def _fit_start_log_marks(dataset: MarketDataset, index: int) -> tuple[float, ...]:
    """Return the log mark of the first actor row, observable at that row.

    The account mark channel is ``log(mark_t) - log(mark_fit_start)``. Its
    anchor row is never after any decision row the transform serves: training
    decisions start there and forward runtimes start at or after the training
    stop, so the channel is point-in-time for every observation.
    """

    marks = np.asarray(dataset.resolved_array("mark_price")[index], dtype=np.float64)
    if (
        marks.shape != (dataset.n_symbols,)
        or not np.isfinite(marks).all()
        or np.any(marks <= 0.0)
    ):
        raise ValueError("fit-start mark prices must be finite and positive")
    return tuple(math.log(float(mark)) for mark in marks)


def _risk_payload(config: PreTradeRiskConfig) -> dict[str, object]:
    return asdict(config)


def _execution_context_payload(
    cost_payload: dict[str, object], margin_schedule_digest: str | None
) -> dict[str, object]:
    if margin_schedule_digest is None:
        return cost_payload
    require_sha256(margin_schedule_digest, field="margin schedule digest")
    return {
        "schema_version": "tiered_portfolio_execution_context_v1",
        "execution_cost": cost_payload,
        "margin_schedule_digest": margin_schedule_digest,
    }


def _execution_payload(
    config: ExecutionCostConfig, *, margin_schedule_digest: str | None = None
) -> dict[str, object]:
    return _execution_context_payload(asdict(config), margin_schedule_digest)


def _matches_output_layout(value: object) -> bool:
    try:
        return canonical_json_bytes(value) == canonical_json_bytes(_OUTPUT_LAYOUT)
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class PortfolioObservationRuntimeBinding:
    """Bind frozen training statistics to a compatible forward environment."""

    transform_digest: str
    training_bound_digest: str
    runtime_bound_digest: str
    runtime_start_index: int
    runtime_stop_index: int
    runtime_agent_stop_index: int
    runtime_start_ns: int
    runtime_horizon_seconds: int
    native_interval_seconds: int | None
    session_boundaries_ns: tuple[int, ...] = ()
    session_open_ns: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "transform_digest",
            "training_bound_digest",
            "runtime_bound_digest",
        ):
            require_sha256(getattr(self, name), field=name)
        for name in (
            "runtime_start_index",
            "runtime_stop_index",
            "runtime_agent_stop_index",
            "runtime_start_ns",
            "runtime_horizon_seconds",
        ):
            _native_int(getattr(self, name), field=name)
        if not (
            0
            <= self.runtime_start_index
            < self.runtime_agent_stop_index
            <= self.runtime_stop_index
        ):
            raise ValueError("runtime actor window is inconsistent")
        _validate_native_duration(
            self.runtime_start_ns,
            self.runtime_stop_index - self.runtime_start_index,
            self.runtime_horizon_seconds,
            self.native_interval_seconds,
            session_boundaries_ns=self.session_boundaries_ns,
        )
        if type(self.session_open_ns) is not tuple:
            raise ValueError("session opens must be an immutable tuple")
        if self.session_open_ns:
            _require_session_open_grid(self.session_boundaries_ns, self.session_open_ns)

    @property
    def digest(self) -> str:
        return content_digest(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": (
                _VARIABLE_SESSION_RUNTIME_BINDING_SCHEMA
                if self.session_open_ns
                else _SESSION_RUNTIME_BINDING_SCHEMA
                if self.session_boundaries_ns
                else _MONTH_RUNTIME_BINDING_SCHEMA
                if self.native_interval_seconds is None
                else PORTFOLIO_OBSERVATION_RUNTIME_BINDING_SCHEMA
            ),
            "transform_digest": self.transform_digest,
            "training_bound_digest": self.training_bound_digest,
            "runtime_bound_digest": self.runtime_bound_digest,
            "runtime_start_index": self.runtime_start_index,
            "runtime_stop_index": self.runtime_stop_index,
            "runtime_agent_stop_index": self.runtime_agent_stop_index,
            "runtime_start_ns": self.runtime_start_ns,
            "runtime_horizon_seconds": self.runtime_horizon_seconds,
            "native_interval_seconds": self.native_interval_seconds,
            **(
                {"session_boundaries_ns": list(self.session_boundaries_ns)}
                if self.session_boundaries_ns
                else {}
            ),
            **(
                {"session_open_ns": list(self.session_open_ns)}
                if self.session_open_ns
                else {}
            ),
        }

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> PortfolioObservationRuntimeBinding:
        keys = {
            "schema",
            "transform_digest",
            "training_bound_digest",
            "runtime_bound_digest",
            "runtime_start_index",
            "runtime_stop_index",
            "runtime_agent_stop_index",
            "runtime_start_ns",
            "runtime_horizon_seconds",
            "native_interval_seconds",
        }
        if isinstance(value, dict) and value.get("schema") in (
            _SESSION_RUNTIME_BINDING_SCHEMA,
            _VARIABLE_SESSION_RUNTIME_BINDING_SCHEMA,
        ):
            keys.add("session_boundaries_ns")
            if value.get("schema") == _VARIABLE_SESSION_RUNTIME_BINDING_SCHEMA:
                keys.add("session_open_ns")
        if not isinstance(value, dict) or set(value) != keys:
            raise ValueError("runtime binding payload has missing or extra fields")
        require_sha256(expected_digest, field="expected_digest")
        try:
            payload_digest = content_digest(value)
        except (TypeError, ValueError) as error:
            raise ValueError("runtime binding payload is not canonical JSON") from error
        if payload_digest != expected_digest:
            raise ValueError("runtime binding payload digest differs")
        variable = value["schema"] == _VARIABLE_SESSION_RUNTIME_BINDING_SCHEMA
        session_opens = _session_payload_opens(value) if variable else ()
        session_boundaries = _session_payload_boundaries(
            value,
            _VARIABLE_SESSION_RUNTIME_BINDING_SCHEMA
            if variable
            else _SESSION_RUNTIME_BINDING_SCHEMA,
        )
        expected_schema = (
            _VARIABLE_SESSION_RUNTIME_BINDING_SCHEMA
            if session_opens
            else _SESSION_RUNTIME_BINDING_SCHEMA
            if session_boundaries
            else _MONTH_RUNTIME_BINDING_SCHEMA
            if value["native_interval_seconds"] is None
            else PORTFOLIO_OBSERVATION_RUNTIME_BINDING_SCHEMA
        )
        if value["schema"] != expected_schema:
            raise ValueError("runtime binding payload schema differs")
        return cls(
            transform_digest=value["transform_digest"],
            training_bound_digest=value["training_bound_digest"],
            runtime_bound_digest=value["runtime_bound_digest"],
            runtime_start_index=value["runtime_start_index"],
            runtime_stop_index=value["runtime_stop_index"],
            runtime_agent_stop_index=value["runtime_agent_stop_index"],
            runtime_start_ns=value["runtime_start_ns"],
            runtime_horizon_seconds=value["runtime_horizon_seconds"],
            native_interval_seconds=value["native_interval_seconds"],
            session_boundaries_ns=session_boundaries,
            session_open_ns=session_opens,
        )

    @classmethod
    def create(
        cls,
        transform: PortfolioObservationTransform,
        training_bound: BoundObjectiveClock,
        runtime_env: SharedPortfolioGymEnv,
    ) -> PortfolioObservationRuntimeBinding:
        if not isinstance(transform, PortfolioObservationTransform):
            raise TypeError("transform must be a PortfolioObservationTransform")
        if not isinstance(training_bound, BoundObjectiveClock):
            raise TypeError("training_bound must be a BoundObjectiveClock")
        if not isinstance(runtime_env, SharedPortfolioGymEnv):
            raise TypeError("runtime_env must be a SharedPortfolioGymEnv")

        if (
            training_bound.digest != transform.bound_digest
            or training_bound.objective.digest != transform.objective_digest
            or training_bound.clock.digest != transform.clock_digest
            or _datetime_ns(training_bound.objective.evaluation_start)
            != transform.objective_start_ns
            or training_bound.clock.economic_horizon_seconds
            != transform.economic_horizon_seconds
            or training_bound.clock.decision_interval_seconds
            != transform.native_interval_seconds
            or transform.stop_index >= runtime_env.dataset.n_bars
            or _datetime_ns(training_bound.objective.evaluation_start)
            != _dataset_timestamp_ns(runtime_env, transform.start_index)
            or _datetime_ns(training_bound.objective.evaluation_stop_exclusive)
            != _dataset_timestamp_ns(runtime_env, transform.stop_index)
            or transform.agent_stop_index
            != transform.stop_index - runtime_env.execution_cost.order_latency_bars - 1
        ):
            raise ValueError("training bound differs from the fitted transform")

        training_session = _session_clock_boundaries(training_bound)
        runtime_session = _session_clock_boundaries(runtime_env.bound)
        if transform.session_boundaries_ns != training_session or bool(
            training_session
        ) != bool(runtime_session):
            raise ValueError("session runtime mode or training boundaries differ")
        training_opens = _session_clock_opens(training_bound)
        runtime_opens = _session_clock_opens(runtime_env.bound)
        if transform.session_open_ns != training_opens or bool(training_opens) != bool(
            runtime_opens
        ):
            raise ValueError("variable session runtime mode or training opens differ")
        if training_session:
            runtime_env._validate_native_learning_window()
            timestamps = runtime_env.dataset.timestamps[
                transform.start_index : transform.stop_index + 1
            ].astype("datetime64[ns]")
            actual_training = tuple(int(x) for x in timestamps.view(np.int64))
            if actual_training != training_session:
                raise ValueError(
                    "session training boundaries differ from the runtime Dataset"
                )
            if training_opens:
                opens = runtime_env.dataset.session_open_at
                if (
                    opens is None
                    or tuple(
                        int(x)
                        for x in opens[
                            transform.start_index : transform.stop_index + 1
                        ].view(np.int64)
                    )
                    != training_opens
                ):
                    raise ValueError(
                        "session training opens differ from the runtime Dataset"
                    )
        if transform.native_fixed_linear_carry != runtime_env.native_fixed_linear_carry:
            raise ValueError(
                "native fixed linear carry runtime mode differs from training"
            )
        if (
            transform.native_calendar_month_linear_carry
            != runtime_env.native_calendar_month_linear_carry
        ):
            raise ValueError(
                "native calendar month linear carry runtime mode differs from training"
            )
        if (
            transform.native_session_linear_carry
            != runtime_env.native_session_linear_carry
        ):
            raise ValueError(
                "native session linear carry runtime mode differs from training"
            )
        if transform.native_fixed_linear_carry:
            runtime_env._validate_native_learning_window()
        if transform.native_interval_seconds is None and not training_session:
            runtime_env._validate_native_learning_window()
            if not runtime_env.dataset.native_calendar_month:
                raise ValueError(
                    "calendar month runtime requires a native calendar month Dataset"
                )

        training_objective = training_bound.objective.payload()
        runtime_objective = runtime_env.bound.objective.payload()
        for key in ("evaluation_start", "evaluation_stop_exclusive"):
            training_objective.pop(key)
            runtime_objective.pop(key)
        if canonical_json_bytes(training_objective) != canonical_json_bytes(
            runtime_objective
        ):
            raise ValueError("runtime objective semantics differ from training")

        training_clock = training_bound.clock.payload()
        runtime_clock = runtime_env.bound.clock.payload()
        training_clock.pop("economic_horizon_seconds")
        runtime_clock.pop("economic_horizon_seconds")
        training_clock.pop("economic_horizon_months", None)
        runtime_clock.pop("economic_horizon_months", None)
        training_clock.pop("boundaries_ns", None)
        runtime_clock.pop("boundaries_ns", None)
        training_clock.pop("session_open_ns", None)
        runtime_clock.pop("session_open_ns", None)
        if canonical_json_bytes(training_clock) != canonical_json_bytes(runtime_clock):
            raise ValueError("runtime clock semantics differ from training")

        profile_digest = (
            None
            if runtime_env.market_order_profile is None
            else runtime_env.market_order_profile.digest
        )
        if (
            not 0
            <= runtime_env.start_index
            < runtime_env.stop_index
            < runtime_env.dataset.n_bars
            or runtime_env.dataset.dataset_id != transform.source_dataset_id
            or tuple(runtime_env.dataset.symbols) != transform.symbols
            or tuple(runtime_env.dataset.feature_names) != transform.feature_names
            or tuple(runtime_env.dataset.global_feature_names)
            != transform.global_feature_names
            or runtime_env.initial_capital != transform.initial_capital
            or _datetime_ns(runtime_env.bound.objective.evaluation_start)
            != _dataset_timestamp_ns(runtime_env, runtime_env.start_index)
            or _datetime_ns(runtime_env.bound.objective.evaluation_stop_exclusive)
            != _dataset_timestamp_ns(runtime_env, runtime_env.stop_index)
            or runtime_env.bound.clock.decision_interval_seconds
            != transform.native_interval_seconds
            or _digest(_risk_payload(runtime_env.risk_config))
            != transform.risk_config_digest
            or _digest(
                _execution_payload(
                    runtime_env.execution_cost,
                    margin_schedule_digest=runtime_env.margin_schedule_digest,
                )
            )
            != transform.execution_config_digest
            or profile_digest != transform.market_order_profile_digest
        ):
            raise ValueError("runtime environment differs from fitted context")
        runtime_env._require_margin_schedule_binding()
        if runtime_env.start_index < transform.stop_index:
            raise ValueError("runtime must begin at or after the training stop")

        transform.local_normalizer.validate_training_scope(
            runtime_env.dataset,
            tuple(range(runtime_env.dataset.n_symbols)),
            transform.start_index,
            transform.agent_stop_index,
        )
        transform.validate_reference_marks(runtime_env.dataset)
        runtime_agent_stop = (
            runtime_env.stop_index - runtime_env.execution_cost.order_latency_bars - 1
        )
        return cls(
            transform_digest=transform.digest,
            training_bound_digest=training_bound.digest,
            runtime_bound_digest=runtime_env.bound.digest,
            runtime_start_index=runtime_env.start_index,
            runtime_stop_index=runtime_env.stop_index,
            runtime_agent_stop_index=runtime_agent_stop,
            runtime_start_ns=_datetime_ns(runtime_env.bound.objective.evaluation_start),
            runtime_horizon_seconds=runtime_env.bound.clock.economic_horizon_seconds,
            native_interval_seconds=runtime_env.bound.clock.decision_interval_seconds,
            session_boundaries_ns=runtime_session,
            session_open_ns=runtime_opens,
        )

    def validate_environment(
        self,
        transform: PortfolioObservationTransform,
        training_bound: BoundObjectiveClock,
        runtime_env: SharedPortfolioGymEnv,
    ) -> None:
        expected = type(self).create(transform, training_bound, runtime_env)
        window_fields = (
            "runtime_start_index",
            "runtime_stop_index",
            "runtime_agent_stop_index",
            "runtime_start_ns",
            "runtime_horizon_seconds",
        )
        if any(
            getattr(self, name) != getattr(expected, name) for name in window_fields
        ):
            raise ValueError("runtime window differs from the serialized binding")
        if self != expected:
            raise ValueError("runtime binding differs from current transform context")


@dataclass(frozen=True, slots=True)
class PortfolioScenarioObservationRuntimeBindingV2:
    """Retain the distinct fit and runtime identities for scenario inference."""

    training_context_sha256: str
    transform_digest: str
    checkpoint_sha256: str
    scenario_sha256: str
    scenario_inference_source_sha256: str
    base_execution_policy_digest: str
    training_execution_config_digest: str
    runtime_execution_policy_digest: str
    training_bound_digest: str
    runtime_bound_digest: str
    dataset_id: str
    training_start_index: int
    training_stop_index: int
    training_agent_stop_index: int
    runtime_start_index: int
    runtime_stop_index: int
    runtime_agent_stop_index: int
    runtime_start_ns: int
    runtime_horizon_seconds: int
    native_interval_seconds: int
    schema_version: str = PORTFOLIO_SCENARIO_OBSERVATION_RUNTIME_BINDING_SCHEMA

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not str
            or self.schema_version
            != PORTFOLIO_SCENARIO_OBSERVATION_RUNTIME_BINDING_SCHEMA
        ):
            raise ValueError("scenario runtime binding schema is unsupported")
        for name in (
            "training_context_sha256",
            "transform_digest",
            "checkpoint_sha256",
            "scenario_sha256",
            "scenario_inference_source_sha256",
            "base_execution_policy_digest",
            "training_execution_config_digest",
            "runtime_execution_policy_digest",
            "training_bound_digest",
            "runtime_bound_digest",
            "dataset_id",
        ):
            require_sha256(getattr(self, name), field=name)
        for name in (
            "training_start_index",
            "training_stop_index",
            "training_agent_stop_index",
            "runtime_start_index",
            "runtime_stop_index",
            "runtime_agent_stop_index",
            "runtime_start_ns",
            "runtime_horizon_seconds",
            "native_interval_seconds",
        ):
            _native_int(getattr(self, name), field=name)
        if not (
            0
            <= self.training_start_index
            < self.training_agent_stop_index
            <= self.training_stop_index
            <= self.runtime_start_index
            < self.runtime_agent_stop_index
            <= self.runtime_stop_index
        ):
            raise ValueError("scenario runtime binding windows are inconsistent")
        if self.runtime_horizon_seconds <= 0 or self.native_interval_seconds <= 0:
            raise ValueError("scenario runtime horizon and cadence must be positive")
        if (
            self.runtime_horizon_seconds
            != (self.runtime_stop_index - self.runtime_start_index)
            * self.native_interval_seconds
        ):
            raise ValueError("scenario runtime horizon differs from its index window")

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": self.schema_version,
            "training_context_sha256": self.training_context_sha256,
            "transform_digest": self.transform_digest,
            "checkpoint_sha256": self.checkpoint_sha256,
            "scenario_sha256": self.scenario_sha256,
            "scenario_inference_source_sha256": self.scenario_inference_source_sha256,
            "base_execution_policy_digest": self.base_execution_policy_digest,
            "training_execution_config_digest": self.training_execution_config_digest,
            "runtime_execution_policy_digest": self.runtime_execution_policy_digest,
            "training_bound_digest": self.training_bound_digest,
            "runtime_bound_digest": self.runtime_bound_digest,
            "dataset_id": self.dataset_id,
            "training_start_index": self.training_start_index,
            "training_stop_index": self.training_stop_index,
            "training_agent_stop_index": self.training_agent_stop_index,
            "runtime_start_index": self.runtime_start_index,
            "runtime_stop_index": self.runtime_stop_index,
            "runtime_agent_stop_index": self.runtime_agent_stop_index,
            "runtime_start_ns": self.runtime_start_ns,
            "runtime_horizon_seconds": self.runtime_horizon_seconds,
            "native_interval_seconds": self.native_interval_seconds,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.to_payload())


def verify_portfolio_scenario_observation_runtime_binding_v2_bytes(
    raw: bytes,
    *,
    expected: PortfolioScenarioObservationRuntimeBindingV2,
    expected_digest: str,
) -> PortfolioScenarioObservationRuntimeBindingV2:
    """Verify canonical bytes against an externally pinned typed binding."""

    if type(raw) is not bytes:
        raise TypeError("raw must be bytes")
    if type(expected) is not PortfolioScenarioObservationRuntimeBindingV2:
        raise TypeError("expected must be PortfolioScenarioObservationRuntimeBindingV2")
    require_sha256(expected_digest, field="expected_digest")
    if expected.digest != expected_digest:
        raise ValueError("expected digest differs from typed scenario binding")
    if raw != canonical_json_bytes(expected.to_payload()):
        raise ValueError("scenario runtime binding bytes differ from expected")
    return expected


_ObservationRuntimeBinding = (
    PortfolioObservationRuntimeBinding | PortfolioScenarioObservationRuntimeBindingV2
)


@dataclass(frozen=True, slots=True)
class PortfolioObservationTransform:
    """Frozen preprocessing parameters bound to one Gym input context."""

    source_dataset_id: str
    symbols: tuple[str, ...]
    feature_names: tuple[str, ...]
    global_feature_names: tuple[str, ...]
    start_index: int
    stop_index: int
    agent_stop_index: int
    initial_capital: float
    bound_digest: str
    objective_digest: str
    clock_digest: str
    objective_start_ns: int
    economic_horizon_seconds: int
    native_interval_seconds: int | None
    risk_config_digest: str
    execution_config_digest: str
    market_order_profile_digest: str | None
    local_normalizer: PPOFeatureNormalizer
    global_mean: tuple[float, ...]
    global_scale: tuple[float, ...]
    global_usable_counts: tuple[int, ...]
    reference_log_mark: tuple[float, ...]
    native_fixed_linear_carry: bool = False
    session_boundaries_ns: tuple[int, ...] = ()
    native_calendar_month_linear_carry: bool = False
    native_session_linear_carry: bool = False
    session_open_ns: tuple[int, ...] = ()
    _session_digest: str | None = dataclass_field(
        init=False, repr=False, compare=False, default=None
    )

    def __post_init__(self) -> None:
        symbols = tuple(self.symbols)
        features = tuple(self.feature_names)
        globals_ = tuple(self.global_feature_names)
        if (
            not symbols
            or len(set(symbols)) != len(symbols)
            or any(not isinstance(value, str) or not value for value in symbols)
        ):
            raise ValueError("symbols must be an ordered unique non-empty tuple")
        if len(set(features)) != len(features) or any(
            not isinstance(value, str) or not value for value in features
        ):
            raise ValueError("feature_names must be ordered unique names")
        if len(set(globals_)) != len(globals_) or any(
            not isinstance(value, str) or not value for value in globals_
        ):
            raise ValueError("global_feature_names must be ordered unique names")
        for name in ("start_index", "stop_index", "agent_stop_index"):
            _native_int(getattr(self, name), field=name)
        for name in (
            "objective_start_ns",
            "economic_horizon_seconds",
        ):
            _native_int(getattr(self, name), field=name)
        if not 0 <= self.start_index < self.agent_stop_index <= self.stop_index:
            raise ValueError("training and decision scopes are inconsistent")
        _validate_native_duration(
            self.objective_start_ns,
            self.stop_index - self.start_index,
            self.economic_horizon_seconds,
            self.native_interval_seconds,
            session_boundaries_ns=self.session_boundaries_ns,
        )
        if type(self.session_open_ns) is not tuple:
            raise ValueError("session opens must be an immutable tuple")
        if self.session_open_ns:
            _require_session_open_grid(self.session_boundaries_ns, self.session_open_ns)
        if type(self.native_fixed_linear_carry) is not bool:
            raise ValueError("native_fixed_linear_carry must be boolean")
        if self.native_fixed_linear_carry and (
            self.native_interval_seconds not in (3 * 86400, 7 * 86400)
            or self.agent_stop_index != self.stop_index - 1
        ):
            raise ValueError(
                "native fixed linear carry transform requires its fixed cadence and terminal reserve"
            )
        if type(self.native_calendar_month_linear_carry) is not bool:
            raise ValueError("native_calendar_month_linear_carry must be boolean")
        if self.native_calendar_month_linear_carry and (
            self.native_fixed_linear_carry
            or self.native_interval_seconds is not None
            or self.session_boundaries_ns
            or self.agent_stop_index != self.stop_index - 1
            or self.market_order_profile_digest is not None
        ):
            raise ValueError(
                "native calendar month linear carry transform requires its calendar cadence, terminal reserve and no profile"
            )
        if type(self.native_session_linear_carry) is not bool:
            raise ValueError("native_session_linear_carry must be boolean")
        if self.native_session_linear_carry and (
            self.native_fixed_linear_carry
            or self.native_calendar_month_linear_carry
            or not self.session_boundaries_ns
            or self.native_interval_seconds is not None
            or self.agent_stop_index != self.stop_index - 1
            or self.market_order_profile_digest is not None
        ):
            raise ValueError(
                "native session linear carry transform requires its session cadence, terminal reserve and no profile"
            )
        capital = _finite_real(self.initial_capital, field="initial_capital")
        if capital <= 0.0:
            raise ValueError("initial_capital must be positive")
        if not isinstance(self.local_normalizer, PPOFeatureNormalizer):
            raise TypeError("local_normalizer must be a PPOFeatureNormalizer")
        if self.local_normalizer.source_dataset_id != self.source_dataset_id:
            raise ValueError("local normalizer Dataset binding differs")
        if self.local_normalizer.start_index != self.start_index or (
            self.local_normalizer.stop_index != self.agent_stop_index
        ):
            raise ValueError("local normalizer fit scope differs")
        if (
            self.local_normalizer.feature_names != features
            or self.local_normalizer.feature_indices != tuple(range(len(features)))
            or self.local_normalizer.fit_symbol_indices != tuple(range(len(symbols)))
        ):
            raise ValueError("local normalizer feature or symbol roster differs")
        n_globals = len(globals_)
        means = tuple(
            _finite_real(value, field="global_mean") for value in self.global_mean
        )
        scales = tuple(
            _finite_real(value, field="global_scale") for value in self.global_scale
        )
        counts = tuple(self.global_usable_counts)
        if not (len(means) == len(scales) == len(counts) == n_globals):
            raise ValueError("global fit statistics must match global feature names")
        if any(scale <= 0.0 for scale in scales):
            raise ValueError("global scales must be positive")
        if any(
            type(count) is not int
            or not 0 < count <= (self.agent_stop_index - self.start_index)
            for count in counts
        ):
            raise ValueError("global usable counts must be within the fit scope")
        reference_marks = tuple(
            _finite_real(value, field="reference_log_mark")
            for value in self.reference_log_mark
        )
        if len(reference_marks) != len(symbols):
            raise ValueError("reference log marks must match symbols")
        for name in (
            "bound_digest",
            "objective_digest",
            "clock_digest",
            "risk_config_digest",
            "execution_config_digest",
        ):
            require_sha256(getattr(self, name), field=name)
        require_sha256(self.source_dataset_id, field="source_dataset_id")
        if self.market_order_profile_digest is not None:
            require_sha256(
                self.market_order_profile_digest,
                field="market_order_profile_digest",
            )
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "feature_names", features)
        object.__setattr__(self, "global_feature_names", globals_)
        object.__setattr__(self, "initial_capital", capital)
        object.__setattr__(self, "global_mean", means)
        object.__setattr__(self, "global_scale", scales)
        object.__setattr__(self, "global_usable_counts", counts)
        object.__setattr__(self, "reference_log_mark", reference_marks)
        # The immutable session grid must not be rehashed on every decision.
        if self.session_boundaries_ns:
            object.__setattr__(
                self, "_session_digest", content_digest(self.to_payload())
            )

    @property
    def observation_keys(self) -> tuple[str, ...]:
        return PORTFOLIO_TRANSFORMED_OBSERVATION_KEYS

    @property
    def observation_space(self) -> spaces.Dict:
        n_symbols = len(self.symbols)
        n_features = len(self.feature_names)
        n_globals = len(self.global_feature_names)
        return spaces.Dict(
            OrderedDict(
                (
                    (
                        "features",
                        spaces.Box(
                            low=-np.inf,
                            high=np.inf,
                            shape=(n_symbols, n_features),
                            dtype=np.float32,
                        ),
                    ),
                    (
                        "feature_available",
                        spaces.MultiBinary((n_symbols, n_features)),
                    ),
                    (
                        "feature_staleness",
                        spaces.Box(
                            0.0, 1.0, shape=(n_symbols, n_features), dtype=np.float32
                        ),
                    ),
                    (
                        "global_features",
                        spaces.Box(
                            -np.inf, np.inf, shape=(n_globals,), dtype=np.float32
                        ),
                    ),
                    (
                        "global_feature_available",
                        spaces.MultiBinary((n_globals,)),
                    ),
                    (
                        "account",
                        spaces.Box(
                            -np.inf, np.inf, shape=(n_symbols, 4), dtype=np.float32
                        ),
                    ),
                    (
                        "portfolio",
                        spaces.Box(
                            -np.inf,
                            np.inf,
                            shape=(len(_PORTFOLIO_OUTPUT_FIELDS),),
                            dtype=np.float32,
                        ),
                    ),
                    (
                        "risk",
                        spaces.Box(
                            -np.inf,
                            np.inf,
                            shape=(len(RISK_STATE_FIELDS),),
                            dtype=np.float32,
                        ),
                    ),
                    (
                        "active_orders",
                        spaces.Box(
                            -np.inf,
                            np.inf,
                            shape=(n_symbols, len(_ACTIVE_ORDER_OUTPUT_FIELDS)),
                            dtype=np.float32,
                        ),
                    ),
                    ("clock", spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32)),
                    ("terminal", spaces.MultiBinary(1)),
                )
            )
        )

    @property
    def digest(self) -> str:
        """Bind the canonical serialized preprocessing parameters."""

        return self._session_digest or content_digest(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": (
                _VARIABLE_SESSION_CARRY_TRANSFORM_SCHEMA
                if self.session_open_ns and self.native_session_linear_carry
                else _VARIABLE_SESSION_TRANSFORM_SCHEMA
                if self.session_open_ns
                else _SESSION_CARRY_TRANSFORM_SCHEMA
                if self.native_session_linear_carry
                else _SESSION_TRANSFORM_SCHEMA
                if self.session_boundaries_ns
                else _MONTH_CARRY_TRANSFORM_SCHEMA
                if self.native_calendar_month_linear_carry
                else _MONTH_TRANSFORM_SCHEMA
                if self.native_interval_seconds is None
                else _CARRY_TRANSFORM_SCHEMA
                if self.native_fixed_linear_carry
                else PORTFOLIO_OBSERVATION_TRANSFORM_SCHEMA
            ),
            "input_schema": PORTFOLIO_GYM_OBSERVATION_SCHEMA,
            "output_schema": PORTFOLIO_TRANSFORMED_OBSERVATION_SCHEMA,
            "output_keys": list(self.observation_keys),
            "output_layout": deepcopy(_OUTPUT_LAYOUT),
            "source_dataset_id": self.source_dataset_id,
            "symbols": list(self.symbols),
            "feature_names": list(self.feature_names),
            "global_feature_names": list(self.global_feature_names),
            "start_index": self.start_index,
            "stop_index": self.stop_index,
            "agent_stop_index": self.agent_stop_index,
            "initial_capital": self.initial_capital,
            "bound_digest": self.bound_digest,
            "objective_digest": self.objective_digest,
            "clock_digest": self.clock_digest,
            "objective_start_ns": self.objective_start_ns,
            "economic_horizon_seconds": self.economic_horizon_seconds,
            "native_interval_seconds": self.native_interval_seconds,
            "risk_config_digest": self.risk_config_digest,
            "execution_config_digest": self.execution_config_digest,
            "market_order_profile_digest": self.market_order_profile_digest,
            "local_normalizer": self.local_normalizer.to_payload(),
            "global_mean": list(self.global_mean),
            "global_scale": list(self.global_scale),
            "global_usable_counts": list(self.global_usable_counts),
            "reference_log_mark": list(self.reference_log_mark),
            **(
                {"session_boundaries_ns": list(self.session_boundaries_ns)}
                if self.session_boundaries_ns
                else {}
            ),
            **(
                {"session_open_ns": list(self.session_open_ns)}
                if self.session_open_ns
                else {}
            ),
        }

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> PortfolioObservationTransform:
        keys = {
            "schema",
            "input_schema",
            "output_schema",
            "output_keys",
            "output_layout",
            "source_dataset_id",
            "symbols",
            "feature_names",
            "global_feature_names",
            "start_index",
            "stop_index",
            "agent_stop_index",
            "initial_capital",
            "bound_digest",
            "objective_digest",
            "clock_digest",
            "objective_start_ns",
            "economic_horizon_seconds",
            "native_interval_seconds",
            "risk_config_digest",
            "execution_config_digest",
            "market_order_profile_digest",
            "local_normalizer",
            "global_mean",
            "global_scale",
            "global_usable_counts",
            "reference_log_mark",
        }
        if isinstance(value, dict) and (
            value.get("schema") in _LEGACY_TRANSFORM_SCHEMAS
            or value.get("output_schema") == _LEGACY_TRANSFORMED_OBSERVATION_SCHEMA
        ):
            raise ValueError(
                "legacy observation transform is refused: its account mark "
                "channel was centred on the full actor-fit-window mean log mark, "
                "which leaks future prices into training observations; refit the "
                "transform and retrain the policy"
            )
        if isinstance(value, dict) and value.get("schema") in (
            _SESSION_TRANSFORM_SCHEMA,
            _SESSION_CARRY_TRANSFORM_SCHEMA,
            *_VARIABLE_SESSION_TRANSFORM_SCHEMAS,
        ):
            keys.add("session_boundaries_ns")
            if value.get("schema") in _VARIABLE_SESSION_TRANSFORM_SCHEMAS:
                keys.add("session_open_ns")
        if not isinstance(value, dict) or set(value) != keys:
            raise ValueError("transform payload has missing or extra fields")
        require_sha256(expected_digest, field="expected_digest")
        try:
            payload_digest = content_digest(value)
        except (TypeError, ValueError) as error:
            raise ValueError("transform payload is not canonical JSON") from error
        if payload_digest != expected_digest:
            raise ValueError("transform payload digest differs from expected_digest")
        native_fixed_linear_carry = value["schema"] == _CARRY_TRANSFORM_SCHEMA
        native_calendar_month_linear_carry = (
            value["schema"] == _MONTH_CARRY_TRANSFORM_SCHEMA
        )
        native_session_linear_carry = value["schema"] in (
            _SESSION_CARRY_TRANSFORM_SCHEMA,
            _VARIABLE_SESSION_CARRY_TRANSFORM_SCHEMA,
        )
        variable = value["schema"] in _VARIABLE_SESSION_TRANSFORM_SCHEMAS
        session_opens = _session_payload_opens(value) if variable else ()
        session_schema = (
            (
                _VARIABLE_SESSION_CARRY_TRANSFORM_SCHEMA
                if native_session_linear_carry
                else _VARIABLE_SESSION_TRANSFORM_SCHEMA
            )
            if variable
            else (
                _SESSION_CARRY_TRANSFORM_SCHEMA
                if native_session_linear_carry
                else _SESSION_TRANSFORM_SCHEMA
            )
        )
        session_boundaries = _session_payload_boundaries(value, session_schema)
        expected_schema = (
            session_schema
            if session_opens
            else _SESSION_CARRY_TRANSFORM_SCHEMA
            if native_session_linear_carry
            else _SESSION_TRANSFORM_SCHEMA
            if session_boundaries
            else _MONTH_CARRY_TRANSFORM_SCHEMA
            if native_calendar_month_linear_carry
            else _MONTH_TRANSFORM_SCHEMA
            if value["native_interval_seconds"] is None
            else _CARRY_TRANSFORM_SCHEMA
            if native_fixed_linear_carry
            else PORTFOLIO_OBSERVATION_TRANSFORM_SCHEMA
        )
        if (
            value["schema"] != expected_schema
            or value["input_schema"] != PORTFOLIO_GYM_OBSERVATION_SCHEMA
            or value["output_schema"] != PORTFOLIO_TRANSFORMED_OBSERVATION_SCHEMA
            or value["output_keys"] != list(PORTFOLIO_TRANSFORMED_OBSERVATION_KEYS)
            or not _matches_output_layout(value["output_layout"])
        ):
            raise ValueError("transform payload schema or field layout differs")
        sequence_keys = (
            "symbols",
            "feature_names",
            "global_feature_names",
            "global_mean",
            "global_scale",
            "global_usable_counts",
            "reference_log_mark",
        )
        if any(type(value[key]) is not list for key in sequence_keys):
            raise ValueError("transform sequences must be JSON arrays")
        try:
            normalizer = PPOFeatureNormalizer.from_payload(value["local_normalizer"])
            return cls(
                source_dataset_id=value["source_dataset_id"],
                symbols=tuple(value["symbols"]),
                feature_names=tuple(value["feature_names"]),
                global_feature_names=tuple(value["global_feature_names"]),
                start_index=value["start_index"],
                stop_index=value["stop_index"],
                agent_stop_index=value["agent_stop_index"],
                initial_capital=value["initial_capital"],
                bound_digest=value["bound_digest"],
                objective_digest=value["objective_digest"],
                clock_digest=value["clock_digest"],
                objective_start_ns=value["objective_start_ns"],
                economic_horizon_seconds=value["economic_horizon_seconds"],
                native_interval_seconds=value["native_interval_seconds"],
                risk_config_digest=value["risk_config_digest"],
                execution_config_digest=value["execution_config_digest"],
                market_order_profile_digest=value["market_order_profile_digest"],
                local_normalizer=normalizer,
                global_mean=tuple(value["global_mean"]),
                global_scale=tuple(value["global_scale"]),
                global_usable_counts=tuple(value["global_usable_counts"]),
                reference_log_mark=tuple(value["reference_log_mark"]),
                native_fixed_linear_carry=native_fixed_linear_carry,
                session_boundaries_ns=session_boundaries,
                session_open_ns=session_opens,
                native_calendar_month_linear_carry=native_calendar_month_linear_carry,
                native_session_linear_carry=native_session_linear_carry,
            )
        except (TypeError, OverflowError) as error:
            raise ValueError("invalid transform metadata") from error

    def validate_environment(self, env: SharedPortfolioGymEnv) -> None:
        if not isinstance(env, SharedPortfolioGymEnv):
            raise TypeError("environment must be SharedPortfolioGymEnv")
        env._require_margin_schedule_binding()
        if self.session_boundaries_ns != _session_clock_boundaries(env.bound):
            raise ValueError("session transform boundaries differ from the environment")
        if self.session_open_ns != _session_clock_opens(env.bound):
            raise ValueError(
                "variable session transform opens differ from the environment"
            )
        if self.session_boundaries_ns:
            env._validate_native_learning_window()
        if self.native_fixed_linear_carry != env.native_fixed_linear_carry:
            raise ValueError(
                "native fixed linear carry transform mode differs from environment"
            )
        if (
            self.native_calendar_month_linear_carry
            != env.native_calendar_month_linear_carry
        ):
            raise ValueError(
                "native calendar month linear carry transform mode differs from environment"
            )
        if self.native_session_linear_carry != env.native_session_linear_carry:
            raise ValueError(
                "native session linear carry transform mode differs from environment"
            )
        if self.native_fixed_linear_carry:
            env._validate_native_learning_window()
        if self.native_interval_seconds is None and not self.session_boundaries_ns:
            env._validate_native_learning_window()
            if not env.dataset.native_calendar_month:
                raise ValueError(
                    "calendar month transform requires a native calendar month Dataset"
                )
        expected_agent_stop = env.stop_index - env.execution_cost.order_latency_bars - 1
        profile_digest = (
            None
            if env.market_order_profile is None
            else env.market_order_profile.digest
        )
        if (
            env.dataset.dataset_id != self.source_dataset_id
            or tuple(env.dataset.symbols) != self.symbols
            or tuple(env.dataset.feature_names) != self.feature_names
            or tuple(env.dataset.global_feature_names) != self.global_feature_names
            or env.start_index != self.start_index
            or env.stop_index != self.stop_index
            or expected_agent_stop != self.agent_stop_index
            or env.initial_capital != self.initial_capital
            or env.bound.digest != self.bound_digest
            or env.bound.objective.digest != self.objective_digest
            or env.bound.clock.digest != self.clock_digest
            or _datetime_ns(env.bound.objective.evaluation_start)
            != self.objective_start_ns
            or env.bound.clock.economic_horizon_seconds != self.economic_horizon_seconds
            or env.bound.clock.decision_interval_seconds != self.native_interval_seconds
            or _digest(_risk_payload(env.risk_config)) != self.risk_config_digest
            or _digest(
                _execution_payload(
                    env.execution_cost,
                    margin_schedule_digest=env.margin_schedule_digest,
                )
            )
            != self.execution_config_digest
            or profile_digest != self.market_order_profile_digest
        ):
            raise ValueError("transform context differs from the Gym environment")
        self.local_normalizer.validate_training_scope(
            env.dataset,
            tuple(range(env.dataset.n_symbols)),
            self.start_index,
            self.agent_stop_index,
        )
        self.validate_reference_marks(env.dataset)

    def validate_reference_marks(self, dataset: MarketDataset) -> None:
        """Require the serialized anchor to be the Dataset's fit-start mark."""

        if dataset.dataset_id != self.source_dataset_id:
            raise ValueError("reference log mark Dataset binding differs")
        if self.reference_log_mark != _fit_start_log_marks(dataset, self.start_index):
            raise ValueError("reference log mark differs from the fit-start mark")

    def transform_observation(
        self,
        raw: object,
        *,
        runtime_binding: PortfolioObservationRuntimeBinding | None = None,
    ) -> dict[str, np.ndarray]:
        """Transform one raw observation with frozen preprocessing parameters.

        A supplied runtime binding must already have been validated against
        this transform, its typed training bound, and the actual runtime
        environment with ``create`` or ``validate_environment``. This method
        sees only the raw observation and cannot validate that environment
        context; ``PortfolioGymObservationWrapper`` performs that validation.
        """
        if runtime_binding is not None:
            if not isinstance(runtime_binding, PortfolioObservationRuntimeBinding):
                raise TypeError(
                    "runtime_binding must be a PortfolioObservationRuntimeBinding"
                )
            if bool(self.session_boundaries_ns) != bool(
                runtime_binding.session_boundaries_ns
            ):
                raise ValueError("session runtime binding mode differs")
            if bool(self.session_open_ns) != bool(runtime_binding.session_open_ns):
                raise ValueError("variable session runtime binding mode differs")
            if self.session_boundaries_ns:
                endpoint = self.session_boundaries_ns[-1]
                if runtime_binding.runtime_start_ns < endpoint or (
                    runtime_binding.runtime_start_ns == endpoint
                ) != (runtime_binding.runtime_start_index == self.stop_index):
                    raise ValueError(
                        "session runtime binding overlaps the training clock"
                    )
                expected_runtime_start_ns = runtime_binding.runtime_start_ns
            else:
                expected_runtime_start_ns = _native_timestamp_ns_after(
                    self.objective_start_ns,
                    runtime_binding.runtime_start_index - self.start_index,
                    self.native_interval_seconds,
                )
            if (
                runtime_binding.transform_digest != self.digest
                or runtime_binding.training_bound_digest != self.bound_digest
                or runtime_binding.runtime_start_index < self.stop_index
                or runtime_binding.native_interval_seconds
                != self.native_interval_seconds
                or runtime_binding.runtime_start_ns != expected_runtime_start_ns
            ):
                raise ValueError("runtime binding belongs to a different transform")
        return self._transform_observation(raw, runtime_binding=runtime_binding)

    def transform_scenario_observation_v2(
        self,
        raw: object,
        *,
        runtime_binding: PortfolioScenarioObservationRuntimeBindingV2,
    ) -> dict[str, np.ndarray]:
        """Transform a raw snapshot under a separately validated v2 window."""

        if type(runtime_binding) is not PortfolioScenarioObservationRuntimeBindingV2:
            raise TypeError(
                "runtime_binding must be exactly "
                "PortfolioScenarioObservationRuntimeBindingV2"
            )
        if self.native_fixed_linear_carry:
            raise ValueError(
                "native fixed linear carry scenario inference requires a new scenario schema"
            )
        if self.session_boundaries_ns:
            raise ValueError(
                "session scenario inference requires a new scenario schema"
            )
        if self.native_interval_seconds is None:
            raise ValueError(
                "calendar month scenario inference is not supported by the fixed scenario schema"
            )
        expected_runtime_start_ns = _native_timestamp_ns_after(
            self.objective_start_ns,
            runtime_binding.runtime_start_index - self.start_index,
            self.native_interval_seconds,
        )
        if (
            runtime_binding.transform_digest != self.digest
            or runtime_binding.training_bound_digest != self.bound_digest
            or runtime_binding.dataset_id != self.source_dataset_id
            or runtime_binding.training_start_index != self.start_index
            or runtime_binding.training_stop_index != self.stop_index
            or runtime_binding.training_agent_stop_index != self.agent_stop_index
            or runtime_binding.training_execution_config_digest
            != self.execution_config_digest
            or runtime_binding.runtime_start_index < self.stop_index
            or runtime_binding.native_interval_seconds != self.native_interval_seconds
            or runtime_binding.runtime_start_ns != expected_runtime_start_ns
        ):
            raise ValueError(
                "scenario runtime binding belongs to a different transform"
            )
        return self._transform_observation(raw, runtime_binding=runtime_binding)

    def _transform_observation(
        self,
        raw: object,
        *,
        runtime_binding: _ObservationRuntimeBinding | None,
    ) -> dict[str, np.ndarray]:
        values, current_index, is_terminal = self._validated_raw(
            raw, runtime_binding=runtime_binding
        )
        n_symbols = len(self.symbols)
        n_features = len(self.feature_names)
        n_globals = len(self.global_feature_names)
        if is_terminal:
            return self._terminal_padding(n_symbols, n_features, n_globals)

        local = np.zeros((n_symbols, n_features), dtype=np.float64)
        local_mask = values["feature_available"].astype(np.bool_, copy=False)
        for symbol_index in range(n_symbols):
            local[symbol_index] = self.local_normalizer.transform(
                values["features"][symbol_index], local_mask[symbol_index]
            )

        global_values = values["global_features"]
        global_mask = values["global_feature_available"].astype(np.bool_, copy=False)
        normalized_global = np.zeros(n_globals, dtype=np.float64)
        for index, usable in enumerate(global_mask):
            if usable:
                normalized_global[index] = (
                    global_values[index] - self.global_mean[index]
                ) / self.global_scale[index]

        account = self._transform_account(values["account"])
        portfolio = self._transform_portfolio(values["portfolio"])
        risk = values["risk"]
        orders = self._transform_orders(
            values["active_orders"],
            values["account"],
            current_index,
            runtime_binding=runtime_binding,
        )
        clock = self._transform_clock(values["clock"], runtime_binding=runtime_binding)
        output = {
            "features": _float32(local, field="features"),
            "feature_available": values["feature_available"].copy(),
            "feature_staleness": _float32(
                values["feature_staleness"], field="feature_staleness"
            ),
            "global_features": _float32(normalized_global, field="global_features"),
            "global_feature_available": values["global_feature_available"].copy(),
            "account": _float32(account, field="account"),
            "portfolio": _float32(portfolio, field="portfolio"),
            "risk": _float32(risk.copy(), field="risk"),
            "active_orders": _float32(orders, field="active_orders"),
            "clock": _float32(clock, field="clock"),
            "terminal": np.zeros(1, dtype=np.int8),
        }
        if tuple(
            output
        ) != self.observation_keys or not self.observation_space.contains(output):
            raise RuntimeError("transformed observation violates its declared space")
        return output

    def _validated_raw(
        self,
        raw: object,
        *,
        runtime_binding: _ObservationRuntimeBinding | None = None,
    ) -> tuple[dict[str, np.ndarray], int, bool]:
        if not isinstance(raw, Mapping) or tuple(raw) != PORTFOLIO_GYM_OBSERVATION_KEYS:
            raise ValueError("raw observation keys or ordering differ from schema")
        n_symbols = len(self.symbols)
        n_features = len(self.feature_names)
        n_globals = len(self.global_feature_names)
        expected_shapes = {
            "features": (n_symbols, n_features),
            "feature_available": (n_symbols, n_features),
            "feature_staleness": (n_symbols, n_features),
            "global_features": (n_globals,),
            "global_feature_available": (n_globals,),
            "account": (n_symbols, 4),
            "portfolio": (len(PORTFOLIO_STATE_FIELDS),),
            "risk": (len(RISK_STATE_FIELDS),),
            "active_orders": (n_symbols, _ORDER_WIDTH),
            "clock": (4,),
            "terminal": (1,),
        }
        checked: dict[str, np.ndarray] = {}
        for key in PORTFOLIO_GYM_OBSERVATION_KEYS:
            item = raw[key]
            if not isinstance(item, np.ndarray):
                raise TypeError(f"raw {key} must be a numpy array")
            if item.dtype != _RAW_DTYPES[key] or item.shape != expected_shapes[key]:
                raise ValueError(f"raw {key} dtype or shape differs from schema")
            if key in _FLOAT_KEYS and not np.isfinite(item).all():
                raise ValueError(f"raw {key} must be finite")
            if key in _BINARY_KEYS and np.any((item != 0) & (item != 1)):
                raise ValueError(f"raw {key} must contain binary values")
            checked[key] = item

        terminal = bool(checked["terminal"][0])
        if terminal:
            if any(
                np.any(checked[key] != 0)
                for key in PORTFOLIO_GYM_OBSERVATION_KEYS
                if key != "terminal"
            ):
                raise ValueError("terminal observations must use zero padding")
            return checked, -1, True

        clock = checked["clock"]
        current_index, timestamp_ns, agent_stop, remaining = (
            int(value) for value in clock
        )
        window_start = (
            self.start_index
            if runtime_binding is None
            else runtime_binding.runtime_start_index
        )
        window_agent_stop = (
            self.agent_stop_index
            if runtime_binding is None
            else runtime_binding.runtime_agent_stop_index
        )
        window_start_ns = (
            self.objective_start_ns
            if runtime_binding is None
            else runtime_binding.runtime_start_ns
        )
        interval_seconds = (
            self.native_interval_seconds
            if runtime_binding is None
            else runtime_binding.native_interval_seconds
        )
        if (
            current_index < window_start
            or current_index >= window_agent_stop
            or agent_stop != window_agent_stop
            or remaining != agent_stop - current_index
        ):
            raise ValueError("raw clock is outside the bound actor window")
        boundaries = (
            self.session_boundaries_ns
            if runtime_binding is None
            else runtime_binding.session_boundaries_ns
            if isinstance(runtime_binding, PortfolioObservationRuntimeBinding)
            else ()
        )
        expected_timestamp = (
            boundaries[current_index - window_start]
            if boundaries
            else _native_timestamp_ns_after(
                window_start_ns, current_index - window_start, interval_seconds
            )
        )
        if timestamp_ns != expected_timestamp:
            raise ValueError("raw timestamp differs from the bound native clock")
        account = checked["account"]
        if np.any(account[:, 2] <= 0.0) or np.any(account[:, 3] <= 0.0):
            raise ValueError("account mark prices and multipliers must be positive")
        risk = checked["risk"]
        if any(risk[index] not in (0.0, 1.0) for index in (3, 6)):
            raise ValueError("risk flags must be binary")
        if risk[3] == 0.0 and risk[2] != 0.0:
            raise ValueError("max_turnover presence does not match its value")
        portfolio = checked["portfolio"]
        if portfolio[12] not in (0.0, 1.0):
            raise ValueError("insolvency flag must be binary")
        reason_code = portfolio[13]
        if reason_code != math.floor(reason_code) or not 0 <= reason_code < len(
            _REASON_NAMES
        ):
            raise ValueError("termination reason code is unsupported")
        staleness = checked["feature_staleness"]
        if np.any((staleness < 0.0) | (staleness > 1.0)):
            raise ValueError("feature staleness must be within [0, 1]")
        self._validate_active_orders(checked["active_orders"])
        return checked, current_index, False

    @staticmethod
    def _validate_active_orders(values: np.ndarray) -> None:
        for row in values:
            if row[0] == 0.0:
                if np.any(row != 0.0):
                    raise ValueError("absent order rows must be all zero")
                continue
            if row[0] != 1.0:
                raise ValueError("active order presence must be binary")
            order_type, tif, status = row[1:4]
            if any(
                value != math.floor(value) or value < 1 or value > limit
                for value, limit in (
                    (order_type, len(_ORDER_TYPES)),
                    (tif, len(_TIME_IN_FORCE)),
                    (status, len(_ORDER_STATUSES)),
                )
            ):
                raise ValueError("active order contains an unknown enum code")
            for flag_index in (6, 9, 11, 13, 15, 17, 19):
                if row[flag_index] not in (0.0, 1.0):
                    raise ValueError("active order presence flags must be binary")
            if row[19] == 0.0:
                if row[20] != 0.0:
                    raise ValueError("absent submission reference price must be zero")
                if row[15] != 0.0 or row[17] != 0.0:
                    raise ValueError(
                        "limit or stop price requires a submission reference"
                    )
            elif row[20] <= 0.0:
                raise ValueError("present submission reference price must be positive")
            if row[15] == 0.0 and row[16] != 0.0:
                raise ValueError("absent limit price must be zero")
            if row[17] == 0.0 and row[18] != 0.0:
                raise ValueError("absent stop price must be zero")
            if row[9] == 0.0 and row[10] != 0.0:
                raise ValueError("absent last-processed index must be zero")
            if row[11] == 0.0 and row[12] != 0.0:
                raise ValueError("absent trigger index must be zero")
            if row[13] == 0.0 and row[14] != 0.0:
                raise ValueError("absent expiry index must be zero")
            if row[1] == 1.0 and (row[15] != 0.0 or row[17] != 0.0):
                raise ValueError("market order may not have limit or stop prices")
            if row[1] == 2.0 and (row[15] != 1.0 or row[17] != 0.0):
                raise ValueError("limit order price context is invalid")
            if row[1] == 3.0 and (row[17] != 1.0 or row[15] != 0.0):
                raise ValueError("stop-market order price context is invalid")
            if row[15] == 1.0 and row[16] <= 0.0:
                raise ValueError("limit price must be positive")
            if row[17] == 1.0 and row[18] <= 0.0:
                raise ValueError("stop price must be positive")
            index_fields = [(7, True), (8, True)]
            index_fields.extend(
                (
                    (10, row[9] == 1.0),
                    (12, row[11] == 1.0),
                    (14, row[13] == 1.0),
                )
            )
            if any(
                present and row[index] != math.floor(row[index])
                for index, present in index_fields
            ):
                raise ValueError("order indices must be integers")

    def _transform_account(self, raw: np.ndarray) -> np.ndarray:
        output = np.zeros((len(self.symbols), len(_ACCOUNT_OUTPUT_FIELDS)))
        for index, (quantity, weight, mark, multiplier) in enumerate(raw):
            output[index] = (
                _log_marked_notional(
                    float(quantity),
                    float(mark),
                    float(multiplier),
                    self.initial_capital,
                    field="account marked notional",
                ),
                float(weight),
                math.log(float(mark)) - self.reference_log_mark[index],
                math.log(float(multiplier)),
            )
        return output

    def _transform_portfolio(self, raw: np.ndarray) -> np.ndarray:
        capital = self.initial_capital
        output = np.empty(len(_PORTFOLIO_OUTPUT_FIELDS), dtype=np.float64)
        currency_indexes = (0, 1, 2, 5, 6, 7, 8, 10, 11)
        for index in currency_indexes:
            output[index] = float(raw[index]) / capital
        output[3] = raw[3]
        output[4] = raw[4]
        output[9] = raw[9]
        output[12] = raw[12]
        reason_index = int(raw[13])
        output[13:] = 0.0
        output[13 + reason_index] = 1.0
        return output

    def _transform_orders(
        self,
        raw: np.ndarray,
        account: np.ndarray,
        current_index: int,
        *,
        runtime_binding: _ObservationRuntimeBinding | None = None,
    ) -> np.ndarray:
        output = np.zeros((len(self.symbols), len(_ACTIVE_ORDER_OUTPUT_FIELDS)))
        window_start = (
            self.start_index
            if runtime_binding is None
            else runtime_binding.runtime_start_index
        )
        window_agent_stop = (
            self.agent_stop_index
            if runtime_binding is None
            else runtime_binding.runtime_agent_stop_index
        )
        decision_count = window_agent_stop - window_start
        type_start = 1
        tif_start = type_start + len(_ORDER_TYPES)
        status_start = tif_start + len(_TIME_IN_FORCE)
        numeric_start = status_start + len(_ORDER_STATUSES)
        for symbol_index, row in enumerate(raw):
            if row[0] == 0.0:
                continue
            output_row = output[symbol_index]
            output_row[0] = 1.0
            output_row[type_start + int(row[1]) - 1] = 1.0
            output_row[tif_start + int(row[2]) - 1] = 1.0
            output_row[status_start + int(row[3]) - 1] = 1.0
            requested = _log_marked_notional(
                float(row[4]),
                float(account[symbol_index, 2]),
                float(account[symbol_index, 3]),
                self.initial_capital,
                field="active order requested notional",
            )
            remaining = _log_marked_notional(
                float(row[5]),
                float(account[symbol_index, 2]),
                float(account[symbol_index, 3]),
                self.initial_capital,
                field="active order remaining notional",
            )
            output_row[numeric_start : numeric_start + 3] = (
                requested,
                remaining,
                row[6],
            )
            output_row[numeric_start + 3] = (row[7] - current_index) / decision_count
            output_row[numeric_start + 4] = (row[8] - current_index) / decision_count
            output_row[numeric_start + 5] = row[9]
            output_row[numeric_start + 6] = (
                0.0 if row[9] == 0.0 else (row[10] - current_index) / decision_count
            )
            output_row[numeric_start + 7] = row[11]
            output_row[numeric_start + 8] = (
                0.0 if row[11] == 0.0 else (row[12] - current_index) / decision_count
            )
            output_row[numeric_start + 9] = row[13]
            output_row[numeric_start + 10] = (
                0.0 if row[13] == 0.0 else (row[14] - current_index) / decision_count
            )
            output_row[numeric_start + 11] = row[15]
            output_row[numeric_start + 12] = (
                0.0 if row[15] == 0.0 else math.log(row[16]) - math.log(row[20])
            )
            output_row[numeric_start + 13] = row[17]
            output_row[numeric_start + 14] = (
                0.0 if row[17] == 0.0 else math.log(row[18]) - math.log(row[20])
            )
            output_row[numeric_start + 15] = row[19]
            output_row[numeric_start + 16] = (
                math.log(row[20]) - math.log(float(account[symbol_index, 2]))
                if row[19] == 1.0
                else 0.0
            )
        return output

    def _transform_clock(
        self,
        raw: np.ndarray,
        *,
        runtime_binding: _ObservationRuntimeBinding | None = None,
    ) -> np.ndarray:
        current_index = int(raw[0])
        timestamp_ns = int(raw[1])
        window_start = (
            self.start_index
            if runtime_binding is None
            else runtime_binding.runtime_start_index
        )
        window_agent_stop = (
            self.agent_stop_index
            if runtime_binding is None
            else runtime_binding.runtime_agent_stop_index
        )
        actor_count = window_agent_stop - window_start
        elapsed_actor = (current_index - window_start) / actor_count
        remaining_actor = (window_agent_stop - current_index) / actor_count
        start_ns = (
            self.objective_start_ns
            if runtime_binding is None
            else runtime_binding.runtime_start_ns
        )
        horizon_seconds = (
            self.economic_horizon_seconds
            if runtime_binding is None
            else runtime_binding.runtime_horizon_seconds
        )
        horizon_ns = horizon_seconds * 1_000_000_000
        elapsed_utc = (timestamp_ns - start_ns) / horizon_ns
        return np.asarray((elapsed_actor, remaining_actor, elapsed_utc))

    @staticmethod
    def _terminal_padding(
        n_symbols: int, n_features: int, n_globals: int
    ) -> dict[str, np.ndarray]:
        return {
            "features": np.zeros((n_symbols, n_features), dtype=np.float32),
            "feature_available": np.zeros((n_symbols, n_features), dtype=np.int8),
            "feature_staleness": np.zeros((n_symbols, n_features), dtype=np.float32),
            "global_features": np.zeros(n_globals, dtype=np.float32),
            "global_feature_available": np.zeros(n_globals, dtype=np.int8),
            "account": np.zeros((n_symbols, 4), dtype=np.float32),
            "portfolio": np.zeros(len(_PORTFOLIO_OUTPUT_FIELDS), dtype=np.float32),
            "risk": np.zeros(len(RISK_STATE_FIELDS), dtype=np.float32),
            "active_orders": np.zeros(
                (n_symbols, len(_ACTIVE_ORDER_OUTPUT_FIELDS)), dtype=np.float32
            ),
            "clock": np.zeros(3, dtype=np.float32),
            "terminal": np.ones(1, dtype=np.int8),
        }


def fit_portfolio_observation_transform(
    env: SharedPortfolioGymEnv,
) -> PortfolioObservationTransform:
    """Fit opt-in statistics only on the actor rows for one Gym environment."""

    if not isinstance(env, SharedPortfolioGymEnv):
        raise TypeError("env must be a SharedPortfolioGymEnv")
    if (
        env.margin_schedule is not None
        or env.native_fixed_linear_carry
        or env.native_calendar_month_linear_carry
        or env.bound.clock.decision_interval_seconds is None
    ):
        env._validate_native_learning_window()
    dataset = env.dataset
    agent_stop = env.stop_index - env.execution_cost.order_latency_bars - 1
    start = env.start_index
    if agent_stop <= start:
        raise ValueError("environment has no actor fit rows")
    symbols = tuple(range(dataset.n_symbols))
    feature_indices = tuple(range(len(dataset.feature_names)))
    local = fit_ppo_feature_normalizer(
        dataset,
        feature_indices=feature_indices,
        fit_symbol_indices=symbols,
        start_index=start,
        stop_index=agent_stop,
    )
    global_values = np.asarray(
        dataset.global_features[start:agent_stop], dtype=np.float64
    )
    global_available = np.asarray(
        dataset.resolved_array("global_feature_available")[start:agent_stop],
        dtype=np.bool_,
    )
    means: list[float] = []
    scales: list[float] = []
    counts: list[int] = []
    for feature_index in range(global_values.shape[1]):
        values = global_values[:, feature_index]
        usable = global_available[:, feature_index] & np.isfinite(values)
        selected = values[usable]
        if selected.size == 0:
            raise ValueError("every global feature needs usable actor fit values")
        mean = float(np.mean(selected, dtype=np.float64))
        variance = float(np.mean((selected - mean) ** 2, dtype=np.float64))
        scale = math.sqrt(variance)
        means.append(mean)
        scales.append(scale if scale > 1e-12 else 1.0)
        counts.append(int(selected.size))

    reference_log_mark = _fit_start_log_marks(dataset, start)
    profile = env.market_order_profile
    return PortfolioObservationTransform(
        source_dataset_id=dataset.dataset_id,
        symbols=tuple(dataset.symbols),
        feature_names=tuple(dataset.feature_names),
        global_feature_names=tuple(dataset.global_feature_names),
        start_index=start,
        stop_index=env.stop_index,
        agent_stop_index=agent_stop,
        initial_capital=env.initial_capital,
        bound_digest=env.bound.digest,
        objective_digest=env.bound.objective.digest,
        clock_digest=env.bound.clock.digest,
        objective_start_ns=_datetime_ns(env.bound.objective.evaluation_start),
        economic_horizon_seconds=env.bound.clock.economic_horizon_seconds,
        native_interval_seconds=env.bound.clock.decision_interval_seconds,
        risk_config_digest=_digest(_risk_payload(env.risk_config)),
        execution_config_digest=_digest(
            _execution_payload(
                env.execution_cost, margin_schedule_digest=env.margin_schedule_digest
            )
        ),
        market_order_profile_digest=None if profile is None else profile.digest,
        local_normalizer=local,
        global_mean=tuple(means),
        global_scale=tuple(scales),
        global_usable_counts=tuple(counts),
        reference_log_mark=reference_log_mark,
        native_fixed_linear_carry=env.native_fixed_linear_carry,
        session_boundaries_ns=_session_clock_boundaries(env.bound),
        session_open_ns=_session_clock_opens(env.bound),
        native_calendar_month_linear_carry=env.native_calendar_month_linear_carry,
        native_session_linear_carry=env.native_session_linear_carry,
    )


class PortfolioGymObservationWrapper(gym.ObservationWrapper):
    """Apply a frozen transform while preserving the native Gym transition."""

    def __init__(
        self,
        env: SharedPortfolioGymEnv,
        transform: PortfolioObservationTransform,
        *,
        runtime_binding: PortfolioObservationRuntimeBinding | None = None,
        training_bound: BoundObjectiveClock | None = None,
    ) -> None:
        if not isinstance(transform, PortfolioObservationTransform):
            raise TypeError("transform must be a PortfolioObservationTransform")
        if runtime_binding is None:
            if training_bound is not None:
                raise TypeError("training_bound requires runtime_binding")
            transform.validate_environment(env)
        else:
            if not isinstance(runtime_binding, PortfolioObservationRuntimeBinding):
                raise TypeError(
                    "runtime_binding must be a PortfolioObservationRuntimeBinding"
                )
            if not isinstance(training_bound, BoundObjectiveClock):
                raise TypeError("runtime_binding requires a typed training_bound")
            runtime_binding.validate_environment(transform, training_bound, env)
        super().__init__(env)
        self.transform = transform
        self.runtime_binding = runtime_binding
        self.observation_space = transform.observation_space
        self._poisoned = False
        self._last_failure: str | None = None

    @property
    def last_failure(self) -> str | None:
        """Return the last failure fact until a fresh reset succeeds."""

        return self._last_failure

    def observation(self, observation: object) -> dict[str, np.ndarray]:
        if self.runtime_binding is None:
            return self.transform.transform_observation(observation)
        return self.transform.transform_observation(
            observation, runtime_binding=self.runtime_binding
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, object]]:
        try:
            raw, info = cast(SharedPortfolioGymEnv, self.env).reset(
                seed=seed, options=options
            )
            transformed = self.observation(raw)
        except BaseException as error:
            self._poison(error)
            raise
        self._poisoned = False
        self._last_failure = None
        return transformed, info

    def step(
        self, action: object
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, object]]:
        if self._poisoned:
            raise RuntimeError("transform wrapper is unusable; reset is required")
        try:
            raw, reward, terminated, truncated, info = cast(
                SharedPortfolioGymEnv, self.env
            ).step(action)
            transformed = self.observation(raw)
        except BaseException as error:
            self._poison(error)
            raise
        return transformed, reward, terminated, truncated, info

    def _poison(self, error: BaseException) -> None:
        self._poisoned = True
        self._last_failure = f"{type(error).__name__}: {error}"


__all__ = [
    "PORTFOLIO_OBSERVATION_TRANSFORM_SCHEMA",
    "PORTFOLIO_OBSERVATION_RUNTIME_BINDING_SCHEMA",
    "PORTFOLIO_SCENARIO_OBSERVATION_RUNTIME_BINDING_SCHEMA",
    "PORTFOLIO_TRANSFORMED_OBSERVATION_SCHEMA",
    "PortfolioGymObservationWrapper",
    "PortfolioObservationRuntimeBinding",
    "PortfolioObservationTransform",
    "PortfolioScenarioObservationRuntimeBindingV2",
    "fit_portfolio_observation_transform",
    "verify_portfolio_scenario_observation_runtime_binding_v2_bytes",
]
