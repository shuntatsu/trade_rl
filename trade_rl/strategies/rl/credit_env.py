"""Offline credit Gym adapter; the exact weight session owns all money."""

from __future__ import annotations

from fractions import Fraction

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.credit_event import (
    CreditEventPolicy,
    CreditEventState,
)
from trade_rl.simulation.product_accounts.credit_margin import CreditLimitPolicy
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.simulation.stateful.credit_session import (
    CreditTargetSession,
    CreditTargetSessionConfig,
    CreditTargetStep,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.credit_features import (
    CreditFeatureTransform,
    CreditFeatureView,
)

OBSERVATION_SCHEMA = "local_credit_gym_observation_v1"
FEATURE_OBSERVATION_SCHEMA = "local_credit_feature_gym_observation_v1"
ASSET_FIELDS = (
    "free_units",
    "principal_units",
    "interest_units",
    "net_value_per_capital",
    "mark_price",
    "buy_price",
    "sell_price",
    "observed_executable_quantity",
    "observed_fee_rate",
    "next_annual_borrow_rate",
    "lot_size",
    "remaining_debt_limit_units",
    "liquidation_execution_fee_rate",
    "liquidation_fee_rate",
)
ACCOUNT_FIELDS = (
    "quote_free_per_capital",
    "quote_principal_per_capital",
    "quote_interest_per_capital",
    "quote_remaining_debt_limit_per_capital",
    "quote_next_annual_borrow_rate",
    "equity_per_capital",
    "liability_per_capital",
    "aggregate_debt_headroom_per_capital",
    "max_debt_to_equity",
    "minimum_equity_per_debt",
    "within_credit_limits",
    "liquidation_attempted",
    "fees_per_capital",
    "peak_equity_per_capital",
    "max_drawdown",
    "elapsed_seconds",
    "remaining_actor_events",
    "terminated",
)


BINANCE_ASSET_FIELDS = tuple(
    "observed_hourly_borrow_rate" if name == "next_annual_borrow_rate" else name
    for name in ASSET_FIELDS
)
BINANCE_ACCOUNT_FIELDS = tuple(
    "quote_observed_hourly_borrow_rate"
    if name == "quote_next_annual_borrow_rate"
    else name
    for name in ACCOUNT_FIELDS
) + ("seconds_to_next_hour", "prorated_first_charge_regime")


DYNAMIC_ASSET_FIELDS = (
    "observed_base_debt_ceiling_units",
    "effective_base_debt_headroom_units",
    "buy_borrow_allowed",
    "sell_borrow_allowed",
)
DYNAMIC_ACCOUNT_FIELDS = (
    "observed_quote_debt_ceiling_per_capital",
    "effective_quote_debt_headroom_per_capital",
)


class IncompleteCreditSettlement(RuntimeError):
    """Residual inventory/debt is retained, not presented as a learning success."""

    def __init__(self, result: CreditTargetStep) -> None:
        super().__init__(
            "credit terminal settlement incomplete; residual ledger retained"
        )
        self.result = result


class UnrepresentableCreditObservation(ValueError):
    """An observation cannot be projected; retain any committed native step."""

    def __init__(self, result: CreditTargetStep | None = None) -> None:
        super().__init__("credit observation is not representable in Gym schema")
        self.result = result


class CreditPortfolioGymEnv(gym.Env):
    metadata = {"render_modes": []}
    observation_schema = OBSERVATION_SCHEMA

    def __init__(
        self,
        tape: CreditEventTape,
        policy: CreditEventPolicy,
        limits: CreditLimitPolicy,
        *,
        expected_tape_digest: str,
        expected_policy_digest: str,
        config: CreditTargetSessionConfig,
        exposure_grid: ExposureActionGrid,
        published_dataset_artifact_digest: str | None = None,
        feature_view: CreditFeatureView | None = None,
    ) -> None:
        super().__init__()
        self._tape, self._policy, self._limits = tape, policy, limits
        self._config, self._grid = config, exposure_grid
        self._expected_tape_digest = expected_tape_digest
        self._expected_policy_digest = expected_policy_digest
        self._published_dataset_artifact_digest = published_dataset_artifact_digest
        session = self._new_session()
        risk = config.risk_config
        if (
            risk is None
            or type(exposure_grid) is not ExposureActionGrid
            or exposure_grid.symbols != tuple(r.asset for r in policy.rules)
            or any(w > risk.max_abs_weight for w in exposure_grid.max_abs_weights)
        ):
            raise ValueError("credit Gym requires a matching weight risk/grid context")
        self._session_digest = session.digest
        self._feature_view = feature_view
        self._require_feature_view()
        self.observation_schema = self._resolved_observation_schema()
        self._environment_digest = content_digest(self.context_payload())
        self.action_space = spaces.MultiDiscrete(
            np.asarray(
                exposure_grid.action_counts,
                dtype=np.int64,
            )
        )
        bound = np.finfo(np.float32).max
        self.observation_space = spaces.Box(
            low=-bound, high=bound, shape=self._observation_shape(), dtype=np.float32
        )
        self._session: CreditTargetSession | None = None
        self._done = True

    def _new_session(self) -> CreditTargetSession:
        return CreditTargetSession(
            self._tape,
            self._policy,
            self._limits,
            config=self._config,
            expected_tape_digest=self._expected_tape_digest,
            expected_policy_digest=self._expected_policy_digest,
            published_dataset_artifact_digest=self._published_dataset_artifact_digest,
        )

    def _require_feature_view(self) -> None:
        view = self._feature_view
        if self._policy.binance_order_execution and (
            view is not None or self._published_dataset_artifact_digest is not None
        ):
            raise ValueError(
                "Binance hourly Gym requires raw hourly tape without annual features"
            )
        if view is not None and (
            type(view) is not CreditFeatureView
            or view.tape.digest != self._tape.digest
            or view.config.digest != self._config.digest
            or view.dataset_artifact_digest != self._published_dataset_artifact_digest
        ):
            raise ValueError("credit feature view differs from Gym context")

    def _resolved_observation_schema(self) -> str:
        if self._policy.binance_order_execution:
            return (
                "local_credit_binance_dynamic_gym_observation_v1"
                if self._limits.dynamic_borrowing
                else "local_credit_binance_gym_observation_v1"
            )
        if self._limits.dynamic_borrowing:
            return (
                "local_credit_dynamic_gym_observation_v1"
                if self._feature_view is None
                else "local_credit_dynamic_feature_gym_observation_v1"
            )
        return (
            OBSERVATION_SCHEMA
            if self._feature_view is None
            else FEATURE_OBSERVATION_SCHEMA
        )

    def _observation_shape(self) -> tuple[int]:
        base = len(ASSET_FIELDS) * len(self._grid.symbols) + len(ACCOUNT_FIELDS)
        if self._policy.binance_order_execution:
            base += len(BINANCE_ACCOUNT_FIELDS) - len(ACCOUNT_FIELDS)
        if self._limits.dynamic_borrowing:
            base += len(DYNAMIC_ASSET_FIELDS) * len(self._grid.symbols) + len(
                DYNAMIC_ACCOUNT_FIELDS
            )
        return (base + (0 if self._feature_view is None else self._feature_view.width),)

    @property
    def fitted_feature_transform(self) -> CreditFeatureTransform | None:
        self._require_context()
        return None if self._feature_view is None else self._feature_view.transform

    def require_training_feature_scope(self) -> None:
        self._require_context()
        if self._feature_view is not None:
            self._feature_view.require_training_fit()

    def context_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_gym_context_v1",
            "observation_schema": self._resolved_observation_schema(),
            "asset_fields": list(ASSET_FIELDS),
            "account_fields": list(ACCOUNT_FIELDS),
            "tape_digest": self._tape.digest,
            "event_policy_digest": self._policy.digest,
            "credit_limit_policy_digest": self._limits.digest,
            "config": self._config.payload(),
            "exposure_grid": self._grid.payload(),
            "published_dataset_artifact_digest": self._published_dataset_artifact_digest,
            "session_digest": self._session_digest,
        }
        if self._feature_view is not None:
            payload["schema"] = "local_credit_feature_gym_context_v1"
            payload["feature_view"] = self._feature_view.context_payload()
        if self._limits.dynamic_borrowing:
            payload["schema"] = (
                "local_credit_dynamic_feature_gym_context_v1"
                if self._feature_view is not None
                else "local_credit_dynamic_gym_context_v1"
            )
            payload["dynamic_asset_fields"] = list(DYNAMIC_ASSET_FIELDS)
            payload["dynamic_account_fields"] = list(DYNAMIC_ACCOUNT_FIELDS)
        if self._policy.binance_order_execution:
            payload.update(
                schema="local_credit_binance_dynamic_gym_context_v1"
                if self._limits.dynamic_borrowing
                else "local_credit_binance_gym_context_v1",
                asset_fields=list(BINANCE_ASSET_FIELDS),
                account_fields=list(BINANCE_ACCOUNT_FIELDS),
            )
        return payload

    def semantic_payload(self) -> dict[str, object]:
        """Product semantics independent of separately verified event identities."""
        self._require_context()
        context = self.context_payload()
        for field in ("tape_digest", "event_policy_digest", "session_digest"):
            del context[field]
        context["schema"] = "local_credit_gym_semantics_v1"
        context["published_mode"] = (
            context.pop("published_dataset_artifact_digest") is not None
        )
        # The respective tape constructor checks Dataset identity and rule
        # validity. Only those window-specific fields may differ.
        policy = self._policy.payload()
        rules = []
        for rule in self._policy.rules:
            payload = rule.payload()
            for field in ("dataset_id", "valid_from_index", "valid_until_index"):
                del payload[field]
            rules.append(payload)
        policy["rules"] = rules
        context["event_policy"] = policy
        if self._feature_view is not None:
            context["schema"] = "local_credit_feature_gym_semantics_v1"
            context["feature_view"] = self._feature_view.semantic_payload()
        if self._limits.dynamic_borrowing:
            context["schema"] = (
                "local_credit_dynamic_feature_gym_semantics_v1"
                if self._feature_view is not None
                else "local_credit_dynamic_gym_semantics_v1"
            )
        if self._policy.binance_order_execution:
            context["schema"] = (
                "local_credit_binance_dynamic_gym_semantics_v1"
                if self._limits.dynamic_borrowing
                else "local_credit_binance_gym_semantics_v1"
            )
        return context

    @property
    def time_window_ns(self) -> tuple[int, int]:
        self._require_context()
        return self._tape.events[0].timestamp_ns, self._tape.events[-1].timestamp_ns

    def _require_context(self) -> None:
        self._require_feature_view()
        if (
            type(self._tape) is not CreditEventTape
            or type(self._policy) is not CreditEventPolicy
            or type(self._limits) is not CreditLimitPolicy
            or type(self._config) is not CreditTargetSessionConfig
            or type(self._grid) is not ExposureActionGrid
            or type(self._expected_tape_digest) is not str
            or self._expected_tape_digest != self._tape.digest
            or type(self._expected_policy_digest) is not str
            or self._expected_policy_digest != self._policy.digest
            or self.observation_schema != self._resolved_observation_schema()
            or content_digest(self.context_payload()) != self._environment_digest
        ):
            raise ValueError("credit Gym context drift")
        action, observation = self.action_space, self.observation_space
        bound = np.finfo(np.float32).max
        if (
            type(action) is not spaces.MultiDiscrete
            or action.dtype != np.dtype(np.int64)
            or action.shape != (len(self._grid.symbols),)
            or not np.array_equal(action.nvec, self._grid.action_counts)
            or not np.array_equal(
                action.start, np.zeros(len(self._grid.symbols), dtype=np.int64)
            )
            or type(observation) is not spaces.Box
            or observation.dtype != np.dtype(np.float32)
            or observation.shape != self._observation_shape()
            or observation.low.shape != observation.shape
            or observation.high.shape != observation.shape
            or not np.all(observation.low == -bound)
            or not np.all(observation.high == bound)
        ):
            raise ValueError("credit Gym space drift")
        if self._session is not None and (
            type(self._session) is not CreditTargetSession
            or self._session.digest != self._session_digest
        ):
            raise ValueError("credit Gym session context drift")

    @property
    def environment_digest(self) -> str:
        self._require_context()
        return self._environment_digest

    @property
    def state(self) -> CreditEventState:
        if self._session is None:
            raise RuntimeError("credit Gym must be reset")
        return self._session.state

    @property
    def initial_quote(self) -> Fraction:
        self._require_context()
        return self._config.initial_quote

    @property
    def event_window(self) -> tuple[int, int]:
        self._require_context()
        return self._tape.events[0].index, self._tape.events[-1].index

    @property
    def flat_action(self) -> tuple[int, ...]:
        self._require_context()
        return tuple(row.index(0.0) + 1 for row in self._grid.signed_targets)

    def decode_action(self, action: object) -> tuple[int, ...]:
        self._require_context()
        return self._grid.decode(action)

    def fresh(self) -> CreditPortfolioGymEnv:
        self._require_context()
        return CreditPortfolioGymEnv(
            self._tape,
            self._policy,
            self._limits,
            expected_tape_digest=self._expected_tape_digest,
            expected_policy_digest=self._expected_policy_digest,
            config=self._config,
            exposure_grid=self._grid,
            published_dataset_artifact_digest=self._published_dataset_artifact_digest,
            feature_view=self._feature_view,
        )

    def _observe(self, *, terminated: bool) -> np.ndarray:
        assert self._session is not None
        session = self._session
        state, event = session.state, session.current_event
        account = state.account.credit.account
        capital = self._config.initial_quote
        limits = state.account.credit.policy
        values: list[Fraction | int] = []
        rates = (
            state.annual_rates
            if state.hourly_interest_rates is None
            else state.hourly_interest_rates
        )
        for b, row, rule, cap, rate in zip(
            account.balances[1:],
            event.rows,
            state.policy.rules,
            limits.limits[1:],
            rates[1:],
            strict=True,
        ):
            values.extend(
                (
                    b.free,
                    b.principal,
                    b.interest,
                    b.net_value_quote / capital,
                    b.mark_price_quote,
                    row.buy_price,
                    row.sell_price,
                    row.executable_quantity,
                    row.taker_fee_rate,
                    rate,
                    rule.lot_size,
                    max(Fraction(0), cap.max_debt_units - b.debt),
                    rule.execution_fee_rate,
                    rule.liquidation_fee_rate,
                )
            )
        quote = account.balances[0]
        equity, liability = account.equity_quote, account.liability_value_quote
        # These are observed static-limit headrooms, not promises of future fills
        # or a second margin authority. The account still admits each actual loan.
        values.extend(
            (
                quote.free / capital,
                quote.principal / capital,
                quote.interest / capital,
                max(Fraction(0), limits.limits[0].max_debt_units - quote.debt)
                / capital,
                rates[0],
                equity / capital,
                liability / capital,
                max(Fraction(0), limits.max_debt_to_equity * equity - liability)
                / capital,
                limits.max_debt_to_equity,
                state.policy.rules[0].minimum_equity_per_debt,
                int(state.account.credit.within_limits),
                int(state.account.liquidation_attempted),
                account.fees_quote / capital,
                session.peak_equity / capital,
                session.max_drawdown,
                Fraction(event.timestamp_ns - self._tape.events[0].timestamp_ns, 10**9),
                session.remaining_actor_events,
                int(terminated),
            )
        )
        if state.policy.binance_order_execution:
            values.extend(state.hourly_clock_features())
        observed = state.account.credit.borrowing
        if observed is not None:
            headroom = state.account.credit.borrow_headroom_units
            for i in range(len(self._grid.symbols)):
                values.extend(
                    (
                        observed.max_debt_units[i + 1],
                        headroom[i + 1],
                        int(observed.buy_borrow_allowed[i]),
                        int(observed.sell_borrow_allowed[i]),
                    )
                )
            values.extend((observed.max_debt_units[0] / capital, headroom[0] / capital))
        try:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                observation = np.asarray([float(v) for v in values], dtype=np.float32)
        except OverflowError as error:
            raise UnrepresentableCreditObservation() from error
        if any(v != 0 and x == 0 for v, x in zip(values, observation, strict=True)):
            raise UnrepresentableCreditObservation()
        if self._feature_view is not None:
            try:
                suffix = self._feature_view.observe(event.index, terminated=terminated)
            except (ValueError, OverflowError, FloatingPointError) as error:
                raise UnrepresentableCreditObservation() from error
            observation = np.concatenate((observation, suffix))
        if not self.observation_space.contains(observation):
            raise UnrepresentableCreditObservation()
        return observation

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        self._require_context()
        if options is not None and (type(options) is not dict or options):
            raise ValueError("credit Gym reset options are unsupported")
        super().reset(seed=seed)
        self._done = True
        self._session = self._new_session()
        observation = self._observe(terminated=False)
        self._done = False
        return observation, {
            "observation_schema": self.observation_schema,
            "environment_digest": self.environment_digest,
            "tape_digest": self._tape.digest,
        }

    def step(
        self, action: object
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self._done or self._session is None:
            raise RuntimeError("credit Gym requires reset")
        codes = self.decode_action(action)
        targets = tuple(
            None if code == 0 else row[code - 1]
            for row, code in zip(self._grid.signed_targets, codes, strict=True)
        )
        result = self._session.step_weights(targets)
        # If observation or endpoint validation fails after the atomic session
        # commit, the episode cannot accept another action until reset.
        self._done = True
        if result.terminated and not result.objective_endpoint_valid:
            raise IncompleteCreditSettlement(result)
        try:
            observation = self._observe(terminated=result.terminated)
        except UnrepresentableCreditObservation as error:
            raise UnrepresentableCreditObservation(result) from error
        info: dict[str, object] = {
            "step_digest": result.digest,
            "state_digest": result.after.digest,
            "step_receipt": result.payload(),
            "settlement_complete": result.settlement_complete,
            "objective_endpoint_valid": result.objective_endpoint_valid,
        }
        self._done = result.terminated
        return observation, float(result.reward), result.terminated, False, info
