"""Opt-in raw Gym over native cross/isolated partition episodes."""

from __future__ import annotations

from fractions import Fraction

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.hyperliquid import HOUR_NS
from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
    HyperliquidCollateralSession,
)
from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
    HyperliquidPartitionEpisode,
    HyperliquidPartitionEpisodeConfig,
    HyperliquidPartitionEpisodeStep,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.hyperliquid_partition_features import (
    HyperliquidPartitionFeatureTransform,
    HyperliquidPartitionFeatureView,
)

OBSERVATION_SCHEMA = "hyperliquid_local_partition_gym_observation_v1"
_FEATURE_OBSERVATION_SCHEMA = "hyperliquid_local_partition_feature_gym_observation_v1"
POSITION_FIELDS = (
    "scope_index",
    "quantity",
    "mark_price",
    "entry_price_or_zero",
    "signed_notional_per_capital",
    "selected_leverage",
    "current_tier_max_leverage",
    "leverage_permitted",
    "lot_size",
    "buy_price",
    "sell_price",
    "observed_executable_quantity",
    "observed_fee_rate",
    "hourly_funding_present",
    "hourly_oracle_or_zero",
    "hourly_rate_or_zero",
)
SCOPE_FIELDS = (
    "isolated",
    "initial_allocation_per_capital",
    "wallet_per_capital",
    "equity_per_capital",
    "gross_notional_per_capital",
    "initial_requirement_per_capital",
    "maintenance_requirement_per_capital",
    "reserved_initial_per_capital",
    "reserved_fee_per_capital",
    "available_margin_per_capital",
    "initial_deficit_per_capital",
    "maintenance_breached",
    "flat_debt_per_capital",
    "fees_per_capital",
    "funding_per_capital",
    "net_transfers_per_capital",
    "partial_cooldown_remaining_fraction",
)
ACCOUNT_FIELDS = (
    "wallet_per_capital",
    "equity_per_capital",
    "unallocated_per_capital",
    "gross_notional_per_capital",
    "flat_scope_debt_per_capital",
    "peak_equity_per_capital",
    "max_drawdown",
    "hour_fraction",
    "elapsed_seconds",
    "remaining_actor_events",
    "terminated",
)


class IncompleteHyperliquidPartitionSettlement(RuntimeError):
    """Full-window native endpoint retains exposure or a scope deficit."""

    def __init__(self, result: HyperliquidPartitionEpisodeStep) -> None:
        super().__init__("partition terminal settlement incomplete")
        self.result = result


class UnrepresentablePartitionObservation(ValueError):
    """A numeric observation cannot be returned; retain any committed step."""

    def __init__(self, result: HyperliquidPartitionEpisodeStep | None = None) -> None:
        super().__init__("partition observation is not representable")
        self.result = result


class HyperliquidPartitionGymEnv(gym.Env):
    """One immutable native episode, with observation-only scope aggregation.

    The caller independently verifies a published opening cursor. This
    adapter binds its artifact identity but does not authenticate market data.
    """

    metadata = {"render_modes": []}
    observation_schema = OBSERVATION_SCHEMA

    def __init__(
        self,
        opening: HyperliquidCollateralSession,
        *,
        config: HyperliquidPartitionEpisodeConfig,
        exposure_grid: ExposureActionGrid,
        feature_view: HyperliquidPartitionFeatureView | None = None,
    ) -> None:
        super().__init__()
        HyperliquidPartitionEpisode.open(opening, config=config)
        policy = opening.portfolio.policy
        if (
            type(exposure_grid) is not ExposureActionGrid
            or exposure_grid.symbols != policy.symbols
            or any(
                w > min(leverage, config.weights.risk_config.max_abs_weight)
                for w, leverage in zip(
                    exposure_grid.max_abs_weights,
                    policy.selected_leverages,
                    strict=True,
                )
            )
        ):
            raise ValueError("partition exposure grid differs from roster or risk")
        self._opening, self._config, self._grid = opening, config, exposure_grid
        self._feature_view = feature_view
        self._require_feature_view()
        self.observation_schema = self._resolved_observation_schema()
        self._environment_digest = content_digest(self.context_payload())
        self.action_space = spaces.MultiDiscrete(
            np.asarray(exposure_grid.action_counts, dtype=np.int64)
        )
        bound = np.finfo(np.float32).max
        self.observation_space = spaces.Box(
            low=-bound, high=bound, shape=self._observation_shape(), dtype=np.float32
        )
        self._episode: HyperliquidPartitionEpisode | None = None
        self._episode_digest: str | None = None
        self._done = True

    def _require_feature_view(self) -> None:
        view = self._feature_view
        if view is not None and (
            type(view) is not HyperliquidPartitionFeatureView
            or view.tape.digest != self._opening._tape.digest
            or view.dataset.dataset_id != self._opening.portfolio.policy.dataset_id
            or view.dataset_artifact_digest
            != self._opening.published_dataset_artifact_digest
            or view.config.digest != self._config.digest
        ):
            raise ValueError("partition feature view differs from opening context")

    def _resolved_observation_schema(self) -> str:
        return (
            OBSERVATION_SCHEMA
            if self._feature_view is None
            else _FEATURE_OBSERVATION_SCHEMA
        )

    @property
    def fitted_feature_transform(self) -> HyperliquidPartitionFeatureTransform | None:
        self._require_context()
        return None if self._feature_view is None else self._feature_view.transform

    def require_training_feature_scope(self) -> None:
        self._require_context()
        if self._feature_view is not None:
            self._feature_view.require_training_fit()

    @property
    def dataset_id(self) -> str:
        self._require_context()
        return self._opening.portfolio.policy.dataset_id

    @property
    def published_dataset_artifact_digest(self) -> str | None:
        self._require_context()
        return self._opening.published_dataset_artifact_digest

    def _observation_shape(self) -> tuple[int]:
        p = self._opening.portfolio.policy
        return (
            len(POSITION_FIELDS) * len(p.symbols)
            + len(SCOPE_FIELDS) * len(p.scope_ids)
            + len(ACCOUNT_FIELDS)
            + (0 if self._feature_view is None else self._feature_view.width),
        )

    def context_payload(self) -> dict[str, object]:
        p = self._opening.portfolio.policy
        payload: dict[str, object] = {
            "schema": "hyperliquid_local_partition_gym_context_v1",
            "observation_schema": self._resolved_observation_schema(),
            "position_fields": list(POSITION_FIELDS),
            "scope_fields": list(SCOPE_FIELDS),
            "account_fields": list(ACCOUNT_FIELDS),
            "symbols": list(p.symbols),
            "scope_ids": list(p.scope_ids),
            "scope_symbols": [list(names) for names in p.scope_symbols],
            "opening_session_digest": self._opening.digest,
            "policy_digest": p.digest,
            "published_dataset_artifact_digest": self._opening.published_dataset_artifact_digest,
            "config": self._config.payload(),
            "exposure_grid": self._grid.payload(),
        }
        if self._feature_view is not None:
            payload["schema"] = "hyperliquid_local_partition_feature_gym_context_v1"
            payload["feature_view"] = self._feature_view.context_payload()
        return payload

    def semantic_payload(self) -> dict[str, object]:
        """Window-independent partition identity with exact pinned rule validity."""
        self._require_context()
        context = self.context_payload()
        context["schema"] = "hyperliquid_local_partition_gym_semantics_v1"
        del context["opening_session_digest"]
        del context["policy_digest"]
        context["published_mode"] = (
            context.pop("published_dataset_artifact_digest") is not None
        )
        policy = self._opening.portfolio.policy.payload()
        del policy["dataset_id"]
        # Keep the exact rules digest (including validity), initial capital,
        # allocation roster, selected leverage, execution and transfer rules.
        context["partition_policy"] = policy
        if self._feature_view is not None:
            context["schema"] = "hyperliquid_local_partition_feature_gym_semantics_v1"
            context["feature_view"] = self._feature_view.semantic_payload()
        return context

    @property
    def time_window_ns(self) -> tuple[int, int]:
        self._require_context()
        return self._opening.time_window_ns

    @property
    def event_window(self) -> tuple[int, int]:
        self._require_context()
        return self._opening.event_window

    @property
    def initial_quote(self) -> Fraction:
        self._require_context()
        return self._opening.portfolio.policy.initial_quote

    def decode_action(self, action: object) -> tuple[int, ...]:
        self._require_context()
        return self._grid.decode(action)

    def _require_context(self) -> None:
        if (
            type(self._opening) is not HyperliquidCollateralSession
            or type(self._config) is not HyperliquidPartitionEpisodeConfig
            or type(self._grid) is not ExposureActionGrid
        ):
            raise ValueError("partition Gym context drift")
        self._require_feature_view()
        if (
            self.observation_schema != self._resolved_observation_schema()
            or content_digest(self.context_payload()) != self._environment_digest
        ):
            raise ValueError("partition Gym context drift")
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
            raise ValueError("partition Gym space drift")
        if self._episode is not None and (
            type(self._episode) is not HyperliquidPartitionEpisode
            or self._episode.digest != self._episode_digest
        ):
            raise ValueError("partition Gym episode drift")

    @property
    def environment_digest(self) -> str:
        self._require_context()
        return self._environment_digest

    @property
    def episode(self) -> HyperliquidPartitionEpisode:
        self._require_context()
        if self._episode is None:
            raise RuntimeError("partition Gym requires reset")
        return self._episode

    @property
    def flat_action(self) -> tuple[int, ...]:
        self._require_context()
        return tuple(row.index(0.0) + 1 for row in self._grid.signed_targets)

    def fresh(self) -> HyperliquidPartitionGymEnv:
        self._require_context()
        return HyperliquidPartitionGymEnv(
            self._opening,
            config=self._config,
            exposure_grid=self._grid,
            feature_view=self._feature_view,
        )

    def _observe(self) -> np.ndarray:
        assert self._episode is not None
        episode = self._episode
        session = episode.session
        portfolio, event = session.portfolio, session.current_event
        policy = portfolio.policy
        capital = policy.initial_quote
        values: list[Fraction | int] = []
        for i, (name, row, leverage, rule) in enumerate(
            zip(
                policy.symbols,
                event.rows,
                policy.selected_leverages,
                policy.rules.assets,
                strict=True,
            )
        ):
            scope_index = portfolio._scope_index(name)
            scope = portfolio.scopes[scope_index]
            position = scope.account.positions[scope.account._index(name)]
            tier = policy.rules.margin(
                name,
                signed_notional=position.mark_notional,
                selected_leverage=leverage,
                at_ns=event.timestamp_ns,
            )
            funding = event.funding[i] if event.funding else None
            values.extend(
                (
                    scope_index,
                    position.quantity,
                    position.mark_price,
                    position.entry_price or 0,
                    position.mark_notional / capital,
                    leverage,
                    tier.max_leverage,
                    int(tier.leverage_permitted),
                    rule.lot_size,
                    row.buy_price,
                    row.sell_price,
                    row.executable_quantity,
                    row.taker_fee_rate,
                    int(funding is not None),
                    0 if funding is None else funding.oracle_price,
                    0 if funding is None else funding.hourly_rate,
                )
            )
        gross = Fraction(0)
        for scope in portfolio.scopes:
            account, margin = scope.account, scope.margin
            gross += margin.gross_notional_quote
            partial = scope.hyperliquid_last_partial_ms
            cooldown = (
                0
                if partial is None
                else Fraction(
                    max(0, 30000 - (event.timestamp_ns // 1000000 - partial)), 30000
                )
            )
            flat_debt = (
                max(Fraction(0), -account.wallet_quote)
                if not margin.gross_notional_quote
                else Fraction(0)
            )
            values.extend(
                (
                    int(account.collateral_scope == "isolated"),
                    account.initial_wallet_quote / capital,
                    account.wallet_quote / capital,
                    account.equity_quote / capital,
                    margin.gross_notional_quote / capital,
                    margin.position_initial_quote / capital,
                    margin.maintenance_quote / capital,
                    margin.reserved_initial_quote / capital,
                    margin.reserved_fee_quote / capital,
                    margin.available_quote / capital,
                    margin.initial_deficit_quote / capital,
                    int(margin.maintenance_breached),
                    flat_debt / capital,
                    account.fees_quote / capital,
                    account.funding_pnl_quote / capital,
                    account.net_collateral_transfers_quote / capital,
                    cooldown,
                )
            )
        values.extend(
            (
                portfolio.wallet_quote / capital,
                portfolio.equity_quote / capital,
                portfolio.unallocated_quote / capital,
                gross / capital,
                portfolio.realized_debt_quote / capital,
                episode.peak_equity / capital,
                episode.max_drawdown,
                Fraction(event.timestamp_ns % HOUR_NS, HOUR_NS),
                Fraction(
                    event.timestamp_ns - self._opening.current_event.timestamp_ns, 10**9
                ),
                episode.remaining_actor_events,
                int(episode.terminated),
            )
        )
        try:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                observation = np.asarray([float(v) for v in values], dtype=np.float32)
        except OverflowError as error:
            raise UnrepresentablePartitionObservation() from error
        if any(v != 0 and x == 0 for v, x in zip(values, observation, strict=True)):
            raise UnrepresentablePartitionObservation()
        if self._feature_view is not None:
            try:
                suffix = self._feature_view.observe(
                    event.index, terminated=episode.terminated
                )
            except (ValueError, OverflowError, FloatingPointError) as error:
                raise UnrepresentablePartitionObservation() from error
            observation = np.concatenate((observation, suffix))
        if not self.observation_space.contains(observation):
            raise UnrepresentablePartitionObservation()
        return observation

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        self._require_context()
        if options is not None and (type(options) is not dict or options):
            raise ValueError("partition Gym reset options are unsupported")
        super().reset(seed=seed)
        self._done = True
        self._episode = HyperliquidPartitionEpisode.open(
            self._opening, config=self._config
        )
        self._episode_digest = self._episode.digest
        observation = self._observe()
        self._done = False
        return observation, {
            "observation_schema": self.observation_schema,
            "environment_digest": self.environment_digest,
            "episode_digest": self._episode_digest,
        }

    def step(
        self, action: object
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self._done or self._episode is None:
            raise RuntimeError("partition Gym requires reset")
        self._require_context()
        codes = self._grid.decode(action)
        targets = tuple(
            None if code == 0 else row[code - 1]
            for row, code in zip(self._grid.signed_targets, codes, strict=True)
        )
        result = self._episode.step(targets)
        self._done = True
        self._episode = result.after
        self._episode_digest = result.after.digest
        if result.terminated and not result.objective_endpoint_valid:
            raise IncompleteHyperliquidPartitionSettlement(result)
        try:
            observation = self._observe()
        except UnrepresentablePartitionObservation as error:
            raise UnrepresentablePartitionObservation(result) from error
        info: dict[str, object] = {
            "step_digest": result.digest,
            "episode_digest": result.after.digest,
            "step_receipt": result.payload(),
            "settlement_complete": result.settlement_complete,
            "objective_endpoint_valid": result.objective_endpoint_valid,
            "terminal_reason": result.after.terminal_reason,
        }
        self._done = result.terminated
        return observation, float(result.reward), result.terminated, False, info
