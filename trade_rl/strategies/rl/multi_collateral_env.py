"""Opt-in raw observation Gym adapter for the exact weighted collateral episode."""

from __future__ import annotations

from fractions import Fraction

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.stateful.multi_collateral_episode import (
    MultiCollateralEpisode,
    MultiCollateralEpisodeConfig,
    MultiCollateralEpisodeStep,
)
from trade_rl.simulation.stateful.multi_collateral_session import MultiCollateralSession
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.multi_collateral_features import (
    MultiCollateralFeatureTransform,
    MultiCollateralFeatureView,
)

OBSERVATION_SCHEMA = "local_multi_collateral_gym_observation_v1"
_FEATURE_OBSERVATION_SCHEMA = "local_multi_collateral_feature_gym_observation_v1"
POSITION_FIELDS = (
    "quantity",
    "mark_price",
    "entry_price_or_zero",
    "signed_notional_per_capital",
    "contract_multiplier",
    "long_leverage",
    "short_leverage",
    "maintenance_rate",
    "buy_price",
    "sell_price",
    "executable_contracts",
    "lot_size",
    "execution_fee_rate",
    "liquidation_fee_rate",
    "funding_present",
    "funding_price_or_zero",
    "funding_rate",
)
COLLATERAL_FIELDS = (
    "owned_units",
    "mark_quote",
    "buy_quote",
    "sell_quote",
    "remaining_capacity_units",
    "eligible_cap_units",
    "initial_margin_ratio",
    "maintenance_margin_ratio",
    "owned_value_per_capital",
    "fee_rate",
)
ACCOUNT_FIELDS = (
    "wallet_per_capital",
    "economic_equity_per_capital",
    "initial_margin_equity_per_capital",
    "maintenance_margin_equity_per_capital",
    "initial_requirement_per_capital",
    "maintenance_requirement_per_capital",
    "available_margin_per_capital",
    "gross_notional_per_capital",
    "maintenance_breached",
    "derivative_fees_per_capital",
    "funding_per_capital",
    "conversion_fees_per_capital",
    "peak_equity_per_capital",
    "max_drawdown",
    "elapsed_seconds",
    "remaining_actor_events",
    "terminated",
)


class IncompleteMultiCollateralSettlement(RuntimeError):
    def __init__(self, result: MultiCollateralEpisodeStep) -> None:
        super().__init__("multi-collateral terminal settlement incomplete")
        self.result = result


class MultiCollateralGymEnv(gym.Env):
    """Raw offline observations, fixed-capital reward, explicit HOLD and flat.

    The supplied opening cursor must already have been verified by its caller.
    Dataset artifact binding is preserved, not authenticated by this adapter.
    """

    metadata = {"render_modes": []}
    observation_schema = OBSERVATION_SCHEMA

    def __init__(
        self,
        opening: MultiCollateralSession,
        *,
        config: MultiCollateralEpisodeConfig,
        exposure_grid: ExposureActionGrid,
        feature_view: MultiCollateralFeatureView | None = None,
    ) -> None:
        super().__init__()
        MultiCollateralEpisode.open(opening, config=config)
        if (
            type(exposure_grid) is not ExposureActionGrid
            or exposure_grid.symbols != opening.policy.symbols
            or any(
                row[-1]
                > min(
                    float(contract.long_leverage),
                    config.weights.risk_config.max_abs_weight,
                )
                or -row[0]
                > min(
                    float(contract.short_leverage),
                    config.weights.risk_config.max_abs_weight,
                )
                for row, contract in zip(
                    exposure_grid.signed_targets, opening.policy.contracts, strict=True
                )
            )
        ):
            raise ValueError(
                "multi-collateral exposure grid differs from roster or risk"
            )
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
        self._episode: MultiCollateralEpisode | None = None
        self._episode_digest: str | None = None
        self._done = True

    def _require_feature_view(self) -> None:
        view = self._feature_view
        if view is not None and (
            type(view) is not MultiCollateralFeatureView
            or view.tape.digest != self._opening.tape_digest
            or view.dataset.dataset_id != self._opening.state.dataset_id
            or view.config.digest != self._config.digest
            or view.dataset_artifact_digest
            != self._opening.published_dataset_artifact_digest
        ):
            raise ValueError(
                "multi-collateral feature view differs from opening context"
            )

    def _resolved_observation_schema(self) -> str:
        return (
            OBSERVATION_SCHEMA
            if self._feature_view is None
            else _FEATURE_OBSERVATION_SCHEMA
        )

    @property
    def fitted_feature_transform(self) -> MultiCollateralFeatureTransform | None:
        self._require_context()
        return None if self._feature_view is None else self._feature_view.transform

    def require_training_feature_scope(self) -> None:
        self._require_context()
        if self._feature_view is not None:
            self._feature_view.require_training_fit()

    def _observation_shape(self) -> tuple[int]:
        return (
            len(POSITION_FIELDS) * len(self._opening.policy.symbols)
            + len(COLLATERAL_FIELDS) * len(self._opening.policy.collateral.assets)
            + len(ACCOUNT_FIELDS)
            + (0 if self._feature_view is None else self._feature_view.width),
        )

    def context_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_multi_collateral_gym_context_v1",
            "observation_schema": self._resolved_observation_schema(),
            "position_fields": list(POSITION_FIELDS),
            "collateral_fields": list(COLLATERAL_FIELDS),
            "account_fields": list(ACCOUNT_FIELDS),
            "opening_session_digest": self._opening.digest,
            "policy_digest": self._opening.policy.digest,
            "published_dataset_artifact_digest": self._opening.published_dataset_artifact_digest,
            "config": self._config.payload(),
            "exposure_grid": self._grid.payload(),
        }
        if self._feature_view is not None:
            payload["schema"] = "local_multi_collateral_feature_gym_context_v1"
            payload["feature_view"] = self._feature_view.context_payload()
        return payload

    def semantic_payload(self) -> dict[str, object]:
        """Window-independent economics and observation contract, not data authority."""
        self._require_context()
        context = self.context_payload()
        del context["opening_session_digest"]
        del context["policy_digest"]
        context["schema"] = "local_multi_collateral_gym_semantics_v1"
        context["published_mode"] = (
            context.pop("published_dataset_artifact_digest") is not None
        )
        policy = self._opening.policy
        payload = policy.payload()
        collateral = policy.collateral.payload()
        del collateral["dataset_id"]
        payload["collateral_policy"] = collateral
        rules = []
        for rule in policy.liquidation_rules:
            row = rule.payload()
            for field in (
                "dataset_id",
                "known_at_index",
                "effective_from_index",
                "valid_until_index",
            ):
                del row[field]
            rules.append(row)
        payload["liquidation_rules"] = rules
        context["event_policy"] = payload
        if self._feature_view is not None:
            context["schema"] = "local_multi_collateral_feature_gym_semantics_v1"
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
        """Original gross marked capital, including owned nonquote inventory."""
        self._require_context()
        return self._opening.state.account.initial_capital_quote

    def decode_action(self, action: object) -> tuple[int, ...]:
        self._require_context()
        return self._grid.decode(action)

    def _require_context(self) -> None:
        self._require_feature_view()
        if (
            type(self._opening) is not MultiCollateralSession
            or type(self._config) is not MultiCollateralEpisodeConfig
            or type(self._grid) is not ExposureActionGrid
            or self.observation_schema != self._resolved_observation_schema()
            or content_digest(self.context_payload()) != self._environment_digest
        ):
            raise ValueError("multi-collateral Gym context drift")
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
            raise ValueError("multi-collateral Gym space drift")
        if self._episode is not None and (
            type(self._episode) is not MultiCollateralEpisode
            or self._episode.digest != self._episode_digest
        ):
            raise ValueError("multi-collateral Gym episode drift")

    @property
    def environment_digest(self) -> str:
        self._require_context()
        return self._environment_digest

    @property
    def episode(self) -> MultiCollateralEpisode:
        self._require_context()
        if self._episode is None:
            raise RuntimeError("multi-collateral Gym requires reset")
        return self._episode

    @property
    def flat_action(self) -> tuple[int, ...]:
        self._require_context()
        return tuple(row.index(0.0) + 1 for row in self._grid.signed_targets)

    def fresh(self) -> MultiCollateralGymEnv:
        self._require_context()
        return MultiCollateralGymEnv(
            self._opening,
            config=self._config,
            exposure_grid=self._grid,
            feature_view=self._feature_view,
        )

    def _observe(self) -> np.ndarray:
        assert self._episode is not None
        episode = self._episode
        session = episode.session
        state, event = session.state, session.current_event
        account, margin = state.account, state.margin
        capital = account.initial_capital_quote
        inventory = account.collateral
        assert inventory is not None
        values: list[Fraction | int] = []
        for pos, row, rule in zip(
            account.positions, event.rows, session.policy.liquidation_rules, strict=True
        ):
            values.extend(
                (
                    pos.quantity,
                    pos.mark_price,
                    pos.entry_price or 0,
                    pos.mark_notional / capital,
                    pos.contract.multiplier,
                    pos.contract.long_leverage,
                    pos.contract.short_leverage,
                    pos.contract.maintenance_rate,
                    row.buy_price,
                    row.sell_price,
                    row.executable_contracts,
                    rule.lot_size,
                    rule.execution_fee_rate,
                    rule.liquidation_fee_rate,
                    int(row.funding_price_quote is not None),
                    row.funding_price_quote or 0,
                    row.funding_rate,
                )
            )
        for units, used, price, asset_rule in zip(
            inventory.quantities,
            inventory.used_capacity_units,
            inventory.observation.prices,
            inventory.policy.assets,
            strict=True,
        ):
            values.extend(
                (
                    units,
                    price.mark_quote,
                    price.buy_quote,
                    price.sell_quote,
                    price.executable_units - used,
                    asset_rule.max_eligible_units,
                    asset_rule.initial_ratio,
                    asset_rule.maintenance_ratio,
                    units * price.mark_quote / capital,
                    price.fee_rate,
                )
            )
        values.extend(
            (
                account.wallet_quote / capital,
                account.equity_quote / capital,
                account.initial_margin_equity_quote / capital,
                account.maintenance_margin_equity_quote / capital,
                margin.position_initial_quote / capital,
                margin.maintenance_quote / capital,
                margin.available_quote / capital,
                margin.gross_notional_quote / capital,
                int(margin.maintenance_breached),
                account.fees_quote / capital,
                account.funding_pnl_quote / capital,
                inventory.conversion_fees_quote / capital,
                episode.peak_equity / capital,
                episode.max_drawdown,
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
            raise ValueError(
                "multi-collateral observation is not representable"
            ) from error
        if any(v != 0 and x == 0 for v, x in zip(values, observation, strict=True)):
            raise ValueError("multi-collateral observation is not representable")
        if self._feature_view is not None:
            observation = np.concatenate(
                (
                    observation,
                    self._feature_view.observe(
                        event.index, terminated=episode.terminated
                    ),
                )
            )
        if not self.observation_space.contains(observation):
            raise ValueError("multi-collateral observation is not representable")
        return observation

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        self._require_context()
        if options is not None and (type(options) is not dict or options):
            raise ValueError("multi-collateral Gym reset options are unsupported")
        super().reset(seed=seed)
        self._done = True
        self._episode = MultiCollateralEpisode.open(self._opening, config=self._config)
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
            raise RuntimeError("multi-collateral Gym requires reset")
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
            raise IncompleteMultiCollateralSettlement(result)
        observation = self._observe()
        info: dict[str, object] = {
            "step_digest": result.digest,
            "episode_digest": result.after.digest,
            "step_receipt": result.payload(),
            "settlement_complete": result.settlement_complete,
            "objective_endpoint_valid": result.objective_endpoint_valid,
        }
        self._done = result.terminated
        return observation, float(result.reward), result.terminated, False, info
