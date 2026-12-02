"""Opt-in Gym adapter over the same offline product-wallet numeric session.

The legacy shared-portfolio Gym and its training/bundle schemas are unchanged.
Only declared observed-event inputs are exposed; no future event row is read
for a decision or order sizing.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.hyperliquid import HOUR_NS, HyperliquidRules
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount
from trade_rl.simulation.stateful.hyperliquid_session import (
    HyperliquidPortfolioSession,
    HyperliquidSessionConfig,
    HyperliquidSessionStep,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid

OBSERVATION_SCHEMA = "hyperliquid_product_gym_observation_v1"
POSITION_FIELDS = (
    "quantity",
    "mark_price",
    "entry_price_or_zero",
    "signed_notional_per_capital",
    "selected_leverage",
    "buy_price",
    "sell_price",
    "observed_executable_quantity",
    "observed_fee_rate",
    "hourly_funding_present",
    "hourly_oracle_or_zero",
    "hourly_rate_or_zero",
)
ACCOUNT_FIELDS = (
    "wallet_per_capital",
    "equity_per_capital",
    "initial_margin_per_capital",
    "maintenance_margin_per_capital",
    "available_margin_per_capital",
    "peak_equity_per_capital",
    "max_drawdown",
    "fees_per_capital",
    "funding_per_capital",
    "hour_fraction",
    "partial_cooldown_remaining_fraction",
    "remaining_actor_events",
    "terminated",
)


class IncompleteHyperliquidSettlement(RuntimeError):
    """No valid learning endpoint: residual exposure is retained in the receipt."""

    def __init__(self, result: HyperliquidSessionStep) -> None:
        super().__init__(
            "product terminal settlement incomplete; residual exposure retained"
        )
        self.result = result


class HyperliquidPortfolioGymEnv(gym.Env):
    metadata = {"render_modes": []}
    observation_schema = OBSERVATION_SCHEMA

    def __init__(
        self,
        tape: HyperliquidEventTape,
        rules: HyperliquidRules,
        *,
        expected_tape_digest: str,
        config: HyperliquidSessionConfig,
        exposure_grid: ExposureActionGrid,
        published_dataset_artifact_digest: str | None = None,
    ) -> None:
        super().__init__()
        # Validate the entire declared context before allocating the Gym spaces.
        HyperliquidPortfolioSession(
            tape, rules, config=config, expected_tape_digest=expected_tape_digest
        )
        if (
            type(exposure_grid) is not ExposureActionGrid
            or exposure_grid.symbols != tuple(a.name for a in rules.assets)
            or any(
                w > min(v, config.risk_config.max_abs_weight)
                for w, v in zip(
                    exposure_grid.max_abs_weights,
                    config.selected_leverages,
                    strict=True,
                )
            )
        ):
            raise ValueError("product exposure grid differs from roster or risk limits")
        self._tape, self._rules, self._config, self._grid = (
            tape,
            rules,
            config,
            exposure_grid,
        )
        if published_dataset_artifact_digest is not None:
            if (
                type(published_dataset_artifact_digest) is not str
                or published_dataset_artifact_digest == "0" * 64
            ):
                raise ValueError(
                    "published Dataset artifact requires a native non-null digest"
                )
            require_sha256(
                published_dataset_artifact_digest,
                field="published Dataset artifact digest",
            )
        # Declaration only: evaluation's published input loader verifies bytes.
        self._published_dataset_artifact_digest = published_dataset_artifact_digest
        self._expected_tape_digest = expected_tape_digest
        self._environment_digest = content_digest(self.context_payload())
        self.action_space = spaces.MultiDiscrete(
            np.asarray(exposure_grid.action_counts, dtype=np.int64)
        )
        limit = np.finfo(np.float32).max
        self.observation_space = spaces.Box(
            low=-limit,
            high=limit,
            shape=(len(POSITION_FIELDS) * len(rules.assets) + len(ACCOUNT_FIELDS),),
            dtype=np.float32,
        )
        self._session: HyperliquidPortfolioSession | None = None
        self._done = True

    def context_payload(self) -> dict[str, object]:
        """Return the exact existing versioned environment declaration."""
        payload: dict[str, object] = {
            "schema": "hyperliquid_product_gym_context_v1",
            "observation_schema": OBSERVATION_SCHEMA,
            "position_fields": list(POSITION_FIELDS),
            "account_fields": list(ACCOUNT_FIELDS),
            "tape_digest": self._tape.digest,
            "rules_digest": self._rules.digest,
            "config": self._config.payload(),
            "exposure_grid": self._grid.payload(),
        }
        if self._published_dataset_artifact_digest is not None:
            payload["schema"] = "hyperliquid_published_product_gym_context_v1"
            payload["published_dataset_artifact_digest"] = (
                self._published_dataset_artifact_digest
            )
        return payload

    def semantic_payload(self) -> dict[str, object]:
        """Execution/observation semantics independent of a particular event tape."""
        self._require_context()
        context = self.context_payload()
        del context["tape_digest"]
        if self._published_dataset_artifact_digest is None:
            context["schema"] = "hyperliquid_product_gym_semantics_v1"
        else:
            del context["published_dataset_artifact_digest"]
            context["schema"] = "hyperliquid_published_product_gym_semantics_v1"
        return context

    def _require_context(self) -> None:
        if (
            type(self._tape) is not HyperliquidEventTape
            or type(self._rules) is not HyperliquidRules
            or type(self._config) is not HyperliquidSessionConfig
            or type(self._grid) is not ExposureActionGrid
            or (
                self._published_dataset_artifact_digest is not None
                and type(self._published_dataset_artifact_digest) is not str
            )
            or type(self._expected_tape_digest) is not str
            or self._expected_tape_digest != self._tape.digest
            or self.observation_schema != OBSERVATION_SCHEMA
            or content_digest(self.context_payload()) != self._environment_digest
        ):
            raise ValueError("product environment context drift")
        action, observation = self.action_space, self.observation_space
        limit = np.finfo(np.float32).max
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
            or observation.shape
            != (len(POSITION_FIELDS) * len(self._rules.assets) + len(ACCOUNT_FIELDS),)
            or observation.low.shape != observation.shape
            or observation.high.shape != observation.shape
            or not np.all(observation.low == -limit)
            or not np.all(observation.high == limit)
        ):
            raise ValueError("product environment space drift")

    @property
    def environment_digest(self) -> str:
        self._require_context()
        return self._environment_digest

    def fresh(self) -> HyperliquidPortfolioGymEnv:
        """Create an independent session over the same pinned declarations."""
        self._require_context()
        return HyperliquidPortfolioGymEnv(
            self._tape,
            self._rules,
            expected_tape_digest=self._expected_tape_digest,
            config=self._config,
            exposure_grid=self._grid,
            published_dataset_artifact_digest=self._published_dataset_artifact_digest,
        )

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

    @property
    def account(self) -> FuturesMarginAccount:
        if self._session is None:
            raise RuntimeError("product environment must be reset")
        return self._session.account

    def _observe(self, *, terminated: bool) -> np.ndarray:
        assert self._session is not None
        s = self._session
        a = s.account.account
        event = s.current_event
        capital = a.initial_wallet_quote
        values: list[float] = []
        for i, (p, row) in enumerate(zip(a.positions, event.rows, strict=True)):
            f = event.funding[i] if event.funding else None
            values.extend(
                float(v)
                for v in (
                    p.quantity,
                    p.mark_price,
                    p.entry_price or 0,
                    p.mark_notional / capital,
                    p.contract.long_leverage,
                    row.buy_price,
                    row.sell_price,
                    row.executable_quantity,
                    row.taker_fee_rate,
                    int(f is not None),
                    0 if f is None else f.oracle_price,
                    0 if f is None else f.hourly_rate,
                )
            )
        margin = s.account.margin
        partial = s.account.hyperliquid_last_partial_ms
        cooldown = (
            0.0
            if partial is None
            else max(0, 30_000 - (event.timestamp_ns // 1_000_000 - partial)) / 30_000
        )
        values.extend(
            float(v)
            for v in (
                a.wallet_quote / capital,
                a.equity_quote / capital,
                margin.position_initial_quote / capital,
                margin.maintenance_quote / capital,
                margin.available_quote / capital,
                s.peak_equity / capital,
                s.max_drawdown,
                a.fees_quote / capital,
                a.funding_pnl_quote / capital,
                (event.timestamp_ns % HOUR_NS) / HOUR_NS,
                cooldown,
                s.remaining_actor_events,
                int(terminated),
            )
        )
        with np.errstate(over="ignore", invalid="ignore"):
            observation = np.asarray(values, dtype=np.float32)
        if not self.observation_space.contains(observation):
            raise ValueError("product observation is not representable in Gym schema")
        return observation

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        self._require_context()
        if options:
            raise ValueError("product Gym reset options are unsupported")
        super().reset(seed=seed)
        self._done = True
        self._session = HyperliquidPortfolioSession(
            self._tape,
            self._rules,
            config=self._config,
            expected_tape_digest=self._expected_tape_digest,
        )
        observation = self._observe(terminated=False)
        self._done = False
        return observation, {
            "observation_schema": OBSERVATION_SCHEMA,
            "environment_digest": self.environment_digest,
            "tape_digest": self._tape.digest,
        }

    def step(
        self, action: object
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self._done or self._session is None:
            raise RuntimeError("product environment requires reset")
        codes = self.decode_action(action)
        targets = tuple(
            None if code == 0 else row[code - 1]
            for row, code in zip(self._grid.signed_targets, codes, strict=True)
        )
        result = self._session.step(targets)
        # Once committed, any failure in observation or terminal validation
        # poisons this episode rather than allowing an action replay.
        self._done = True
        if result.terminated and not result.objective_endpoint_valid:
            raise IncompleteHyperliquidSettlement(result)
        observation = self._observe(terminated=result.terminated)
        info: dict[str, object] = {
            "step_digest": result.digest,
            "account_digest": result.after.digest,
            "event_receipts": [t.event.payload() for t in result.transitions],
            "step_receipt": result.payload(),
            "settlement_complete": result.settlement_complete,
            "objective_endpoint_valid": result.objective_endpoint_valid,
        }
        self._done = result.terminated
        return observation, float(result.reward), result.terminated, False, info
