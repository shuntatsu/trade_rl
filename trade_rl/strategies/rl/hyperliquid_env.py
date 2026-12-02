"""Opt-in Gym adapter over the same offline product-wallet numeric session.

The legacy shared-portfolio Gym and its training/bundle schemas are unchanged.
Only declared observed-event inputs are exposed; no future event row is read
for a decision or order sizing.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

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
        self._expected_tape_digest = expected_tape_digest
        self._environment_digest = content_digest(
            {
                "schema": "hyperliquid_product_gym_context_v1",
                "observation_schema": OBSERVATION_SCHEMA,
                "position_fields": list(POSITION_FIELDS),
                "account_fields": list(ACCOUNT_FIELDS),
                "tape_digest": tape.digest,
                "rules_digest": rules.digest,
                "config": config.payload(),
                "exposure_grid": exposure_grid.payload(),
            }
        )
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

    @property
    def environment_digest(self) -> str:
        return self._environment_digest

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
        codes = self._grid.decode(action)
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
