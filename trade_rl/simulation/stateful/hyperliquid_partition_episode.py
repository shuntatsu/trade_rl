"""Immutable weighted episode over the existing exact partition cursor.

Only the native cursor books fills, funding and liquidation.
The episode owns actor/terminal timing and observed endpoint risk history.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ONE,
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
)
from trade_rl.simulation.product_accounts.event import _digest
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.isolated import (
    HyperliquidCollateralPolicy,
    HyperliquidCollateralPortfolio,
)
from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
    HyperliquidCollateralSession,
    HyperliquidCollateralSettlement,
    HyperliquidPartitionWeightConfig,
    HyperliquidPartitionWeightStep,
    PartitionWeightTargets,
)


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionEpisodeConfig:
    weights: HyperliquidPartitionWeightConfig
    terminal_reserve_events: int

    def __post_init__(self) -> None:
        if (
            type(self.weights) is not HyperliquidPartitionWeightConfig
            or type(self.terminal_reserve_events) is not int
            or self.terminal_reserve_events < 1
        ):
            raise ValueError("invalid partition episode config")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_episode_config_v1",
            "weights": self.weights.payload(),
            "terminal_reserve_events": self.terminal_reserve_events,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _distress_reason(portfolio: HyperliquidCollateralPortfolio) -> str | None:
    if portfolio.equity_quote <= ZERO:
        return "parent_nonpositive"
    if any(
        scope.account.equity_quote < ZERO
        or (
            scope.account.equity_quote == ZERO
            and any(p.quantity for p in scope.account.positions)
        )
        for scope in portfolio.scopes
    ):
        return "scope_distress"
    return None


def _observe_equity(
    equity: Fraction, peak: Fraction, drawdown: Fraction
) -> tuple[Fraction, Fraction]:
    peak = max(peak, equity)
    return peak, amount(
        max(drawdown, min(ONE, (peak - equity) / peak)),
        "episode maximum drawdown",
        nonnegative=True,
    )


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionEpisode:
    session: HyperliquidCollateralSession
    config: HyperliquidPartitionEpisodeConfig
    peak_equity: Fraction
    max_drawdown: Fraction
    actor_steps: int
    terminal_reason: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self.session) is not HyperliquidCollateralSession
            or type(self.config) is not HyperliquidPartitionEpisodeConfig
        ):
            raise ValueError("episode requires native cursor and config")
        if any(
            scope.account.external_clearing_operations
            for scope in self.session.portfolio.scopes
        ):
            raise ValueError(
                "ordinary partition episode rejects external clearing history"
            )
        first, last = self.session.event_window
        stop = last - self.config.terminal_reserve_events
        if stop <= first:
            raise ValueError("partition episode has no actor window")
        steps = revision(self.actor_steps)
        if steps == 0:
            self._require_pristine()
        index = self.session.portfolio.mark_index
        equity = self.session.portfolio.equity_quote
        capital = self.session.portfolio.policy.initial_quote
        amount(self.peak_equity, "episode peak equity", positive=True)
        amount(self.max_drawdown, "episode maximum drawdown", nonnegative=True)
        if (
            self.peak_equity < max(capital, equity)
            or self.max_drawdown > ONE
            or self.max_drawdown
            < min(ONE, (self.peak_equity - equity) / self.peak_equity)
        ):
            raise ValueError("episode peak or drawdown history differs")
        if any(
            scope.order_book.active_orders for scope in self.session.portfolio.scopes
        ):
            raise ValueError("episode cannot retain pending orders")
        reason = self.terminal_reason
        if reason is not None and (
            type(reason) is not str
            or reason not in ("actor_window", "parent_nonpositive", "scope_distress")
        ):
            raise ValueError("invalid partition terminal reason")
        if (
            steps > stop - first
            or (
                not self.terminated
                and (
                    reason is not None
                    or index != first + steps
                    or index >= stop
                    or _distress_reason(self.session.portfolio) is not None
                )
            )
            or (
                self.terminated
                and (
                    not steps
                    or reason is None
                    or (reason == "actor_window" and steps != stop - first)
                    or (reason == "parent_nonpositive" and self.max_drawdown != ONE)
                )
            )
        ):
            raise ValueError("episode actor or terminal state differs")
        if steps == 0:
            if self.peak_equity != capital or self.max_drawdown:
                raise ValueError("episode opening drawdown differs")

    def _require_pristine(self) -> None:
        session = self.session
        if session.portfolio.mark_index != session.event_window[0]:
            raise ValueError("episode requires pristine opening cursor")
        event = session.current_event
        policy = session.portfolio.policy
        opened = HyperliquidCollateralPortfolio.open(
            policy,
            event,
            expected_policy_digest=policy.digest,
            expected_event_digest=event.digest,
        )
        if session.portfolio != opened:
            raise ValueError("episode requires pristine opening cursor")

    @classmethod
    def open(
        cls,
        session: HyperliquidCollateralSession,
        *,
        config: HyperliquidPartitionEpisodeConfig,
    ) -> HyperliquidPartitionEpisode:
        if type(session) is not HyperliquidCollateralSession:
            raise ValueError("episode requires native opening cursor")
        if session.portfolio.mark_index != session.event_window[0] or any(
            scope.order_book.active_orders for scope in session.portfolio.scopes
        ):
            raise ValueError("episode requires pristine opening cursor")
        return cls(session, config, session.portfolio.policy.initial_quote, ZERO, 0)

    @property
    def terminated(self) -> bool:
        return self.session.at_end

    @property
    def settlement_complete(self) -> bool:
        return self.session.cash_settled

    @property
    def remaining_actor_events(self) -> int:
        return (
            0
            if self.terminated
            else (
                self.session.event_window[1]
                - self.config.terminal_reserve_events
                - self.session.portfolio.mark_index
            )
        )

    def step(self, targets: PartitionWeightTargets) -> HyperliquidPartitionEpisodeStep:
        if self.terminated or self.remaining_actor_events <= 0:
            raise RuntimeError("partition episode is not accepting actor actions")
        before_equity = self.session.portfolio.equity_quote
        capital = self.session.portfolio.policy.initial_quote
        actor = self.session.step_weights(
            targets, config=self.config.weights, drawdown=self.max_drawdown
        )
        session = actor.after
        peak, drawdown = _observe_equity(
            session.portfolio.equity_quote, self.peak_equity, self.max_drawdown
        )
        terminal = None
        stop = session.event_window[1] - self.config.terminal_reserve_events
        reason = _distress_reason(session.portfolio)
        if reason is None and session.portfolio.mark_index >= stop:
            reason = "actor_window"
        if reason is not None:
            terminal = session.settle_terminal(
                price_buffer_rate=self.config.weights.price_buffer_rate,
                fee_rate_ceiling=self.config.weights.fee_rate_ceiling,
            )
            # A partition event is atomic. Track its complete parent endpoint,
            # never intermediate mixtures of already processed and unprocessed scopes.
            for row in terminal.steps:
                if row.event is not None:
                    peak, drawdown = _observe_equity(
                        row.event.after.equity_quote, peak, drawdown
                    )
            session = terminal.after
        after = HyperliquidPartitionEpisode(
            session, self.config, peak, drawdown, self.actor_steps + 1, reason
        )
        reward = amount(
            (session.portfolio.equity_quote - before_equity) / capital,
            "episode fixed-capital reward",
        )
        if reward != actor.reward + (ZERO if terminal is None else terminal.reward):
            raise ValueError("episode rewards do not reconcile")
        result = HyperliquidPartitionEpisodeStep(
            self.digest, actor, terminal, after, reward
        )
        _ = result.digest
        return result

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_episode_v1",
            "config_digest": self.config.digest,
            "session": self.session.payload(),
            "session_digest": self.session.digest,
            "peak_equity": str(self.peak_equity),
            "max_drawdown": str(self.max_drawdown),
            "actor_steps": self.actor_steps,
            "terminal_reason": self.terminal_reason,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        tape: HyperliquidEventTape,
        policy: HyperliquidCollateralPolicy,
        config: HyperliquidPartitionEpisodeConfig,
        expected_tape_digest: str,
        expected_policy_digest: str,
        expected_config_digest: str,
        expected_digest: str,
        expected_dataset_artifact_digest: str | None = None,
    ) -> HyperliquidPartitionEpisode:
        """Restore a trusted pinned snapshot; historical proof requires replay."""
        _digest(expected_digest, "partition episode")
        _digest(expected_config_digest, "partition episode config")
        if (
            type(config) is not HyperliquidPartitionEpisodeConfig
            or config.digest != expected_config_digest
        ):
            raise ValueError("episode config pin differs")
        p = record(
            value,
            {
                "schema",
                "config_digest",
                "session",
                "session_digest",
                "peak_equity",
                "max_drawdown",
                "actor_steps",
                "terminal_reason",
            },
            field="partition episode",
        )
        if p["config_digest"] != expected_config_digest:
            raise ValueError("episode config digest differs")
        session = HyperliquidCollateralSession.from_payload(
            p["session"],
            tape=tape,
            policy=policy,
            expected_tape_digest=expected_tape_digest,
            expected_policy_digest=expected_policy_digest,
            expected_digest=p["session_digest"],
            expected_dataset_artifact_digest=expected_dataset_artifact_digest,
        )
        result = cls(
            session,
            config,
            fraction(p["peak_equity"], "episode peak"),
            fraction(p["max_drawdown"], "episode drawdown"),
            revision(p["actor_steps"]),
            p["terminal_reason"],
        )
        require_payload(result.payload(), value, expected_digest)
        return result


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionEpisodeStep:
    before_digest: str
    actor: HyperliquidPartitionWeightStep
    terminal: HyperliquidCollateralSettlement | None
    after: HyperliquidPartitionEpisode
    reward: Fraction

    @property
    def terminated(self) -> bool:
        return self.after.terminated

    @property
    def settlement_complete(self) -> bool:
        return self.after.settlement_complete

    @property
    def objective_endpoint_valid(self) -> bool:
        return self.settlement_complete

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_episode_step_v1",
            "before_digest": self.before_digest,
            "actor": self.actor.payload(),
            "terminal": None if self.terminal is None else self.terminal.payload(),
            "after_digest": self.after.digest,
            "reward": str(self.reward),
            "terminated": self.terminated,
            "settlement_complete": self.settlement_complete,
            "objective_endpoint_valid": self.objective_endpoint_valid,
            "terminal_reason": self.after.terminal_reason,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def verify_partition_episode_step(
    before: HyperliquidPartitionEpisode, value: object, *, expected_digest: str
) -> HyperliquidPartitionEpisodeStep:
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "actor",
            "terminal",
            "after_digest",
            "reward",
            "terminated",
            "settlement_complete",
            "objective_endpoint_valid",
            "terminal_reason",
        },
        field="partition episode step",
    )
    if (
        type(before) is not HyperliquidPartitionEpisode
        or p["before_digest"] != before.digest
    ):
        raise ValueError("episode step context differs")
    actor = p["actor"]
    if type(actor) is not dict or any(type(k) is not str for k in actor):
        raise ValueError("episode actor receipt must be a native object")
    targets = actor.get("requested_weights")
    if type(targets) is not list:
        raise ValueError("episode actor targets must be a native list")
    result = before.step(tuple(targets))
    require_payload(result.payload(), value, expected_digest)
    return result
