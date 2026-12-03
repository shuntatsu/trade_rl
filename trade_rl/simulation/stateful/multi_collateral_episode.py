"""Immutable weighted episode over the existing exact multi-collateral cursor.

Only the native cursor books fills, funding, conversions and liquidation.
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
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.collateral_event import (
    MultiCollateralEventPolicy,
)
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.simulation.quantities import exact_quantity
from trade_rl.simulation.stateful.multi_collateral_allocation import (
    CollateralAllocation,
    CollateralAllocationConfig,
    CollateralTargets,
    allocate_collateral,
)
from trade_rl.simulation.stateful.multi_collateral_session import (
    MultiCollateralSession,
    MultiCollateralSettlement,
    MultiCollateralWeightConfig,
    MultiCollateralWeightStep,
    WeightTargets,
)


@dataclass(frozen=True, slots=True)
class MultiCollateralEpisodeConfig:
    weights: MultiCollateralWeightConfig
    terminal_reserve_events: int
    allocation: CollateralAllocationConfig | None = None

    def __post_init__(self) -> None:
        if (
            type(self.weights) is not MultiCollateralWeightConfig
            or type(self.terminal_reserve_events) is not int
            or self.terminal_reserve_events < 1
            or (
                self.allocation is not None
                and type(self.allocation) is not CollateralAllocationConfig
            )
        ):
            raise ValueError("invalid multi-collateral episode config")

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_multi_collateral_episode_config_v1",
            "weights": self.weights.payload(),
            "terminal_reserve_events": self.terminal_reserve_events,
        }
        if self.allocation is not None:
            payload.update(
                schema="local_multi_collateral_joint_episode_config_v1",
                allocation=self.allocation.payload(),
                allocation_clock="current_row_sell_buy_then_next_event_futures",
                purchase_drawdown_gate="strict_floor_and_sticky_stop",
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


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
class MultiCollateralEpisode:
    session: MultiCollateralSession
    config: MultiCollateralEpisodeConfig
    peak_equity: Fraction
    max_drawdown: Fraction
    actor_steps: int

    def __post_init__(self) -> None:
        if (
            type(self.session) is not MultiCollateralSession
            or type(self.config) is not MultiCollateralEpisodeConfig
        ):
            raise ValueError("episode requires native cursor and config")
        if self.session.state.account.external_clearing_operations:
            raise ValueError(
                "ordinary multi-collateral episode rejects external clearing history"
            )
        if self.config.allocation is not None:
            inventory = self.session.state.account.collateral
            if (
                self.session.policy.owned_collateral_risk is None
                or inventory is None
                or len(self.config.allocation.lot_units) != len(inventory.quantities)
            ):
                raise ValueError(
                    "joint allocation requires v4 policy and matching lot roster"
                )
            if not self.terminated and any(
                (q / lot).denominator != 1
                for q, lot in zip(
                    inventory.quantities, self.config.allocation.lot_units, strict=True
                )
            ):
                raise ValueError(
                    "joint allocation inventory differs from declared lots"
                )
        first, last = self.session.event_window
        stop = last - self.config.terminal_reserve_events
        if stop <= first:
            raise ValueError("multi-collateral episode has no actor window")
        steps = revision(self.actor_steps)
        index = self.session.state.mark_index
        equity = self.session.state.account.equity_quote
        capital = self.session.state.account.initial_capital_quote
        amount(self.peak_equity, "episode peak equity", positive=True)
        amount(self.max_drawdown, "episode maximum drawdown", nonnegative=True)
        if (
            self.peak_equity < max(capital, equity)
            or self.max_drawdown > ONE
            or self.max_drawdown
            < min(ONE, (self.peak_equity - equity) / self.peak_equity)
        ):
            raise ValueError("episode peak or drawdown history differs")
        if self.session.state.order_book.active_orders:
            raise ValueError("episode cannot retain pending orders")
        if (
            steps > stop - first
            or (
                not self.terminated
                and (index != first + steps or index >= stop or equity <= ZERO)
            )
            or (
                self.terminated
                and (not steps or (steps < stop - first and self.max_drawdown != ONE))
            )
        ):
            raise ValueError("episode actor or terminal state differs")
        if steps == 0:
            self._require_pristine()
            if self.peak_equity != capital or self.max_drawdown:
                raise ValueError("episode opening drawdown differs")

    def _require_pristine(self) -> None:
        session = self.session
        if session.state.mark_index != session.event_window[0]:
            raise ValueError("episode requires pristine opening cursor")
        event = session.current_event
        opened = session.policy.open_flat(
            event,
            expected_policy_digest=session.policy.digest,
            expected_event_digest=event.digest,
        )
        if session.state != opened:
            raise ValueError("episode requires pristine opening cursor")

    @classmethod
    def open(
        cls, session: MultiCollateralSession, *, config: MultiCollateralEpisodeConfig
    ) -> MultiCollateralEpisode:
        if type(session) is not MultiCollateralSession:
            raise ValueError("episode requires native opening cursor")
        if (
            session.state.mark_index != session.event_window[0]
            or session.state.order_book.active_orders
        ):
            raise ValueError("episode requires pristine opening cursor")
        # Compare the complete opening state before constructing risk history.
        event = session.current_event
        if session.state != session.policy.open_flat(
            event,
            expected_policy_digest=session.policy.digest,
            expected_event_digest=event.digest,
        ):
            raise ValueError("episode requires pristine opening cursor")
        return cls(
            session, config, session.state.account.initial_capital_quote, ZERO, 0
        )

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
                - self.session.state.mark_index
            )
        )

    @property
    def purchase_equity_floor(self) -> Fraction:
        """Current exact floor for new collateral purchases, including sticky stop."""
        if self.config.allocation is None:
            raise ValueError("purchase floor requires joint allocation config")
        stop = exact_quantity(float(self.config.weights.risk_config.drawdown_stop))
        floor = self.peak_equity * (ONE - stop)
        if self.max_drawdown >= stop:
            floor = max(floor, self.session.state.account.equity_quote)
        return amount(floor, "allocation purchase equity floor", nonnegative=True)

    def step(
        self,
        targets: WeightTargets,
        *,
        collateral_targets: CollateralTargets | None = None,
    ) -> MultiCollateralEpisodeStep:
        if self.terminated or self.remaining_actor_events <= 0:
            raise RuntimeError(
                "multi-collateral episode is not accepting actor actions"
            )
        before_equity = self.session.state.account.equity_quote
        capital = self.session.state.account.initial_capital_quote
        session = self.session
        peak, drawdown = self.peak_equity, self.max_drawdown
        allocation = None
        if (self.config.allocation is None) != (collateral_targets is None):
            raise ValueError("joint allocation targets require matching episode config")
        if self.config.allocation is not None and collateral_targets is not None:
            allocation = allocate_collateral(
                session,
                collateral_targets,
                config=self.config.allocation,
                purchase_equity_floor=self.purchase_equity_floor,
                clip_to_budget=True,
            )
            for conversion in allocation.conversions:
                peak, drawdown = _observe_equity(
                    conversion.after.account.equity_quote, peak, drawdown
                )
            session = allocation.after
        allocation_insolvent = session.state.account.equity_quote <= ZERO
        actor = session.step_weights(
            targets, config=self.config.weights, drawdown=drawdown
        )
        session = actor.after
        peak, drawdown = _observe_equity(
            session.state.account.equity_quote, peak, drawdown
        )
        terminal = None
        stop = session.event_window[1] - self.config.terminal_reserve_events
        if (
            session.state.mark_index >= stop
            or session.state.account.equity_quote <= ZERO
            or allocation_insolvent
        ):
            terminal = session.settle_terminal(
                price_buffer_rate=self.config.weights.price_buffer_rate
            )
            # Observe every native event endpoint and each explicit conversion.
            # Do not treat intermediate arithmetic within one atomic fill as a mark.
            for row in terminal.steps:
                for conversion in row.conversions:
                    peak, drawdown = _observe_equity(
                        conversion.after.account.equity_quote, peak, drawdown
                    )
                if row.event is not None:
                    peak, drawdown = _observe_equity(
                        row.event.after.account.equity_quote, peak, drawdown
                    )
            session = terminal.after
        after = MultiCollateralEpisode(
            session, self.config, peak, drawdown, self.actor_steps + 1
        )
        reward = amount(
            (session.state.account.equity_quote - before_equity) / capital,
            "episode fixed-capital reward",
        )
        if reward != (
            ZERO if allocation is None else allocation.reward
        ) + actor.reward + (ZERO if terminal is None else terminal.reward):
            raise ValueError("episode rewards do not reconcile")
        result = MultiCollateralEpisodeStep(
            self.digest, actor, terminal, after, reward, allocation
        )
        _ = result.digest
        return result

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_multi_collateral_episode_v1"
            if self.config.allocation is None
            else "local_multi_collateral_joint_episode_v1",
            "config_digest": self.config.digest,
            "session": self.session.payload(),
            "session_digest": self.session.digest,
            "peak_equity": str(self.peak_equity),
            "max_drawdown": str(self.max_drawdown),
            "actor_steps": self.actor_steps,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        tape: MultiCollateralEventTape,
        policy: MultiCollateralEventPolicy,
        config: MultiCollateralEpisodeConfig,
        expected_tape_digest: str,
        expected_policy_digest: str,
        expected_config_digest: str,
        expected_digest: str,
        expected_dataset_artifact_digest: str | None = None,
    ) -> MultiCollateralEpisode:
        """Restore a trusted pinned snapshot; historical proof requires replay."""
        _pin(expected_digest, "multi-collateral episode")
        _pin(expected_config_digest, "multi-collateral episode config")
        if (
            type(config) is not MultiCollateralEpisodeConfig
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
            },
            field="multi-collateral episode",
        )
        if p["config_digest"] != expected_config_digest:
            raise ValueError("episode config digest differs")
        session = MultiCollateralSession.from_payload(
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
        )
        require_payload(result.payload(), value, expected_digest)
        return result


@dataclass(frozen=True, slots=True)
class MultiCollateralEpisodeStep:
    before_digest: str
    actor: MultiCollateralWeightStep
    terminal: MultiCollateralSettlement | None
    after: MultiCollateralEpisode
    reward: Fraction
    allocation: CollateralAllocation | None = None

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
        payload: dict[str, object] = {
            "schema": "local_multi_collateral_episode_step_v1",
            "before_digest": self.before_digest,
            "actor": self.actor.payload(),
            "terminal": None if self.terminal is None else self.terminal.payload(),
            "after_digest": self.after.digest,
            "reward": str(self.reward),
            "terminated": self.terminated,
            "settlement_complete": self.settlement_complete,
            "objective_endpoint_valid": self.objective_endpoint_valid,
        }
        if self.allocation is not None:
            payload.update(
                schema="local_multi_collateral_joint_episode_step_v1",
                allocation=self.allocation.payload(),
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def verify_multi_collateral_episode_step(
    before: MultiCollateralEpisode, value: object, *, expected_digest: str
) -> MultiCollateralEpisodeStep:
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
        }
        | (
            {"allocation"}
            if type(before) is MultiCollateralEpisode
            and before.config.allocation is not None
            else set()
        ),
        field="multi-collateral episode step",
    )
    if (
        type(before) is not MultiCollateralEpisode
        or p["before_digest"] != before.digest
    ):
        raise ValueError("episode step context differs")
    actor = p["actor"]
    if type(actor) is not dict or any(type(k) is not str for k in actor):
        raise ValueError("episode actor receipt must be a native object")
    targets = actor.get("requested_weights")
    if type(targets) is not list:
        raise ValueError("episode actor targets must be a native list")
    collateral_targets = None
    if before.config.allocation is not None:
        allocation = p["allocation"]
        if (
            type(allocation) is not dict
            or type(allocation.get("requested_weights")) is not list
        ):
            raise ValueError("joint episode allocation receipt differs")
        collateral_targets = tuple(
            None if x is None else fraction(x, "collateral target")
            for x in allocation["requested_weights"]
        )
    result = before.step(tuple(targets), collateral_targets=collateral_targets)
    require_payload(result.payload(), value, expected_digest)
    return result
