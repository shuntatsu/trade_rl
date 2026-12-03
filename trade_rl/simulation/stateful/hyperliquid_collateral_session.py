"""Immutable observed-tape cursor for explicit scoped futures orders/transfers.

The session owns no position sizing, strategy, or second accounting engine.
A caller chooses only from the current observed state; the next market event
is selected by the pinned tape. Terminal reduction is explicit; no debt waiver.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderIntent, OrderType, TimeInForce
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
)
from trade_rl.simulation.product_accounts.event import HyperliquidMarketEvent, _digest
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.isolated import (
    CollateralTransfer,
    HyperliquidCollateralPolicy,
    HyperliquidCollateralPortfolio,
    require_partition_event,
)
from trade_rl.simulation.product_accounts.isolated_event import (
    PartitionedHyperliquidEventResult,
    advance_partitioned_hyperliquid_event,
)
from trade_rl.simulation.quantities import exact_quantity, project_quantity


@dataclass(frozen=True, slots=True)
class HyperliquidCollateralSession:
    _tape: HyperliquidEventTape
    portfolio: HyperliquidCollateralPortfolio
    published_dataset_artifact_digest: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self._tape) is not HyperliquidEventTape
            or type(self.portfolio) is not HyperliquidCollateralPortfolio
        ):
            raise ValueError("collateral session requires a native tape and portfolio")
        if self.published_dataset_artifact_digest is not None:
            _digest(
                self.published_dataset_artifact_digest, "published Dataset artifact"
            )
        first, last = self._tape.events[0], self._tape.events[-1]
        policy = self.portfolio.policy
        require_partition_event(policy, first, self._tape.event_digests[0])
        require_partition_event(policy, last, self._tape.event_digests[-1])
        if not first.index <= self.portfolio.mark_index <= last.index:
            raise ValueError("collateral session index outside pinned tape")
        current = self.current_event
        if self.portfolio.mark_time_ns != current.timestamp_ns:
            raise ValueError("collateral session mark clock differs")
        for scope, names in zip(
            self.portfolio.scopes, policy.scope_symbols, strict=True
        ):
            if tuple(p.mark_price for p in scope.account.positions) != tuple(
                row.mark_price for row in current.rows if row.symbol in names
            ):
                raise ValueError("collateral session marks differ from pinned tape")
            if scope.funding_event_digests != tuple(
                f.digest for f in current.funding if f.symbol in names
            ):
                raise ValueError(
                    "collateral session funding receipts differ from pinned tape"
                )
            if any(
                o.intent.eligible_index > last.index
                for o in scope.order_book.active_orders
            ):
                raise ValueError("reservation eligibility outside pinned tape")

    @classmethod
    def open(
        cls,
        tape: HyperliquidEventTape,
        policy: HyperliquidCollateralPolicy,
        *,
        expected_tape_digest: str,
        expected_policy_digest: str,
        published_dataset_artifact_digest: str | None = None,
    ) -> HyperliquidCollateralSession:
        _digest(expected_tape_digest, "collateral tape")
        if (
            type(tape) is not HyperliquidEventTape
            or tape.digest != expected_tape_digest
        ):
            raise ValueError("collateral tape digest differs")
        portfolio = HyperliquidCollateralPortfolio.open(
            policy,
            tape.events[0],
            expected_policy_digest=expected_policy_digest,
            expected_event_digest=tape.event_digests[0],
        )
        return cls(tape, portfolio, published_dataset_artifact_digest)

    @property
    def current_event(self) -> HyperliquidMarketEvent:
        return self._tape.events[self.portfolio.mark_index - self._tape.events[0].index]

    @property
    def at_end(self) -> bool:
        return self.portfolio.mark_index == self._tape.events[-1].index

    @property
    def cash_settled(self) -> bool:
        return (
            self.at_end
            and not self.portfolio.realized_debt_quote
            and all(
                not scope.order_book.active_orders
                and not any(p.quantity for p in scope.account.positions)
                for scope in self.portfolio.scopes
            )
        )

    def reserve(
        self,
        name: str,
        intent: OrderIntent,
        *,
        price_ceiling: Fraction,
        fee_rate_ceiling: Fraction,
    ) -> HyperliquidCollateralSession:
        if self.at_end:
            raise ValueError("cannot reserve at end of collateral tape")
        if (
            type(intent) is not OrderIntent
            or intent.eligible_index > self._tape.events[-1].index
        ):
            raise ValueError("reservation eligibility outside pinned tape")
        return replace(
            self,
            portfolio=self.portfolio.reserve(
                name,
                intent,
                price_ceiling=price_ceiling,
                fee_rate_ceiling=fee_rate_ceiling,
            ),
        )

    def cancel(self, name: str, order_id: str) -> HyperliquidCollateralSession:
        return replace(
            self,
            portfolio=self.portfolio.cancel(
                name, order_id, processing_index=self.portfolio.mark_index
            ),
        )

    def transfer(
        self, name: str, quantity_quote: Fraction
    ) -> tuple[HyperliquidCollateralSession, CollateralTransfer]:
        result = self.portfolio.transfer(
            name, quantity_quote, processing_index=self.portfolio.mark_index
        )
        return replace(self, portfolio=result.after), result

    def advance(
        self,
    ) -> tuple[HyperliquidCollateralSession, PartitionedHyperliquidEventResult]:
        if self.at_end:
            raise ValueError("cannot advance beyond end of collateral tape")
        offset = self.portfolio.mark_index - self._tape.events[0].index + 1
        result = advance_partitioned_hyperliquid_event(
            self.portfolio,
            self._tape.events[offset],
            expected_event_digest=self._tape.event_digests[offset],
        )
        return replace(self, portfolio=result.after), result

    def settle_terminal(
        self, *, price_buffer_rate: Fraction, fee_rate_ceiling: Fraction
    ) -> HyperliquidCollateralSettlement:
        """Consume remaining events with explicit scope-local reduction only."""
        amount(price_buffer_rate, "terminal price buffer", nonnegative=True)
        amount(fee_rate_ceiling, "terminal fee ceiling", nonnegative=True)
        if price_buffer_rate > 1 or fee_rate_ceiling > 1:
            raise ValueError("terminal price buffer or fee ceiling exceeds one")
        current = self
        steps: list[HyperliquidCollateralSettlementRow] = []
        while True:
            at_end = current.at_end
            row = current._terminal_row(price_buffer_rate, fee_rate_ceiling)
            steps.append(row)
            current = row.after
            if at_end:
                break
        reward = amount(
            (current.portfolio.equity_quote - self.portfolio.equity_quote)
            / self.portfolio.policy.initial_quote,
            "partition terminal fixed-capital reward",
        )
        if reward != sum(
            (row.event.reward for row in steps if row.event is not None), ZERO
        ):
            raise ValueError("partition terminal reward does not reconcile")
        result = HyperliquidCollateralSettlement(
            self.digest,
            price_buffer_rate,
            fee_rate_ceiling,
            current,
            tuple(steps),
            reward,
        )
        _ = result.digest
        return result

    def _terminal_row(
        self, price_buffer_rate: Fraction, fee_rate_ceiling: Fraction
    ) -> HyperliquidCollateralSettlementRow:
        current = self
        cancelled: list[str] = []
        for scope in self.portfolio.scopes:
            for order in scope.order_book.active_orders:
                name = scope.account.positions[
                    order.intent.symbol_index
                ].contract.symbol
                current = current.cancel(name, order.order_id)
                cancelled.append(order.order_id)
        submitted: list[str] = []
        event = None
        if not current.at_end:
            target_id = content_digest(
                {
                    "schema": "hyperliquid_partition_terminal_target_v1",
                    "before_portfolio_digest": current.portfolio.digest,
                    "current_event_digest": current.current_event.digest,
                    "price_buffer_rate": str(price_buffer_rate),
                    "fee_rate_ceiling": str(fee_rate_ceiling),
                }
            )
            for scope in current.portfolio.scopes:
                equity = scope.account.equity_quote
                if equity <= ZERO:
                    continue
                for i, position in enumerate(scope.account.positions):
                    if not position.quantity:
                        continue
                    quantity = -position.quantity
                    projected = project_quantity(quantity)
                    if exact_quantity(projected) != quantity:
                        raise ValueError(
                            "terminal close quantity cannot round-trip exactly"
                        )
                    intent = OrderIntent.create(
                        dataset_id=scope.dataset_id,
                        target_identity=target_id,
                        execution_policy_digest=scope.policy_digest,
                        symbol_index=i,
                        requested_quantity=projected,
                        order_type=OrderType.MARKET,
                        time_in_force=TimeInForce.IOC,
                        limit_price=None,
                        stop_price=None,
                        submit_index=scope.mark_index,
                        eligible_index=scope.mark_index + 1,
                        expiry_index=scope.mark_index + 1,
                        submission_reference_price=float(position.mark_price),
                        decision_equity=float(equity),
                        reduce_only=True,
                    )
                    current = current.reserve(
                        position.contract.symbol,
                        intent,
                        price_ceiling=max(
                            position.mark_price * (1 + price_buffer_rate),
                            exact_quantity(float(position.mark_price)),
                        ),
                        fee_rate_ceiling=fee_rate_ceiling,
                    )
                    submitted.append(intent.order_id)
            current, event = current.advance()
        return HyperliquidCollateralSettlementRow(
            self.portfolio.digest, tuple(cancelled), tuple(submitted), event, current
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_collateral_session_v1",
            "tape_digest": self._tape.digest,
            "policy_digest": self.portfolio.policy.digest,
            "published_dataset_artifact_digest": self.published_dataset_artifact_digest,
            "portfolio": self.portfolio.payload(),
            "portfolio_digest": self.portfolio.digest,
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
        expected_tape_digest: str,
        expected_policy_digest: str,
        expected_digest: str,
        expected_dataset_artifact_digest: str | None = None,
    ) -> HyperliquidCollateralSession:
        _digest(expected_tape_digest, "collateral tape")
        _digest(expected_policy_digest, "collateral policy")
        _digest(expected_digest, "collateral session")
        if expected_dataset_artifact_digest is not None:
            _digest(expected_dataset_artifact_digest, "published Dataset artifact")
        p = record(
            value,
            {
                "schema",
                "tape_digest",
                "policy_digest",
                "published_dataset_artifact_digest",
                "portfolio",
                "portfolio_digest",
            },
            field="collateral session",
        )
        if (
            type(tape) is not HyperliquidEventTape
            or tape.digest != expected_tape_digest
            or p["tape_digest"] != expected_tape_digest
        ):
            raise ValueError("collateral session tape pin differs")
        if (
            p["policy_digest"] != expected_policy_digest
            or p["published_dataset_artifact_digest"]
            != expected_dataset_artifact_digest
        ):
            raise ValueError("collateral session policy or publication pin differs")
        portfolio = HyperliquidCollateralPortfolio.from_payload(
            p["portfolio"],
            policy=policy,
            expected_policy_digest=expected_policy_digest,
            expected_digest=p["portfolio_digest"],
        )
        result = cls(tape, portfolio, expected_dataset_artifact_digest)
        require_payload(result.payload(), value, expected_digest)
        return result


@dataclass(frozen=True, slots=True)
class HyperliquidCollateralSettlementRow:
    before_portfolio_digest: str
    cancelled_order_ids: tuple[str, ...]
    submitted_order_ids: tuple[str, ...]
    event: PartitionedHyperliquidEventResult | None
    after: HyperliquidCollateralSession

    def payload(self) -> dict[str, object]:
        return {
            "before_portfolio_digest": self.before_portfolio_digest,
            "cancelled_order_ids": list(self.cancelled_order_ids),
            "submitted_order_ids": list(self.submitted_order_ids),
            "event": None if self.event is None else self.event.payload(),
            "after_portfolio_digest": self.after.portfolio.digest,
        }


@dataclass(frozen=True, slots=True)
class HyperliquidCollateralSettlement:
    before_digest: str
    price_buffer_rate: Fraction
    fee_rate_ceiling: Fraction
    after: HyperliquidCollateralSession
    steps: tuple[HyperliquidCollateralSettlementRow, ...]
    reward: Fraction

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_terminal_settlement_v1",
            "before_digest": self.before_digest,
            "price_buffer_rate": str(self.price_buffer_rate),
            "fee_rate_ceiling": str(self.fee_rate_ceiling),
            "after_digest": self.after.digest,
            "steps": [row.payload() for row in self.steps],
            "reward": str(self.reward),
            "settlement_complete": self.after.cash_settled,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def verify_collateral_terminal_settlement(
    before: HyperliquidCollateralSession, value: object, *, expected_digest: str
) -> HyperliquidCollateralSettlement:
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "price_buffer_rate",
            "fee_rate_ceiling",
            "after_digest",
            "steps",
            "reward",
            "settlement_complete",
        },
        field="partition terminal settlement",
    )
    result = before.settle_terminal(
        price_buffer_rate=fraction(p["price_buffer_rate"], "terminal price buffer"),
        fee_rate_ceiling=fraction(p["fee_rate_ceiling"], "terminal fee ceiling"),
    )
    require_payload(result.payload(), value, expected_digest)
    return result
