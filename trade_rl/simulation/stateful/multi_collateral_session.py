"""Pinned explicit-order cursor over generic multi-collateral events.

The caller chooses orders and conversion quantities from the current observed
state. Terminal settlement is a separate explicit, reduction-only operation.
No policy training or live execution.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderIntent, OrderType, TimeInForce
from trade_rl.simulation.product_accounts._values import (
    amount,
    fraction,
    record,
    require_payload,
)
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.collateral_conversion import (
    CollateralConversion,
    convert_collateral,
)
from trade_rl.simulation.product_accounts.collateral_event import (
    MultiCollateralEventPolicy,
    MultiCollateralEventResult,
    MultiCollateralMarketEvent,
    advance_multi_collateral_event,
)
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount
from trade_rl.simulation.quantities import exact_quantity, project_quantity


@dataclass(frozen=True, slots=True)
class MultiCollateralSession:
    _tape: MultiCollateralEventTape
    policy: MultiCollateralEventPolicy
    state: FuturesMarginAccount
    published_dataset_artifact_digest: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self._tape) is not MultiCollateralEventTape
            or type(self.policy) is not MultiCollateralEventPolicy
        ):
            raise ValueError("multi-collateral session requires native tape and policy")
        if self.published_dataset_artifact_digest is not None:
            _pin(self.published_dataset_artifact_digest, "published Dataset artifact")
        self.policy.require_state(self.state)
        first, last = self._tape.events[0], self._tape.events[-1]
        self.policy.require_event(first, self._tape.event_digests[0])
        self.policy.require_event(last, self._tape.event_digests[-1])
        if not first.index <= self.state.mark_index <= last.index:
            raise ValueError("multi-collateral session index outside tape")
        current = self.current_event
        inv = self.state.account.collateral
        assert inv is not None
        if (
            inv.initial_observation != first.collateral
            or inv.observation != current.collateral
        ):
            raise ValueError("session collateral observation differs from pinned tape")
        if tuple(p.mark_price for p in self.state.account.positions) != tuple(
            r.mark_price for r in current.rows
        ):
            raise ValueError("session futures marks differ from pinned tape")
        if self.state.funded_symbols != current.funded_symbols:
            raise ValueError("session funding roster differs from pinned tape")
        if any(
            o.intent.eligible_index > last.index
            for o in self.state.order_book.active_orders
        ):
            raise ValueError("session active order eligibility outside pinned tape")

    @classmethod
    def open(
        cls,
        tape: MultiCollateralEventTape,
        policy: MultiCollateralEventPolicy,
        *,
        expected_tape_digest: str,
        expected_policy_digest: str,
        published_dataset_artifact_digest: str | None = None,
    ) -> MultiCollateralSession:
        if type(tape) is not MultiCollateralEventTape:
            raise ValueError("native multi-collateral tape required")
        tape.require_policy(
            policy,
            expected_policy_digest=expected_policy_digest,
            expected_tape_digest=expected_tape_digest,
        )
        state = policy.open_flat(
            tape.events[0],
            expected_policy_digest=expected_policy_digest,
            expected_event_digest=tape.event_digests[0],
        )
        return cls(tape, policy, state, published_dataset_artifact_digest)

    @property
    def current_event(self) -> MultiCollateralMarketEvent:
        return self._tape.events[self.state.mark_index - self._tape.events[0].index]

    @property
    def at_end(self) -> bool:
        return self.state.mark_index == self._tape.events[-1].index

    @property
    def cash_settled(self) -> bool:
        return self.at_end and self.state.cash_settled

    def reserve(
        self,
        intent: OrderIntent,
        *,
        price_ceiling: Fraction,
        fee_rate_ceiling: Fraction,
    ) -> MultiCollateralSession:
        if self.at_end:
            raise ValueError("cannot reserve at end of multi-collateral tape")
        if (
            type(intent) is not OrderIntent
            or not 0 <= intent.symbol_index < len(self.policy.contracts)
            or intent.eligible_index > self._tape.events[-1].index
        ):
            raise ValueError("order symbol or eligibility outside pinned tape")
        if (
            exact_quantity(intent.requested_quantity)
            / self.policy.liquidation_rules[intent.symbol_index].lot_size
        ).denominator != 1:
            raise ValueError("order is not aligned with event lot")
        return replace(
            self,
            state=self.state.reserve(
                intent, price_ceiling=price_ceiling, fee_rate_ceiling=fee_rate_ceiling
            ),
        )

    def cancel(self, order_id: str) -> MultiCollateralSession:
        return replace(
            self,
            state=self.state.cancel(order_id, processing_index=self.state.mark_index),
        )

    def convert(
        self, asset: str, quantity: Fraction
    ) -> tuple[MultiCollateralSession, CollateralConversion]:
        amount(quantity, "collateral conversion units")
        if self.at_end and quantity > 0:
            raise ValueError("cannot purchase collateral at end of tape")
        result = convert_collateral(
            self.state, asset, quantity, processing_index=self.state.mark_index
        )
        return replace(self, state=result.after), result

    def advance(self) -> tuple[MultiCollateralSession, MultiCollateralEventResult]:
        if self.at_end:
            raise ValueError("cannot advance beyond end of multi-collateral tape")
        offset = self.state.mark_index - self._tape.events[0].index + 1
        result = advance_multi_collateral_event(
            self.state,
            self.policy,
            self._tape.events[offset],
            expected_policy_digest=self.policy.digest,
            expected_event_digest=self._tape.event_digests[offset],
        )
        return replace(self, state=result.after), result

    def settle_terminal(
        self, *, price_buffer_rate: Fraction
    ) -> MultiCollateralSettlement:
        """Explicitly consume the remaining tape without new risk or invented fills.

        Cancel pending orders and submit next-event reduce-only IOC orders. Once
        flat, sell owned non-quote collateral against the current remaining
        capacity. The final row cannot admit another derivative order. A
        capacity/price/maintenance failure retains positions, inventory or debt.
        """
        amount(price_buffer_rate, "terminal price buffer", nonnegative=True)
        if price_buffer_rate > 1:
            raise ValueError("terminal price buffer exceeds one")
        current = self
        steps: list[MultiCollateralSettlementRow] = []
        while True:
            row = current._settlement_row(price_buffer_rate)
            steps.append(row)
            if current.at_end:
                current = row.after
                break
            current = row.after
        result = MultiCollateralSettlement(
            self.digest,
            price_buffer_rate,
            current,
            tuple(steps),
            amount(
                (current.state.account.equity_quote - self.state.account.equity_quote)
                / self.state.account.initial_capital_quote,
                "terminal settlement fixed-capital reward",
            ),
        )
        _ = result.digest
        return result

    def _settlement_row(
        self, price_buffer_rate: Fraction
    ) -> MultiCollateralSettlementRow:
        current = self
        cancelled = tuple(o.order_id for o in self.state.order_book.active_orders)
        for order_id in cancelled:
            current = current.cancel(order_id)
        conversions: list[CollateralConversion] = []
        if not any(p.quantity for p in current.state.account.positions):
            inventory = current.state.account.collateral
            assert inventory is not None
            for units, used, price in zip(
                inventory.quantities,
                inventory.used_capacity_units,
                inventory.observation.prices,
                strict=True,
            ):
                quantity = min(units, price.executable_units - used)
                if quantity:
                    current, receipt = current.convert(price.asset, -quantity)
                    conversions.append(receipt)
        submitted: list[str] = []
        event = None
        equity = current.state.account.equity_quote
        # Native OrderIntent requires positive decision equity. Do not forge it;
        # the existing maintenance transition still runs on every remaining row.
        if not current.at_end and equity > 0:
            target_id = content_digest(
                {
                    "schema": "local_multi_collateral_terminal_target_v1",
                    "before_state_digest": current.state.digest,
                    "current_event_digest": current.current_event.digest,
                    "price_buffer_rate": str(price_buffer_rate),
                }
            )
            for i, position in enumerate(current.state.account.positions):
                if not position.quantity:
                    continue
                quantity = -position.quantity
                projected = project_quantity(quantity)
                if exact_quantity(projected) != quantity:
                    raise ValueError(
                        "terminal close quantity cannot round-trip exactly"
                    )
                intent = OrderIntent.create(
                    dataset_id=current.state.dataset_id,
                    target_identity=target_id,
                    execution_policy_digest=current.state.policy_digest,
                    symbol_index=i,
                    requested_quantity=projected,
                    order_type=OrderType.MARKET,
                    time_in_force=TimeInForce.IOC,
                    limit_price=None,
                    stop_price=None,
                    submit_index=current.state.mark_index,
                    eligible_index=current.state.mark_index + 1,
                    expiry_index=current.state.mark_index + 1,
                    submission_reference_price=float(position.mark_price),
                    decision_equity=float(equity),
                    reduce_only=True,
                )
                current = current.reserve(
                    intent,
                    price_ceiling=max(
                        position.mark_price * (1 + price_buffer_rate),
                        exact_quantity(float(position.mark_price)),
                    ),
                    fee_rate_ceiling=self.policy.liquidation_rules[
                        i
                    ].execution_fee_rate,
                )
                submitted.append(intent.order_id)
        if not current.at_end:
            current, event = current.advance()
        return MultiCollateralSettlementRow(
            self.state.digest,
            tuple(cancelled),
            tuple(conversions),
            tuple(submitted),
            event,
            current,
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_multi_collateral_session_v1",
            "tape_digest": self._tape.digest,
            "policy_digest": self.policy.digest,
            "published_dataset_artifact_digest": self.published_dataset_artifact_digest,
            "state": self.state.payload(),
            "state_digest": self.state.digest,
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
        expected_tape_digest: str,
        expected_policy_digest: str,
        expected_digest: str,
        expected_dataset_artifact_digest: str | None = None,
    ) -> MultiCollateralSession:
        _pin(expected_digest, "multi-collateral session")
        if expected_dataset_artifact_digest is not None:
            _pin(expected_dataset_artifact_digest, "published Dataset artifact")
        if type(tape) is not MultiCollateralEventTape:
            raise ValueError("native multi-collateral tape required")
        tape.require_policy(
            policy,
            expected_tape_digest=expected_tape_digest,
            expected_policy_digest=expected_policy_digest,
        )
        p = record(
            value,
            {
                "schema",
                "tape_digest",
                "policy_digest",
                "published_dataset_artifact_digest",
                "state",
                "state_digest",
            },
            field="multi-collateral session",
        )
        if p["tape_digest"] != expected_tape_digest:
            raise ValueError("session tape digest differs")
        if (
            p["policy_digest"] != expected_policy_digest
            or p["published_dataset_artifact_digest"]
            != expected_dataset_artifact_digest
        ):
            raise ValueError("session policy or Dataset artifact digest differs")
        state = FuturesMarginAccount.from_payload(
            p["state"], expected_digest=p["state_digest"]
        )
        result = cls(tape, policy, state, expected_dataset_artifact_digest)
        require_payload(result.payload(), value, expected_digest)
        return result


@dataclass(frozen=True, slots=True)
class MultiCollateralSettlementRow:
    before_state_digest: str
    cancelled_order_ids: tuple[str, ...]
    conversions: tuple[CollateralConversion, ...]
    submitted_order_ids: tuple[str, ...]
    event: MultiCollateralEventResult | None
    after: MultiCollateralSession

    def payload(self) -> dict[str, object]:
        return {
            "before_state_digest": self.before_state_digest,
            "cancelled_order_ids": list(self.cancelled_order_ids),
            "conversions": [c.payload() for c in self.conversions],
            "submitted_order_ids": list(self.submitted_order_ids),
            "event": None if self.event is None else self.event.payload(),
            "after_state_digest": self.after.state.digest,
        }


@dataclass(frozen=True, slots=True)
class MultiCollateralSettlement:
    before_digest: str
    price_buffer_rate: Fraction
    after: MultiCollateralSession
    steps: tuple[MultiCollateralSettlementRow, ...]
    reward: Fraction

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_multi_collateral_terminal_settlement_v1",
            "before_digest": self.before_digest,
            "price_buffer_rate": str(self.price_buffer_rate),
            "after_digest": self.after.digest,
            "steps": [step.payload() for step in self.steps],
            "reward": str(self.reward),
            "settlement_complete": self.after.cash_settled,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def verify_terminal_settlement(
    before: MultiCollateralSession, value: object, *, expected_digest: str
) -> MultiCollateralSettlement:
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "price_buffer_rate",
            "after_digest",
            "steps",
            "reward",
            "settlement_complete",
        },
        field="multi-collateral terminal settlement",
    )
    result = before.settle_terminal(
        price_buffer_rate=fraction(p["price_buffer_rate"], "terminal price buffer"),
    )
    require_payload(result.payload(), value, expected_digest)
    return result
