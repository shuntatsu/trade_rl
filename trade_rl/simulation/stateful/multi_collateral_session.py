"""Pinned explicit-order cursor over generic multi-collateral events.

The caller chooses orders and conversion quantities from the current observed
state. No automatic collateral sale, terminal fill or policy training.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderIntent
from trade_rl.simulation.product_accounts._values import amount, record, require_payload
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
from trade_rl.simulation.quantities import exact_quantity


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
