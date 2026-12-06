"""Bounded observed credit tape; no inferred prices, rates or capacity."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import record, require_payload
from trade_rl.simulation.product_accounts.binance_interest import (
    require_hourly_interval,
)
from trade_rl.simulation.product_accounts.credit import CreditAccount
from trade_rl.simulation.product_accounts.credit_event import (
    CreditEventPolicy,
    CreditEventState,
    CreditMarketEvent,
    _pin,
)
from trade_rl.simulation.product_accounts.credit_margin import (
    CreditLimitPolicy,
    CreditMarginAccount,
)
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount

_MAX_EVENTS = 100_000


@dataclass(frozen=True, slots=True)
class CreditEventTape:
    """One ordered observed sequence, with a separately supplied policy pin."""

    events: tuple[CreditMarketEvent, ...]
    event_digests: tuple[str, ...] = field(init=False, repr=False, compare=False)
    digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            type(self.events) is not tuple
            or not 3 <= len(self.events) <= _MAX_EVENTS
            or any(type(event) is not CreditMarketEvent for event in self.events)
        ):
            raise ValueError("credit tape requires a bounded native event sequence")
        first = self.events[0]
        roster = tuple(row.asset for row in first.rows)
        for prior, event in zip(self.events, self.events[1:]):
            if (
                event.dataset_id != first.dataset_id
                or event.policy_digest != first.policy_digest
                or tuple(row.asset for row in event.rows) != roster
                or (event.hourly_interest_rates is None)
                != (first.hourly_interest_rates is None)
                or (event.borrowing is None) != (first.borrowing is None)
                or (
                    event.borrowing is not None
                    and first.borrowing is not None
                    and event.borrowing.assets != first.borrowing.assets
                )
                or event.index != prior.index + 1
                or event.timestamp_ns <= prior.timestamp_ns
            ):
                raise ValueError("credit tape identity, roster or clock discontinuity")
            if first.hourly_interest_rates is not None:
                require_hourly_interval(prior.timestamp_ns, event.timestamp_ns)
        object.__setattr__(self, "event_digests", tuple(e.digest for e in self.events))
        object.__setattr__(self, "digest", content_digest(self.payload()))

    def require_policy(self, policy: CreditEventPolicy) -> None:
        first, last = self.events[0], self.events[-1]
        if (
            type(policy) is not CreditEventPolicy
            or first.policy_digest != policy.digest
            or policy.binance_hourly_interest
            != (first.hourly_interest_rates is not None)
            or tuple(row.asset for row in first.rows)
            != tuple(r.asset for r in policy.rules)
            or any(
                r.dataset_id != first.dataset_id
                or not r.valid_from_index
                <= first.index
                <= last.index
                < r.valid_until_index
                for r in policy.rules
            )
        ):
            raise ValueError("credit tape differs from pinned policy or validity")

    def open_flat(
        self,
        *,
        policy: CreditEventPolicy,
        limits: CreditLimitPolicy,
        initial_quote: Fraction,
        expected_tape_digest: str,
        expected_policy_digest: str,
    ) -> CreditEventState:
        """Start a new flat ledger at the first observation, with no elapsed debt."""
        _pin(expected_tape_digest, "credit tape")
        _pin(expected_policy_digest, "credit policy")
        if self.digest != expected_tape_digest:
            raise ValueError("credit tape digest mismatch")
        self.require_policy(policy)
        if (
            policy.digest != expected_policy_digest
            or type(limits) is not CreditLimitPolicy
        ):
            raise ValueError("credit tape requires the pinned native policy and limits")
        first = self.events[0]
        ledger = CreditAccount.open(
            limits.quote_currency,
            initial_quote,
            tuple(row.asset for row in first.rows),
            tuple(row.mark_price for row in first.rows),
        )
        account = CreditOrderAccount.open(
            CreditMarginAccount.open(ledger, policy=limits, borrowing=first.borrowing),
            dataset_id=first.dataset_id,
            mark_index=first.index,
        )
        return CreditEventState.open(
            account,
            policy=policy,
            expected_policy_digest=expected_policy_digest,
            timestamp_ns=first.timestamp_ns,
            annual_rates=first.next_annual_rates,
            hourly_interest_rates=first.hourly_interest_rates,
        )

    def payload(self) -> dict[str, object]:
        first = self.events[0]
        schema = (
            "local_credit_event_tape_v1"
            if first.borrowing is None
            else "local_credit_dynamic_event_tape_v1"
        )
        if first.hourly_interest_rates is not None:
            schema = (
                "local_credit_binance_event_tape_v1"
                if first.borrowing is None
                else "local_credit_binance_dynamic_event_tape_v1"
            )
        return {
            "schema": schema,
            "events": [event.payload() for event in self.events],
            "event_digests": list(self.event_digests),
        }

    @classmethod
    def from_payload(cls, value: object, *, expected_digest: str) -> CreditEventTape:
        _pin(expected_digest, "credit tape")
        p = record(value, {"schema", "events", "event_digests"}, field="credit tape")
        if (
            p["schema"]
            not in (
                "local_credit_event_tape_v1",
                "local_credit_dynamic_event_tape_v1",
                "local_credit_binance_event_tape_v1",
                "local_credit_binance_dynamic_event_tape_v1",
            )
            or type(p["events"]) is not list
            or not 3 <= len(p["events"]) <= _MAX_EVENTS
            or type(p["event_digests"]) is not list
            or len(p["event_digests"]) != len(p["events"])
        ):
            raise ValueError("invalid credit tape payload")
        for digest in p["event_digests"]:
            _pin(digest, "credit event")
        tape = cls(
            tuple(
                CreditMarketEvent.from_payload(event, expected_digest=digest)
                for event, digest in zip(p["events"], p["event_digests"], strict=True)
            )
        )
        require_payload(tape.payload(), value, expected_digest)
        return tape
