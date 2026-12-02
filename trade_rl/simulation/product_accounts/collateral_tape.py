"""Immutable multi-collateral observations with an independently pinned tape."""

from __future__ import annotations

from dataclasses import dataclass, field

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import record, require_payload
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.collateral_event import (
    MultiCollateralEventPolicy,
    MultiCollateralMarketEvent,
)

_MAX_EVENTS = 100_000


@dataclass(frozen=True, slots=True)
class MultiCollateralEventTape:
    events: tuple[MultiCollateralMarketEvent, ...]
    event_digests: tuple[str, ...] = field(init=False, repr=False, compare=False)
    digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            type(self.events) is not tuple
            or not 3 <= len(self.events) <= _MAX_EVENTS
            or any(type(e) is not MultiCollateralMarketEvent for e in self.events)
        ):
            raise ValueError(
                "multi-collateral tape requires a bounded native event sequence"
            )
        first = self.events[0]
        symbols = tuple(r.symbol for r in first.rows)
        assets = tuple(r.asset for r in first.collateral.prices)
        for previous, event in zip(self.events, self.events[1:]):
            if (
                event.dataset_id != first.dataset_id
                or event.policy_digest != first.policy_digest
                or event.collateral.policy_digest != first.collateral.policy_digest
                or tuple(r.symbol for r in event.rows) != symbols
                or tuple(r.asset for r in event.collateral.prices) != assets
                or event.index != previous.index + 1
                or event.timestamp_ns <= previous.timestamp_ns
            ):
                raise ValueError(
                    "multi-collateral tape identity, roster or clock discontinuity"
                )
        object.__setattr__(self, "event_digests", tuple(e.digest for e in self.events))
        object.__setattr__(self, "digest", content_digest(self.payload()))

    def require_policy(
        self,
        policy: MultiCollateralEventPolicy,
        *,
        expected_policy_digest: str,
        expected_tape_digest: str,
    ) -> None:
        _pin(expected_policy_digest, "multi-collateral tape policy")
        _pin(expected_tape_digest, "multi-collateral tape")
        if (
            type(policy) is not MultiCollateralEventPolicy
            or policy.digest != expected_policy_digest
            or self.digest != expected_tape_digest
        ):
            raise ValueError("multi-collateral tape or rule policy digest differs")
        for event, digest in zip(self.events, self.event_digests, strict=True):
            policy.require_event(event, digest)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_multi_collateral_event_tape_v1",
            "events": [e.payload() for e in self.events],
            "event_digests": list(self.event_digests),
        }

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> MultiCollateralEventTape:
        _pin(expected_digest, "multi-collateral tape")
        p = record(
            value, {"schema", "events", "event_digests"}, field="multi-collateral tape"
        )
        if (
            p["schema"] != "local_multi_collateral_event_tape_v1"
            or type(p["events"]) is not list
            or not 3 <= len(p["events"]) <= _MAX_EVENTS
            or type(p["event_digests"]) is not list
            or len(p["event_digests"]) != len(p["events"])
        ):
            raise ValueError("multi-collateral tape payload roster differs")
        result = cls(
            tuple(
                MultiCollateralMarketEvent.from_payload(e, expected_digest=d)
                for e, d in zip(p["events"], p["event_digests"], strict=True)
            )
        )
        require_payload(result.payload(), value, expected_digest)
        return result
