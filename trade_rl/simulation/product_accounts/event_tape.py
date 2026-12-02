"""Immutable, digest-pinned sequence of observed local market events."""

from __future__ import annotations

from dataclasses import dataclass, field

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import record, require_payload
from trade_rl.simulation.product_accounts.event import HyperliquidMarketEvent
from trade_rl.simulation.product_accounts.hyperliquid import HOUR_NS

_MAX_EVENTS = 100_000


@dataclass(frozen=True, slots=True)
class HyperliquidEventTape:
    """Caller-authenticated data; a digest is content identity, not venue proof."""

    events: tuple[HyperliquidMarketEvent, ...]
    event_digests: tuple[str, ...] = field(init=False, repr=False, compare=False)
    digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            type(self.events) is not tuple
            or not 3 <= len(self.events) <= _MAX_EVENTS
            or any(type(e) is not HyperliquidMarketEvent for e in self.events)
        ):
            raise ValueError("event tape requires a bounded native event sequence")
        first = self.events[0]
        symbols = tuple(r.symbol for r in first.rows)
        for prior, event in zip(self.events, self.events[1:]):
            if (
                event.dataset_id != first.dataset_id
                or event.rules_digest != first.rules_digest
                or tuple(r.symbol for r in event.rows) != symbols
                or event.index != prior.index + 1
                or not prior.timestamp_ns
                < event.timestamp_ns
                <= (prior.timestamp_ns // HOUR_NS + 1) * HOUR_NS
            ):
                raise ValueError("event tape roster, identity or clock discontinuity")
        object.__setattr__(self, "event_digests", tuple(e.digest for e in self.events))
        object.__setattr__(self, "digest", content_digest(self.payload()))

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_observed_event_tape_v1",
            "events": [e.payload() for e in self.events],
            "event_digests": list(self.event_digests),
        }

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> HyperliquidEventTape:
        p = record(value, {"schema", "events", "event_digests"}, field="event tape")
        if (
            p["schema"] != "hyperliquid_observed_event_tape_v1"
            or type(p["events"]) is not list
            or not 3 <= len(p["events"]) <= _MAX_EVENTS
            or type(p["event_digests"]) is not list
            or len(p["event_digests"]) != len(p["events"])
            or any(type(d) is not str or len(d) != 64 for d in p["event_digests"])
        ):
            raise ValueError("invalid event tape payload")
        tape = cls(
            tuple(
                HyperliquidMarketEvent.from_payload(e, expected_digest=d)
                for e, d in zip(p["events"], p["event_digests"], strict=True)
            )
        )
        require_payload(tape.payload(), value, expected_digest)
        return tape
