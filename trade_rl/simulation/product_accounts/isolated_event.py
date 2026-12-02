"""Atomic local Hyperliquid market event across disjoint collateral scopes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import ZERO, amount, require_payload
from trade_rl.simulation.product_accounts.event import (
    HyperliquidEventResult,
    HyperliquidMarketEvent,
    advance_hyperliquid_event,
)
from trade_rl.simulation.product_accounts.isolated import (
    HyperliquidCollateralPortfolio,
    require_partition_event,
)


@dataclass(frozen=True, slots=True)
class PartitionedHyperliquidEventResult:
    before_digest: str
    event_digest: str
    after: HyperliquidCollateralPortfolio
    results: tuple[HyperliquidEventResult, ...]
    net_equity_delta_quote: Fraction

    @property
    def reward(self) -> Fraction:
        return amount(
            self.net_equity_delta_quote / self.after.policy.initial_quote,
            "partition event fixed-capital reward",
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partitioned_event_receipt_v1",
            "before_digest": self.before_digest,
            "event_digest": self.event_digest,
            "after_digest": self.after.digest,
            "policy_digest": self.after.policy.digest,
            "scopes": [
                {"scope_id": key, "event_receipt": r.payload()}
                for key, r in zip(
                    self.after.policy.scope_ids, self.results, strict=True
                )
            ],
            "net_equity_delta_quote": str(self.net_equity_delta_quote),
            "reward": str(self.reward),
            "flat_scope_debt_quote": str(self.after.realized_debt_quote),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def advance_partitioned_hyperliquid_event(
    before: HyperliquidCollateralPortfolio,
    event: HyperliquidMarketEvent,
    *,
    expected_event_digest: str,
) -> PartitionedHyperliquidEventResult:
    """Project a verified global event onto disjoint native accounting owners.

    Capacity belongs to one symbol in exactly one scope. Neither an order
    admission failure nor liquidation in a different scope transfers collateral.
    A structural failure in any scope aborts the entire immutable transition.
    """
    if type(before) is not HyperliquidCollateralPortfolio:
        raise ValueError("partition event requires native portfolio")
    require_partition_event(before.policy, event, expected_event_digest)
    results = []
    for scope, names in zip(before.scopes, before.policy.scope_symbols, strict=True):
        assert scope.hyperliquid_rules is not None
        observed = replace(
            event,
            rules_digest=scope.hyperliquid_rules.digest,
            rows=tuple(r for r in event.rows if r.symbol in names),
            funding=tuple(f for f in event.funding if f.symbol in names),
        )
        results.append(
            advance_hyperliquid_event(
                scope, observed, expected_event_digest=observed.digest
            )
        )
    after = replace(before, scopes=tuple(r.after for r in results))
    delta = amount(
        after.equity_quote - before.equity_quote, "partition net equity delta"
    )
    if after.unallocated_quote != before.unallocated_quote or delta != sum(
        (r.net_equity_delta_quote for r in results), ZERO
    ):
        raise ValueError("partition event equity does not reconcile")
    result = PartitionedHyperliquidEventResult(
        before.digest, event.digest, after, tuple(results), delta
    )
    _ = result.reward
    return result


def verify_partitioned_hyperliquid_event(
    before: HyperliquidCollateralPortfolio,
    event: HyperliquidMarketEvent,
    value: object,
    *,
    expected_event_digest: str,
    expected_digest: str,
) -> PartitionedHyperliquidEventResult:
    result = advance_partitioned_hyperliquid_event(
        before, event, expected_event_digest=expected_event_digest
    )
    require_payload(result.payload(), value, expected_digest)
    return result
