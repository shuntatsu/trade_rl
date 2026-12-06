"""Atomic local Hyperliquid market event across disjoint collateral scopes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import TimeInForce
from trade_rl.simulation.product_accounts._values import ZERO, amount, require_payload
from trade_rl.simulation.product_accounts.event import (
    HyperliquidEventResult,
    HyperliquidFillLimits,
    HyperliquidMarketEvent,
    _advance_marked_hyperliquid_event,
    _mark_hyperliquid_event,
    _PartitionFillContext,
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
    fill_limits: HyperliquidFillLimits | None = None

    @property
    def reward(self) -> Fraction:
        return amount(
            self.net_equity_delta_quote / self.after.policy.initial_quote,
            "partition event fixed-capital reward",
        )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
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
        if self.fill_limits is not None:
            payload["schema"] = "hyperliquid_local_partitioned_risk_event_receipt_v1"
            payload["fill_limits"] = self.fill_limits.payload()
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def advance_partitioned_hyperliquid_event(
    before: HyperliquidCollateralPortfolio,
    event: HyperliquidMarketEvent,
    *,
    expected_event_digest: str,
    fill_limits: HyperliquidFillLimits | None = None,
) -> PartitionedHyperliquidEventResult:
    """Project a verified global event onto disjoint native accounting owners.

    Capacity belongs to one symbol in exactly one scope. Neither an order
    admission failure nor liquidation in a different scope transfers collateral.
    A structural failure in any scope aborts the entire immutable transition.
    """
    if type(before) is not HyperliquidCollateralPortfolio:
        raise ValueError("partition event requires native portfolio")
    require_partition_event(before.policy, event, expected_event_digest)
    if fill_limits is not None:
        if type(fill_limits) is not HyperliquidFillLimits:
            raise ValueError("partition fill limits must be native")
        if any(
            order.intent.time_in_force is not TimeInForce.IOC
            or order.intent.submit_index != before.mark_index
            or order.intent.eligible_index != event.index
            for scope in before.scopes
            for order in scope.order_book.active_orders
        ):
            raise ValueError("partition risk requires next-event IOC orders")
    observations = []
    for scope, names in zip(before.scopes, before.policy.scope_symbols, strict=True):
        assert scope.hyperliquid_rules is not None
        observations.append(
            replace(
                event,
                rules_digest=scope.hyperliquid_rules.digest,
                rows=tuple(r for r in event.rows if r.symbol in names),
                funding=tuple(f for f in event.funding if f.symbol in names),
            )
        )
    results = []
    if fill_limits is None:
        for scope, observed in zip(before.scopes, observations, strict=True):
            results.append(
                advance_hyperliquid_event(
                    scope, observed, expected_event_digest=observed.digest
                )
            )
    else:
        # All price marks precede any fill. In scope order, earlier scopes
        # contribute their actual completed event (including funding/forced
        # reduction); later ones contribute their current pre-fill mark.
        states = [
            _mark_hyperliquid_event(
                scope, observed, expected_event_digest=observed.digest
            )
            for scope, observed in zip(before.scopes, observations, strict=True)
        ]
        for i, (scope, observed) in enumerate(
            zip(before.scopes, observations, strict=True)
        ):
            others = tuple(state for j, state in enumerate(states) if i != j)
            context = _PartitionFillContext(
                fill_limits,
                amount(
                    before.unallocated_quote
                    + sum((s.account.equity_quote for s in others), ZERO),
                    "outside scope equity",
                ),
                tuple(
                    abs(p.mark_notional) for s in others for p in s.account.positions
                ),
            )
            scoped_result = _advance_marked_hyperliquid_event(
                scope, observed, states[i], partition_fill_context=context
            )
            states[i] = scoped_result.after
            results.append(scoped_result)
    after = replace(before, scopes=tuple(r.after for r in results))
    delta = amount(
        after.equity_quote - before.equity_quote, "partition net equity delta"
    )
    if after.unallocated_quote != before.unallocated_quote or delta != sum(
        (r.net_equity_delta_quote for r in results), ZERO
    ):
        raise ValueError("partition event equity does not reconcile")
    result = PartitionedHyperliquidEventResult(
        before.digest, event.digest, after, tuple(results), delta, fill_limits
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
    fill_limits: HyperliquidFillLimits | None = None,
) -> PartitionedHyperliquidEventResult:
    result = advance_partitioned_hyperliquid_event(
        before,
        event,
        expected_event_digest=expected_event_digest,
        fill_limits=fill_limits,
    )
    require_payload(result.payload(), value, expected_digest)
    return result
