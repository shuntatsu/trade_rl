"""Explicit external clearing of one native collateral scope.

No implicit clearing in ordinary events, terminal actor settlement or PPO.
The caller must retain the updated external counterparty along with the
updated partition; an isolated default is never netted against a sibling.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    amount,
    record,
    require_payload,
    symbol,
)
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.liquidation import (
    HyperliquidBookLiquidationResult,
)
from trade_rl.simulation.product_accounts.liquidation_clearing import (
    FuturesClearingPair,
    FuturesClearingResult,
    verify_futures_clearing,
)
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount
from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
    HyperliquidCollateralSession,
)


@dataclass(frozen=True, slots=True)
class PartitionClearing:
    before_digest: str
    scope_symbol: str
    clearing: FuturesClearingResult
    after: HyperliquidCollateralSession
    external_equity_delta_quote: Fraction

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_external_clearing_v1",
            "before_digest": self.before_digest,
            "scope_symbol": self.scope_symbol,
            "clearing": self.clearing.payload(),
            "clearing_digest": self.clearing.digest,
            "after_digest": self.after.digest,
            "external_equity_delta_quote": str(self.external_equity_delta_quote),
            "remaining_scope_debt_quote": str(self.after.portfolio.realized_debt_quote),
            "objective_endpoint_authorized": False,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def project_partition_clearing_tape(
    before: HyperliquidCollateralSession, name: str, *, expected_session_digest: str
) -> HyperliquidEventTape:
    """Derive the exact scope ADL tape from its pinned parent, without new prices."""
    _pin(expected_session_digest, "partition clearing session")
    if (
        type(before) is not HyperliquidCollateralSession
        or before.digest != expected_session_digest
    ):
        raise ValueError("partition clearing session digest differs")
    symbol(name)
    scope = before.portfolio.scope_for_symbol(name)
    rules = scope.hyperliquid_rules
    assert rules is not None
    names = tuple(p.contract.symbol for p in scope.account.positions)
    return HyperliquidEventTape(
        tuple(
            replace(
                event,
                rules_digest=rules.digest,
                rows=tuple(row for row in event.rows if row.symbol in names),
                funding=tuple(f for f in event.funding if f.symbol in names),
            )
            for event in before._tape.events
        )
    )


def apply_partition_clearing(
    before: HyperliquidCollateralSession,
    name: str,
    pair: FuturesClearingPair,
    clearing_payload: object,
    *,
    expected_session_digest: str,
    expected_pair_digest: str,
    expected_clearing_digest: str,
    prior_liquidation: FuturesMarginAccount | None = None,
    book_receipt: HyperliquidBookLiquidationResult | None = None,
    expected_book_digest: str | None = None,
) -> PartitionClearing:
    """Re-execute an externally pinned paired receipt against the exact scope."""
    _pin(expected_session_digest, "partition clearing session")
    if (
        type(before) is not HyperliquidCollateralSession
        or before.digest != expected_session_digest
    ):
        raise ValueError("partition clearing session digest differs")
    symbol(name)
    portfolio = before.portfolio
    i = portfolio._scope_index(name)
    if type(pair) is not FuturesClearingPair or pair.user != portfolio.scopes[i]:
        raise ValueError("partition clearing user differs from selected scope")
    if any(pair.counterparty.digest == s.digest for s in portfolio.scopes):
        raise ValueError("partition clearing fund must not be a local sibling scope")
    # Scope ADL evidence is derived from the independently pinned full parent
    # tape, not a caller-selected substitute price history.
    tape = None
    if (
        type(clearing_payload) is dict
        and type(clearing_payload.get("kind")) is str
        and clearing_payload["kind"] == "bilateral_adl"
    ):
        tape = project_partition_clearing_tape(
            before, name, expected_session_digest=expected_session_digest
        )
    if (
        type(clearing_payload) is dict
        and type(clearing_payload.get("kind")) is str
        and clearing_payload["kind"] == "scope_backstop"
    ):
        if (
            type(book_receipt) is not HyperliquidBookLiquidationResult
            or type(prior_liquidation) is not FuturesMarginAccount
        ):
            raise ValueError("partition backstop requires native book receipt")
        row = next(
            (r for r in before.current_event.rows if r.symbol == book_receipt.symbol),
            None,
        )
        if row is None:
            raise ValueError("partition backstop book symbol differs")
        p = prior_liquidation.account.positions[
            prior_liquidation.account._index(row.symbol)
        ]
        if (
            book_receipt.execution_price
            != (row.sell_price if p.quantity > 0 else row.buy_price)
            or book_receipt.max_executable_quantity > row.executable_quantity
            or book_receipt.taker_fee_rate != row.taker_fee_rate
        ):
            raise ValueError(
                "partition backstop book evidence differs from observed event"
            )
    result = verify_futures_clearing(
        pair,
        clearing_payload,
        expected_pair_digest=expected_pair_digest,
        expected_digest=expected_clearing_digest,
        prior_liquidation=prior_liquidation,
        book_receipt=book_receipt,
        expected_book_digest=expected_book_digest,
        tape=tape,
        expected_tape_digest=None if tape is None else tape.digest,
    )
    updated = portfolio._replace_scope(i, result.after.user)
    after = replace(before, portfolio=updated)
    delta = amount(
        updated.equity_quote - portfolio.equity_quote,
        "partition external equity increment",
    )
    external = amount(
        pair.counterparty.account.equity_quote
        - result.after.counterparty.account.equity_quote,
        "external counterparty equity decrement",
    )
    if (
        updated.unallocated_quote != portfolio.unallocated_quote
        or any(
            a != b
            for j, (a, b) in enumerate(
                zip(updated.scopes, portfolio.scopes, strict=True)
            )
            if j != i
        )
        or delta != external
    ):
        raise ValueError("partition external clearing conservation differs")
    receipt = PartitionClearing(before.digest, name, result, after, delta)
    _ = receipt.digest
    return receipt


def verify_partition_clearing(
    before: HyperliquidCollateralSession,
    pair: FuturesClearingPair,
    value: object,
    *,
    expected_session_digest: str,
    expected_pair_digest: str,
    expected_clearing_digest: str,
    expected_digest: str,
    prior_liquidation: FuturesMarginAccount | None = None,
    book_receipt: HyperliquidBookLiquidationResult | None = None,
    expected_book_digest: str | None = None,
) -> PartitionClearing:
    _pin(expected_digest, "partition external clearing receipt")
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "scope_symbol",
            "clearing",
            "clearing_digest",
            "after_digest",
            "external_equity_delta_quote",
            "remaining_scope_debt_quote",
            "objective_endpoint_authorized",
        },
        field="partition external clearing",
    )
    if (
        type(p["schema"]) is not str
        or p["schema"] != "hyperliquid_local_partition_external_clearing_v1"
        or type(p["clearing_digest"]) is not str
        or p["clearing_digest"] != expected_clearing_digest
        or p["objective_endpoint_authorized"] is not False
    ):
        raise ValueError("partition clearing receipt context differs")
    result = apply_partition_clearing(
        before,
        symbol(p["scope_symbol"]),
        pair,
        p["clearing"],
        expected_session_digest=expected_session_digest,
        expected_pair_digest=expected_pair_digest,
        expected_clearing_digest=expected_clearing_digest,
        prior_liquidation=prior_liquidation,
        book_receipt=book_receipt,
        expected_book_digest=expected_book_digest,
    )
    require_payload(result.payload(), value, expected_digest)
    return result
