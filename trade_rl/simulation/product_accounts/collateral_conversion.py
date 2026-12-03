"""Explicit current-observation conversion into/from the settlement wallet.

No automatic loan or sale. Both sides consume the same observed per-asset
capacity. A receipt replays the exact prior account transition.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
    symbol,
)
from trade_rl.simulation.product_accounts.reservation import (
    FuturesAdmissionError,
    FuturesMarginAccount,
)


@dataclass(frozen=True, slots=True)
class CollateralConversion:
    before_digest: str
    observation_digest: str
    asset: str
    processing_index: int
    quantity_units: Fraction
    execution_price_quote: Fraction
    fee_quote: Fraction
    after: FuturesMarginAccount

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_owned_collateral_conversion_v1",
            "before_digest": self.before_digest,
            "after_digest": self.after.digest,
            "observation_digest": self.observation_digest,
            "asset": self.asset,
            "processing_index": self.processing_index,
            "quantity_units": str(self.quantity_units),
            "execution_price_quote": str(self.execution_price_quote),
            "fee_quote": str(self.fee_quote),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def convert_collateral(
    state: FuturesMarginAccount,
    asset: str,
    quantity_units: Fraction,
    *,
    processing_index: int,
) -> CollateralConversion:
    if type(state) is not FuturesMarginAccount or state.account.collateral is None:
        raise ValueError("conversion requires a native multi-collateral margin account")
    if revision(processing_index) != state.mark_index:
        raise ValueError("conversion must use current observed index")
    inventory = state.account.collateral
    updated, price, fee = inventory._convert(asset, quantity_units)
    account = replace(
        state.account, collateral=updated, revision=state.account.revision + 1
    )
    after = replace(state, account=account)
    # Buying collateral must not originate settlement debt or consume existing
    # futures margin/fee reservations. Selling owned inventory is explicitly
    # permitted even during a breach: actual adverse execution may realize a
    # loss, but cannot increase the quote debt. No automatic sale is inferred.
    if quantity_units > ZERO and (
        account.wallet_quote < ZERO
        or state.margin.maintenance_breached
        or not after.margin.can_increase
        or account.wallet_quote < after.margin.reserved_fee_quote
    ):
        raise FuturesAdmissionError(
            "initial_margin", "insufficient cash or margin for collateral purchase"
        )
    if quantity_units < ZERO and account.wallet_quote < state.account.wallet_quote:
        raise ValueError("collateral sale cannot increase quote debt")
    mark = inventory.observation.prices[
        inventory.policy.symbols.index(asset)
    ].mark_quote
    expected_delta = amount(
        quantity_units * (mark - price) - fee, "conversion marked equity increment"
    )
    if after.account.equity_quote - state.account.equity_quote != expected_delta:
        raise ValueError("collateral conversion equity does not reconcile")
    return CollateralConversion(
        state.digest,
        inventory.observation.digest,
        asset,
        processing_index,
        quantity_units,
        price,
        fee,
        after,
    )


def verify_collateral_conversion(
    state: FuturesMarginAccount, value: object, *, expected_digest: str
) -> CollateralConversion:
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "after_digest",
            "observation_digest",
            "asset",
            "processing_index",
            "quantity_units",
            "execution_price_quote",
            "fee_quote",
        },
        field="collateral conversion",
    )
    result = convert_collateral(
        state,
        symbol(p["asset"]),
        fraction(p["quantity_units"], "conversion quantity"),
        processing_index=revision(p["processing_index"]),
    )
    require_payload(result.payload(), value, expected_digest)
    return result
