"""Explicit caller-directed local credit liquidation, without any debt write-off.

The independent maintenance policy is not an initial borrowing limit. All
monetary transitions use the existing credit ledger. The caller supplies the
observed event, executable side, price and capacity; no venue priority or
automatic cross-asset conversion is inferred.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ONE,
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
    symbol,
)
from trade_rl.simulation.product_accounts.credit import CreditAccount
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount

CreditLiquidationSide = Literal["buy_to_cover", "sell_collateral"]
CreditLiquidationStatus = Literal[
    "settled", "restored", "still_breached", "residual_debt"
]
_MAX_LOTS = 2**63 - 1


@dataclass(frozen=True, slots=True)
class CreditLiquidationRule:
    dataset_id: str
    reservation_policy_digest: str
    source_digest: str
    asset: str
    minimum_equity_per_debt: Fraction
    lot_size: Fraction
    execution_fee_rate: Fraction
    liquidation_fee_rate: Fraction
    valid_from_index: int
    valid_until_index: int

    def __post_init__(self) -> None:
        for key in ("dataset_id", "reservation_policy_digest", "source_digest"):
            value = getattr(self, key)
            if type(value) is not str or value == "0" * 64:
                raise ValueError(f"{key} must be a native non-null digest")
            require_sha256(value, field=key)
        symbol(self.asset)
        amount(
            self.minimum_equity_per_debt, "maintenance equity/debt ratio", positive=True
        )
        amount(self.lot_size, "credit liquidation lot", positive=True)
        amount(
            self.execution_fee_rate,
            "credit liquidation execution rate",
            nonnegative=True,
        )
        amount(
            self.liquidation_fee_rate, "credit liquidation fee rate", nonnegative=True
        )
        if self.execution_fee_rate + self.liquidation_fee_rate >= ONE:
            raise ValueError("combined credit liquidation fee rate must be below one")
        if revision(self.valid_from_index) >= revision(self.valid_until_index):
            raise ValueError("credit liquidation validity interval is empty")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_liquidation_rule_v1",
            "dataset_id": self.dataset_id,
            "reservation_policy_digest": self.reservation_policy_digest,
            "source_digest": self.source_digest,
            "asset": self.asset,
            "minimum_equity_per_debt": str(self.minimum_equity_per_debt),
            "lot_size": str(self.lot_size),
            "execution_fee_rate": str(self.execution_fee_rate),
            "liquidation_fee_rate": str(self.liquidation_fee_rate),
            "valid_from_index": self.valid_from_index,
            "valid_until_index": self.valid_until_index,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> CreditLiquidationRule:
        p = record(
            value,
            {
                "schema",
                "dataset_id",
                "reservation_policy_digest",
                "source_digest",
                "asset",
                "minimum_equity_per_debt",
                "lot_size",
                "execution_fee_rate",
                "liquidation_fee_rate",
                "valid_from_index",
                "valid_until_index",
            },
            field="credit liquidation rule",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"] != "local_credit_liquidation_rule_v1"
        ):
            raise ValueError("unsupported credit liquidation rule schema")
        rule = cls(
            p["dataset_id"],
            p["reservation_policy_digest"],
            p["source_digest"],
            p["asset"],
            fraction(p["minimum_equity_per_debt"], "maintenance ratio"),
            fraction(p["lot_size"], "liquidation lot"),
            fraction(p["execution_fee_rate"], "execution fee rate"),
            fraction(p["liquidation_fee_rate"], "liquidation fee rate"),
            revision(p["valid_from_index"]),
            revision(p["valid_until_index"]),
        )
        require_payload(rule.payload(), value, expected_digest)
        return rule


@dataclass(frozen=True, slots=True)
class CreditLiquidationResult:
    before_digest: str
    rule_digest: str
    processing_index: int
    side: CreditLiquidationSide
    price: Fraction
    max_executable_quantity: Fraction
    cancelled_order_ids: tuple[str, ...]
    swept_repayments: tuple[tuple[str, Fraction], ...]
    filled_quantity: Fraction
    execution_fee_quote: Fraction
    liquidation_fee_quote: Fraction
    fill_repayment_asset: str | None
    fill_repayment_units: Fraction
    status: CreditLiquidationStatus
    residual_liability_quote: Fraction
    after: CreditOrderAccount

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_liquidation_receipt_v1",
            "before_digest": self.before_digest,
            "after_digest": self.after.digest,
            "rule_digest": self.rule_digest,
            "processing_index": self.processing_index,
            "side": self.side,
            "price": str(self.price),
            "max_executable_quantity": str(self.max_executable_quantity),
            "cancelled_order_ids": list(self.cancelled_order_ids),
            "swept_repayments": [[a, str(q)] for a, q in self.swept_repayments],
            "filled_quantity": str(self.filled_quantity),
            "execution_fee_quote": str(self.execution_fee_quote),
            "liquidation_fee_quote": str(self.liquidation_fee_quote),
            "fill_repayment_asset": self.fill_repayment_asset,
            "fill_repayment_units": str(self.fill_repayment_units),
            "status": self.status,
            "residual_liability_quote": str(self.residual_liability_quote),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _surplus(account: CreditAccount, rule: CreditLiquidationRule) -> Fraction:
    return amount(
        account.equity_quote
        - rule.minimum_equity_per_debt * account.liability_value_quote,
        "credit maintenance surplus",
    )


def _healthy(account: CreditAccount, rule: CreditLiquidationRule) -> bool:
    return not account.liability_value_quote or _surplus(account, rule) > ZERO


@dataclass(frozen=True, slots=True)
class _Candidate:
    account: CreditAccount
    quantity: Fraction = ZERO
    execution_fee: Fraction = ZERO
    liquidation_fee: Fraction = ZERO
    repayment_asset: str | None = None
    repayment: Fraction = ZERO


def _choose_fill(
    ledger: CreditAccount,
    rule: CreditLiquidationRule,
    side: CreditLiquidationSide,
    price: Fraction,
    capacity: Fraction,
) -> _Candidate:
    if _healthy(ledger, rule):
        return _Candidate(ledger)
    fee_rate = rule.execution_fee_rate + rule.liquidation_fee_rate
    base = ledger.balance(rule.asset)
    quote = ledger.balances[0]
    if side == "buy_to_cover":
        available = min(base.debt, quote.free / (price * (ONE + fee_rate)))
        sign = ONE
    else:
        available = base.free
        sign = -ONE
    lots = min(available, capacity) // rule.lot_size
    if lots > _MAX_LOTS:
        raise ValueError("credit liquidation lot count exceeds explicit bound")

    def candidate(count: int) -> _Candidate:
        if not count:
            return _Candidate(ledger)
        q = amount(sign * count * rule.lot_size, "credit forced fill quantity")
        value = amount(abs(q) * price, "credit forced fill notional")
        execution_fee = amount(value * rule.execution_fee_rate, "credit execution fee")
        liquidation_fee = amount(
            value * rule.liquidation_fee_rate, "credit liquidation fee"
        )
        total = amount(execution_fee + liquidation_fee, "total credit liquidation fees")
        traded = ledger.trade(rule.asset, q, price, total)
        received_asset = base.asset if q > ZERO else quote.asset
        received = q if q > ZERO else value - total
        balance = traded.balance(received_asset)
        repayment = min(received, balance.free, balance.debt)
        if repayment:
            traded = traded.repay(received_asset, repayment)
        return _Candidate(
            traded,
            q,
            execution_fee,
            liquidation_fee,
            received_asset if repayment else None,
            repayment,
        )

    maximum = candidate(lots)
    if not lots:
        return maximum
    upper = lots
    if not _healthy(maximum.account, rule):
        # Equity is affine in closed lots at the supplied price and fees.
        # Buy-to-cover decreases debt linearly. Selling collateral repays
        # quote debt up to its outstanding balance, so the maintenance relief
        # is concave. Find the first discrete peak before searching its prefix.
        low, high = 0, lots
        while low < high:
            mid = (low + high) // 2
            if _surplus(candidate(mid).account, rule) < _surplus(
                candidate(mid + 1).account, rule
            ):
                low = mid + 1
            else:
                high = mid
        upper = low
    if not upper or not _healthy(candidate(upper).account, rule):
        # No restoring lot under this explicit capacity. Retain actual
        # residual liability even when all collateral has been exhausted.
        return maximum
    low, high = 0, upper
    while low + 1 < high:
        mid = (low + high) // 2
        if _healthy(candidate(mid).account, rule):
            high = mid
        else:
            low = mid
    chosen = candidate(high)
    if not _healthy(chosen.account, rule) or _healthy(
        candidate(high - 1).account, rule
    ):
        raise ValueError("credit liquidation minimum-lot proof failed")
    return chosen


def liquidate_credit(
    before: CreditOrderAccount,
    rule: CreditLiquidationRule,
    *,
    expected_rule_digest: str,
    side: CreditLiquidationSide,
    price: Fraction,
    max_executable_quantity: Fraction,
    processing_index: int,
) -> CreditLiquidationResult:
    """Cancel pending orders, sweep existing repayments, and attempt one reduction.

    No borrowing is allowed. Buy-to-cover is bounded by existing quote funds
    and base debt; collateral sales can only use owned units and repay quote
    debt from actual proceeds. If no quote debt exists, sale proceeds remain
    available for a subsequent explicit cover event. There is no inferred
    cross-asset route or forced write-off.
    """
    if (
        type(before) is not CreditOrderAccount
        or type(rule) is not CreditLiquidationRule
    ):
        raise ValueError("credit liquidation requires native account and rule")
    if type(expected_rule_digest) is not str or rule.digest != expected_rule_digest:
        raise ValueError("credit liquidation rule digest mismatch")
    before._current(processing_index)
    if before.liquidation_attempted:
        raise ValueError("credit liquidation already attempted at this mark")
    if (
        rule.dataset_id != before.dataset_id
        or rule.reservation_policy_digest != before.policy_digest
        or not rule.valid_from_index <= processing_index < rule.valid_until_index
        or rule.asset == before.credit.account.quote_currency
        or rule.minimum_equity_per_debt * before.credit.policy.max_debt_to_equity >= ONE
    ):
        raise ValueError(
            "credit liquidation rule differs from account, time or admission policy"
        )
    side_input: object = side
    if type(side_input) is not str or side_input not in (
        "buy_to_cover",
        "sell_collateral",
    ):
        raise ValueError("unsupported credit liquidation side")
    amount(price, "credit liquidation price", positive=True)
    amount(max_executable_quantity, "credit liquidation capacity", nonnegative=True)
    ledger = before.credit.account
    mark = ledger.balance(rule.asset).mark_price_quote
    if (side == "buy_to_cover" and price < mark) or (
        side == "sell_collateral" and price > mark
    ):
        raise ValueError("credit liquidation price must be adverse or at mark")
    if _healthy(ledger, rule):
        raise ValueError("credit liquidation requires a maintenance breach")

    book = before.order_book
    cancelled = tuple(o.order_id for o in book.active_orders)
    for order in book.active_orders:
        book = book.replace(
            order.cancel(processing_index=processing_index, reason="credit_liquidation")
        )
    repayments = []
    for balance in ledger.balances:
        repayment = min(balance.free, balance.debt)
        if repayment:
            ledger = ledger.repay(balance.asset, repayment)
            repayments.append((balance.asset, repayment))

    fill = _choose_fill(ledger, rule, side, price, max_executable_quantity)
    after = replace(
        before,
        credit=replace(before.credit, account=fill.account),
        order_book=book,
        reservations=(),
        liquidation_attempted=True,
    )
    liability = fill.account.liability_value_quote
    status: CreditLiquidationStatus
    if not liability:
        status = "settled"
    elif _healthy(fill.account, rule):
        status = "restored"
    elif not any(balance.free for balance in fill.account.balances):
        status = "residual_debt"
    else:
        status = "still_breached"
    return CreditLiquidationResult(
        before.digest,
        rule.digest,
        processing_index,
        side,
        price,
        max_executable_quantity,
        cancelled,
        tuple(repayments),
        fill.quantity,
        fill.execution_fee,
        fill.liquidation_fee,
        fill.repayment_asset,
        fill.repayment,
        status,
        liability,
        after,
    )


def verify_credit_liquidation(
    before: CreditOrderAccount,
    rule: CreditLiquidationRule,
    value: object,
    *,
    expected_rule_digest: str,
    expected_digest: str,
) -> CreditLiquidationResult:
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "after_digest",
            "rule_digest",
            "processing_index",
            "side",
            "price",
            "max_executable_quantity",
            "cancelled_order_ids",
            "swept_repayments",
            "filled_quantity",
            "execution_fee_quote",
            "liquidation_fee_quote",
            "fill_repayment_asset",
            "fill_repayment_units",
            "status",
            "residual_liability_quote",
        },
        field="credit liquidation receipt",
    )
    if type(before) is not CreditOrderAccount or p["before_digest"] != before.digest:
        raise ValueError("credit liquidation prior identity differs")
    result = liquidate_credit(
        before,
        rule,
        expected_rule_digest=expected_rule_digest,
        side=p["side"],
        price=fraction(p["price"], "liquidation price"),
        max_executable_quantity=fraction(
            p["max_executable_quantity"], "liquidation capacity"
        ),
        processing_index=revision(p["processing_index"]),
    )
    require_payload(result.payload(), value, expected_digest)
    return result
