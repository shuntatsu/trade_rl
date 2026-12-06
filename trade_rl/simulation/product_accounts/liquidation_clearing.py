"""Explicit two-account clearing, not a venue-wide liquidation engine.

The caller pins a native pair and supplies the actual book receipt or adjacent
observed tape for local vault/ADL cases. Both cash legs and both position legs
are atomic and conserve full equity. No implicit fund, rank, fee, or subsidy
from another scope. The ordinary event/learning paths do not invoke this API.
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
    symbol,
)
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.futures import FuturesAccount
from trade_rl.simulation.product_accounts.hyperliquid import HOUR_NS, HyperliquidRules
from trade_rl.simulation.product_accounts.liquidation import (
    HyperliquidBookLiquidationResult,
    verify_hyperliquid_book_liquidation_receipt,
)
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount

_MAX_ADL_LOTS = 2**63 - 1
Fill = tuple[str, Fraction, Fraction]


@dataclass(frozen=True, slots=True)
class FuturesClearingPair:
    user_id: str
    counterparty_id: str
    user: FuturesMarginAccount
    counterparty: FuturesMarginAccount

    def __post_init__(self) -> None:
        symbol(self.user_id)
        symbol(self.counterparty_id)
        if (
            self.user_id == self.counterparty_id
            or type(self.user) is not FuturesMarginAccount
            or type(self.counterparty) is not FuturesMarginAccount
        ):
            raise ValueError(
                "clearing requires distinct native accounts and identities"
            )
        a, b = self.user, self.counterparty
        if (
            a.dataset_id != b.dataset_id
            or a.mark_index != b.mark_index
            or a.mark_time_ns != b.mark_time_ns
            or a.account.quote_currency != b.account.quote_currency
        ):
            raise ValueError("clearing account currency, Dataset or clock differs")
        if any(s.order_book.active_orders or s.reservations for s in (a, b)):
            raise ValueError("clearing requires no pending orders")
        for s in (a, b):
            if (
                s.hyperliquid_rules is not None
                and s.mark_time_ns is not None
                and s.mark_time_ns % HOUR_NS == 0
                and not s.funded_symbols
            ):
                raise ValueError("clearing requires completed hourly funding")
        _ = self.total_equity_quote

    @property
    def total_equity_quote(self) -> Fraction:
        return amount(
            self.user.account.equity_quote + self.counterparty.account.equity_quote,
            "combined clearing equity",
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_futures_clearing_pair_v1",
            "user_id": self.user_id,
            "counterparty_id": self.counterparty_id,
            "user": self.user.payload(),
            "counterparty": self.counterparty.payload(),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        expected_digest: str,
        user_rules: HyperliquidRules | None = None,
        counterparty_rules: HyperliquidRules | None = None,
    ) -> FuturesClearingPair:
        _pin(expected_digest, "clearing pair")
        p = record(
            value,
            {"schema", "user_id", "counterparty_id", "user", "counterparty"},
            field="clearing pair",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"] != "local_futures_clearing_pair_v1"
            or content_digest(value) != expected_digest
        ):
            raise ValueError("clearing pair snapshot differs")
        result = cls(
            symbol(p["user_id"]),
            symbol(p["counterparty_id"]),
            FuturesMarginAccount.from_payload(
                p["user"],
                expected_digest=content_digest(p["user"]),
                hyperliquid_rules=user_rules,
            ),
            FuturesMarginAccount.from_payload(
                p["counterparty"],
                expected_digest=content_digest(p["counterparty"]),
                hyperliquid_rules=counterparty_rules,
            ),
        )
        require_payload(result.payload(), value, expected_digest)
        return result


@dataclass(frozen=True, slots=True)
class FuturesClearingResult:
    before_digest: str
    kind: str
    limit: Fraction | None
    asset: str | None
    evidence_digest: str | None
    cash_to_user_quote: Fraction
    user_fills: tuple[Fill, ...]
    counterparty_fills: tuple[Fill, ...]
    after: FuturesClearingPair

    def payload(self) -> dict[str, object]:
        def fills(rows: tuple[Fill, ...]) -> list[list[str]]:
            return [[name, str(q), str(p)] for name, q, p in rows]

        return {
            "schema": "local_futures_clearing_receipt_v1",
            "before_digest": self.before_digest,
            "kind": self.kind,
            "limit": None if self.limit is None else str(self.limit),
            "asset": self.asset,
            "evidence_digest": self.evidence_digest,
            "cash_to_user_quote": str(self.cash_to_user_quote),
            "user_fills": fills(self.user_fills),
            "counterparty_fills": fills(self.counterparty_fills),
            "after_digest": self.after.digest,
            "user_equity_quote": str(self.after.user.account.equity_quote),
            "counterparty_equity_quote": str(
                self.after.counterparty.account.equity_quote
            ),
            "combined_equity_quote": str(self.after.total_equity_quote),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _require_pair(pair: FuturesClearingPair, expected_digest: str) -> None:
    _pin(expected_digest, "clearing pair")
    if type(pair) is not FuturesClearingPair or pair.digest != expected_digest:
        raise ValueError("clearing pair digest differs")


def _require_flat(state: FuturesMarginAccount) -> None:
    if any(p.quantity for p in state.account.positions):
        raise ValueError("debt payment requires flat futures positions")
    if state.account.collateral is not None and any(
        state.account.collateral.quantities
    ):
        raise ValueError("debt payment requires no owned inventory")


def _finish(
    pair: FuturesClearingPair,
    user: FuturesAccount,
    counterparty: FuturesAccount,
    *,
    kind: str,
    limit: Fraction | None = None,
    asset: str | None = None,
    evidence_digest: str | None = None,
    cash: Fraction = ZERO,
    user_fills: tuple[Fill, ...] = (),
    counterparty_fills: tuple[Fill, ...] = (),
) -> FuturesClearingResult:
    after = replace(
        pair,
        user=replace(pair.user, account=user),
        counterparty=replace(pair.counterparty, account=counterparty),
    )
    if (
        after.total_equity_quote != pair.total_equity_quote
        or user.external_clearing_operations
        != pair.user.account.external_clearing_operations + 1
        or counterparty.external_clearing_operations
        != pair.counterparty.account.external_clearing_operations + 1
        or user.net_external_clearing_quote
        - pair.user.account.net_external_clearing_quote
        != cash
        or counterparty.net_external_clearing_quote
        - pair.counterparty.account.net_external_clearing_quote
        != -cash
    ):
        raise ValueError("clearing equity or cash legs do not conserve")
    # A same-symbol bilateral fill must conserve the signed contract roster.
    if user_fills or counterparty_fills:
        if len(user_fills) != len(counterparty_fills) or any(
            (a, q, p) != (b, -r, s)
            for (a, q, p), (b, r, s) in zip(user_fills, counterparty_fills, strict=True)
        ):
            raise ValueError("clearing fill legs do not conserve")
        for name, _, _ in user_fills:
            before_q = (
                pair.user.account.positions[pair.user.account._index(name)].quantity
                + pair.counterparty.account.positions[
                    pair.counterparty.account._index(name)
                ].quantity
            )
            after_q = (
                user.positions[user._index(name)].quantity
                + counterparty.positions[counterparty._index(name)].quantity
            )
            if before_q != after_q:
                raise ValueError("clearing net contracts do not conserve")
    result = FuturesClearingResult(
        pair.digest,
        kind,
        limit,
        asset,
        evidence_digest,
        cash,
        user_fills,
        counterparty_fills,
        after,
    )
    _ = result.digest
    return result


def pay_flat_futures_debt(
    pair: FuturesClearingPair, *, max_payment_quote: Fraction, expected_pair_digest: str
) -> FuturesClearingResult:
    """Use only an explicit flat fund's available quote cash to pay realized debt."""
    _require_pair(pair, expected_pair_digest)
    amount(max_payment_quote, "maximum debt payment", positive=True)
    _require_flat(pair.user)
    _require_flat(pair.counterparty)
    debt = -pair.user.account.wallet_quote
    cash = pair.counterparty.account.wallet_quote
    if debt <= ZERO:
        raise ValueError("debt payment requires realized negative wallet")
    if cash <= ZERO:
        raise ValueError("debt payment fund exhausted")
    paid = min(debt, cash, max_payment_quote)
    return _finish(
        pair,
        pair.user.account._apply_external_clearing_cash(paid),
        pair.counterparty.account._apply_external_clearing_cash(-paid),
        kind="flat_debt_payment",
        limit=max_payment_quote,
        cash=paid,
    )


def _require_hyperliquid_pair(pair: FuturesClearingPair) -> None:
    a, b = pair.user, pair.counterparty
    if (
        a.hyperliquid_rules is None
        or a.hyperliquid_rules != b.hyperliquid_rules
        or a.account.collateral is not None
        or b.account.collateral is not None
        or a.mark_time_ns is None
        or a.mark_time_ns % 1_000_000
    ):
        raise ValueError("local clearing requires aligned native Hyperliquid scopes")
    if tuple(
        (p.contract.symbol, p.contract.multiplier, p.mark_price)
        for p in a.account.positions
    ) != tuple(
        (p.contract.symbol, p.contract.multiplier, p.mark_price)
        for p in b.account.positions
    ):
        raise ValueError("clearing contract roster or marks differ")
    if (
        a.funding_event_digests != b.funding_event_digests
        or a.funded_symbols != b.funded_symbols
    ):
        raise ValueError("clearing funding roster differs")


def transfer_backstop_scope(
    pair: FuturesClearingPair,
    *,
    prior_liquidation: FuturesMarginAccount,
    book_receipt: HyperliquidBookLiquidationResult,
    expected_book_digest: str,
    expected_pair_digest: str,
) -> FuturesClearingResult:
    """Move the entire remaining scope at current marks and transfer signed cash.

    A local funded receiver must be admissible after the whole transfer. This
    does not discover a vault, infer a fill, or emulate exact HyperCore ordering.
    """
    _require_pair(pair, expected_pair_digest)
    _require_hyperliquid_pair(pair)
    _pin(expected_book_digest, "book liquidation receipt")
    if (
        type(book_receipt) is not HyperliquidBookLiquidationResult
        or book_receipt.digest != expected_book_digest
    ):
        raise ValueError("backstop book receipt differs")
    actual = verify_hyperliquid_book_liquidation_receipt(
        prior_liquidation, book_receipt.payload(), expected_digest=expected_book_digest
    )
    if (
        actual.after != pair.user
        or not actual.backstop_threshold_crossed
        or actual.status != "still_breached"
    ):
        raise ValueError("backstop requires verified remaining scope below threshold")
    if (
        not pair.counterparty.margin.can_increase
        or pair.counterparty.account.wallet_quote < ZERO
    ):
        raise ValueError("backstop vault is not funded/admissible")
    user, other = pair.user.account, pair.counterparty.account
    uf = []
    cf = []
    for p in pair.user.account.positions:
        if p.quantity:
            name = p.contract.symbol
            pair.counterparty._require_hyperliquid_opening(
                other._index(name), p.quantity, p.mark_price
            )
            user = user.fill(name, -p.quantity, p.mark_price, ZERO)
            other = other.fill(name, p.quantity, p.mark_price, ZERO)
            uf.append((name, -p.quantity, p.mark_price))
            cf.append((name, p.quantity, p.mark_price))
    cash = -user.wallet_quote
    user = user._apply_external_clearing_cash(cash)
    other = other._apply_external_clearing_cash(-cash)
    if (
        not replace(pair.counterparty, account=other).margin.can_increase
        or other.wallet_quote < ZERO
    ):
        raise ValueError("backstop vault cannot fund the whole scope")
    if user.equity_quote != ZERO or any(p.quantity for p in user.positions):
        raise ValueError("backstop scope did not clear")
    return _finish(
        pair,
        user,
        other,
        kind="scope_backstop",
        evidence_digest=expected_book_digest,
        cash=cash,
        user_fills=tuple(uf),
        counterparty_fills=tuple(cf),
    )


def reduce_adl_pair(
    pair: FuturesClearingPair,
    *,
    tape: HyperliquidEventTape,
    expected_tape_digest: str,
    asset: str,
    max_quantity: Fraction,
    expected_pair_digest: str,
) -> FuturesClearingResult:
    """Explicit local bilateral ADL at the previous observed mark.

    The named opposite profitable position is supplied, not ranked/discovered.
    Choose whole lots up to the observed deficit and supplied counterparty cap.
    Refuse a reduction that would render the counterparty inadmissible.
    """
    _require_pair(pair, expected_pair_digest)
    _require_hyperliquid_pair(pair)
    _pin(expected_tape_digest, "ADL tape")
    if type(tape) is not HyperliquidEventTape or tape.digest != expected_tape_digest:
        raise ValueError("ADL tape digest differs")
    symbol(asset)
    amount(max_quantity, "ADL quantity cap", positive=True)
    a, b = pair.user, pair.counterparty
    rules = a.hyperliquid_rules
    assert rules is not None
    offset = a.mark_index - tape.events[0].index
    if not 1 <= offset < len(tape.events):
        raise ValueError("ADL requires preceding observed tape mark")
    previous, current = tape.events[offset - 1], tape.events[offset]
    if (
        current.dataset_id != a.dataset_id
        or current.rules_digest != rules.digest
        or previous.rules_digest != rules.digest
        or current.timestamp_ns != a.mark_time_ns
        or tuple((r.symbol, r.mark_price) for r in current.rows)
        != tuple((p.contract.symbol, p.mark_price) for p in a.account.positions)
        or tuple(f.digest for f in current.funding) != a.funding_event_digests
    ):
        raise ValueError("ADL current tape context differs")
    rules._require_time(previous.timestamp_ns)
    if a.account.equity_quote >= ZERO:
        raise ValueError("ADL requires negative user equity")
    if b.account.equity_quote <= ZERO or not b.margin.can_increase:
        raise ValueError("ADL counterparty must be healthy")
    x = a.account.positions[a.account._index(asset)]
    y = b.account.positions[b.account._index(asset)]
    if x.quantity * y.quantity >= ZERO or y.unrealized_pnl_quote <= ZERO:
        raise ValueError("ADL requires opposite profitable counterparty position")
    prev = previous.rows[a.account._index(asset)].mark_price
    lot = rules.asset(asset).lot_size
    sign = 1 if x.quantity > ZERO else -1
    gain = amount(
        sign * lot * (prev - x.mark_price) * x.contract.multiplier,
        "ADL per-lot equity recovery",
        positive=True,
    )
    lots = min(abs(x.quantity), abs(y.quantity), max_quantity) // lot
    if not 0 < lots <= _MAX_ADL_LOTS:
        raise ValueError("ADL has no bounded executable whole lot")
    needed = -(-(-a.account.equity_quote) // gain)
    count = min(lots, needed)
    qty = amount(-sign * count * lot, "ADL signed reduction")
    user = a.account.fill(asset, qty, prev, ZERO)
    other = b.account.fill(asset, -qty, prev, ZERO)
    candidate = replace(b, account=other)
    if other.equity_quote <= ZERO or candidate.margin.maintenance_breached:
        raise ValueError("ADL counterparty would be distressed")
    if user.equity_quote - a.account.equity_quote != count * gain:
        raise ValueError("ADL recovery does not reconcile")
    return _finish(
        pair,
        user._apply_external_clearing_cash(ZERO),
        other._apply_external_clearing_cash(ZERO),
        kind="bilateral_adl",
        limit=max_quantity,
        asset=asset,
        evidence_digest=expected_tape_digest,
        user_fills=((asset, qty, prev),),
        counterparty_fills=((asset, -qty, prev),),
    )


def verify_futures_clearing(
    pair: FuturesClearingPair,
    value: object,
    *,
    expected_pair_digest: str,
    expected_digest: str,
    prior_liquidation: FuturesMarginAccount | None = None,
    book_receipt: HyperliquidBookLiquidationResult | None = None,
    expected_book_digest: str | None = None,
    tape: HyperliquidEventTape | None = None,
    expected_tape_digest: str | None = None,
) -> FuturesClearingResult:
    _require_pair(pair, expected_pair_digest)
    _pin(expected_digest, "clearing receipt")
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "kind",
            "limit",
            "asset",
            "evidence_digest",
            "cash_to_user_quote",
            "user_fills",
            "counterparty_fills",
            "after_digest",
            "user_equity_quote",
            "counterparty_equity_quote",
            "combined_equity_quote",
        },
        field="clearing receipt",
    )
    if (
        type(p["schema"]) is not str
        or p["schema"] != "local_futures_clearing_receipt_v1"
        or type(p["before_digest"]) is not str
        or p["before_digest"] != expected_pair_digest
        or type(p["kind"]) is not str
    ):
        raise ValueError("clearing receipt context differs")
    if p["kind"] == "flat_debt_payment":
        result = pay_flat_futures_debt(
            pair,
            max_payment_quote=fraction(p["limit"], "debt payment cap"),
            expected_pair_digest=expected_pair_digest,
        )
    elif (
        p["kind"] == "scope_backstop"
        and prior_liquidation is not None
        and book_receipt is not None
        and expected_book_digest is not None
    ):
        result = transfer_backstop_scope(
            pair,
            prior_liquidation=prior_liquidation,
            book_receipt=book_receipt,
            expected_book_digest=expected_book_digest,
            expected_pair_digest=expected_pair_digest,
        )
    elif (
        p["kind"] == "bilateral_adl"
        and tape is not None
        and expected_tape_digest is not None
    ):
        result = reduce_adl_pair(
            pair,
            tape=tape,
            expected_tape_digest=expected_tape_digest,
            asset=symbol(p["asset"]),
            max_quantity=fraction(p["limit"], "ADL cap"),
            expected_pair_digest=expected_pair_digest,
        )
    else:
        raise ValueError("clearing receipt kind/evidence differs")
    require_payload(result.payload(), value, expected_digest)
    return result
