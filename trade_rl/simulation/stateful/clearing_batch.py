"""Fixed-clock native clearing roster; no persistence or new monetary ledger."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    roster,
    symbol,
)
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.credit_clearing import (
    CreditClearingPair,
    CreditClearingResult,
    pay_credit_default,
)
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.hyperliquid import HOUR_NS
from trade_rl.simulation.product_accounts.liquidation import (
    HyperliquidBookLiquidationResult,
    verify_hyperliquid_book_liquidation_receipt,
)
from trade_rl.simulation.product_accounts.liquidation_clearing import (
    FuturesClearingPair,
    FuturesClearingResult,
    pay_flat_futures_debt,
    reduce_adl_pair,
    transfer_backstop_scope,
)
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount

NativeAccount = FuturesMarginAccount | CreditOrderAccount
NativeReceipt = FuturesClearingResult | CreditClearingResult
ClearingKind = Literal[
    "flat_debt_payment", "credit_payment", "scope_backstop", "bilateral_adl"
]


@dataclass(frozen=True, slots=True)
class ClearingMember:
    account_id: str
    state: NativeAccount
    owner_id: str | None = None

    def __post_init__(self) -> None:
        symbol(self.account_id)
        if type(self.state) not in (FuturesMarginAccount, CreditOrderAccount):
            raise ValueError("clearing member requires native account")
        if self.state.order_book.active_orders or self.state.reservations:
            raise ValueError("clearing member has pending orders")
        if self.owner_id is not None:
            symbol(self.owner_id)
        if isinstance(self.state, FuturesMarginAccount):
            if (
                self.state.account.collateral_scope is not None
                and self.owner_id is None
            ):
                raise ValueError(
                    "scoped clearing member requires explicit owner identity"
                )
            if (
                self.state.hyperliquid_rules is not None
                and self.state.mark_time_ns is not None
                and self.state.mark_time_ns % HOUR_NS == 0
                and not self.state.funded_symbols
            ):
                raise ValueError("clearing member requires complete funding")

    @property
    def equity_quote(self) -> Fraction:
        a = self.state
        return (
            a.account.equity_quote
            if isinstance(a, FuturesMarginAccount)
            else a.credit.account.equity_quote
        )

    @property
    def economic_owner_id(self) -> str:
        return self.account_id if self.owner_id is None else self.owner_id

    def payload(self) -> dict[str, object]:
        return {
            "account_id": self.account_id,
            "owner_id": self.economic_owner_id,
            "state_digest": self.state.digest,
        }


@dataclass(frozen=True, slots=True)
class BackstopEvidence:
    prior: FuturesMarginAccount
    book: HyperliquidBookLiquidationResult

    def __post_init__(self) -> None:
        if (
            type(self.prior) is not FuturesMarginAccount
            or type(self.book) is not HyperliquidBookLiquidationResult
        ):
            raise ValueError("backstop evidence requires native book receipt")
        actual = verify_hyperliquid_book_liquidation_receipt(
            self.prior, self.book.payload(), expected_digest=self.book.digest
        )
        if (
            actual != self.book
            or not actual.backstop_threshold_crossed
            or actual.status != "still_breached"
        ):
            raise ValueError("invalid backstop evidence")

    def payload(self) -> dict[str, object]:
        return {"prior_digest": self.prior.digest, "book_digest": self.book.digest}


@dataclass(frozen=True, slots=True)
class ClearingBatchPlan:
    """Trusted fixed roster and evidence at one observed clock, not a venue registry."""

    batch_id: str
    members: tuple[ClearingMember, ...]
    backstops: tuple[BackstopEvidence, ...] = ()
    tapes: tuple[HyperliquidEventTape, ...] = ()
    max_operations: int = 128

    def __post_init__(self) -> None:
        symbol(self.batch_id)
        roster(self.members, ClearingMember, field="clearing members")
        if not 2 <= len(self.members) <= 256:
            raise ValueError("clearing member bound exceeded")
        ids = tuple(m.account_id for m in self.members)
        if ids != tuple(sorted(set(ids))):
            raise ValueError("clearing members require unique sorted identities")
        digests = {m.state.digest for m in self.members}
        if len(digests) != len(ids):
            raise ValueError("clearing genesis refuses snapshot alias")
        if type(self.max_operations) is not int or not 1 <= self.max_operations <= 1024:
            raise ValueError("invalid clearing operation bound")
        roster(self.backstops, BackstopEvidence, field="backstop evidence", empty=True)
        roster(self.tapes, HyperliquidEventTape, field="ADL tapes", empty=True)
        if (
            len(self.backstops) + len(self.tapes) > 256
            or len({x.book.digest for x in self.backstops}) != len(self.backstops)
            or len({x.digest for x in self.tapes}) != len(self.tapes)
        ):
            raise ValueError("clearing evidence roster differs")
        first = self.members[0].state
        marks: dict[tuple[str, str], tuple[Fraction, Fraction]] = {}
        for member in self.members:
            s = member.state
            if (
                type(s) is not type(first)
                or s.dataset_id != first.dataset_id
                or s.mark_index != first.mark_index
            ):
                raise ValueError("clearing batch product, Dataset or clock differs")
            if isinstance(s, FuturesMarginAccount) and isinstance(
                first, FuturesMarginAccount
            ):
                if (
                    s.mark_time_ns != first.mark_time_ns
                    or s.account.quote_currency != first.account.quote_currency
                ):
                    raise ValueError("clearing batch futures clock or currency differs")
                values = tuple(
                    (
                        ("contract", p.contract.symbol),
                        (p.mark_price, p.contract.multiplier),
                    )
                    for p in s.account.positions
                )
                inventory = s.account.collateral
                if inventory is not None:
                    values += tuple(
                        (("owned_asset", price.asset), (price.mark_quote, Fraction(1)))
                        for price in inventory.observation.prices
                    )
            elif isinstance(s, CreditOrderAccount) and isinstance(
                first, CreditOrderAccount
            ):
                if (
                    s.credit.account.quote_currency
                    != first.credit.account.quote_currency
                ):
                    raise ValueError("clearing batch credit currency differs")
                values = tuple(
                    (("credit_asset", b.asset), (b.mark_price_quote, Fraction(1)))
                    for b in s.credit.account.balances
                )
            else:
                raise ValueError("clearing batch product differs")
            for name, price in values:
                if marks.setdefault(name, price) != price:
                    raise ValueError(
                        "clearing batch marks or contract multiplier differ"
                    )
        if isinstance(first, CreditOrderAccount) and (self.backstops or self.tapes):
            raise ValueError("credit batch rejects futures evidence")
        if any(e.book.after.digest not in digests for e in self.backstops):
            raise ValueError("backstop evidence does not bind registered state")
        if any(
            t.events[0].dataset_id != first.dataset_id
            or not t.events[0].index < first.mark_index <= t.events[-1].index
            for t in self.tapes
        ):
            raise ValueError("ADL tape does not cover batch clock")
        _ = self.initial_snapshot().total_equity_quote

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_batch_plan_v1",
            "batch_id": self.batch_id,
            "product": "futures"
            if isinstance(self.members[0].state, FuturesMarginAccount)
            else "credit",
            "members": [m.payload() for m in self.members],
            "backstops": [e.payload() for e in self.backstops],
            "tape_digests": [t.digest for t in self.tapes],
            "max_operations": self.max_operations,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    def initial_snapshot(self) -> ClearingSnapshot:
        return ClearingSnapshot(self.digest, self.digest, 0, self.members)


@dataclass(frozen=True, slots=True)
class ClearingRequest:
    operation_id: str
    expected_head_digest: str
    user_id: str
    fund_id: str
    kind: ClearingKind
    asset: str | None = None
    limit: Fraction | None = None
    evidence_digest: str | None = None

    def __post_init__(self) -> None:
        for name in (self.operation_id, self.user_id, self.fund_id):
            symbol(name)
        _pin(self.expected_head_digest, "clearing parent")
        kind: object = self.kind
        if (
            self.user_id == self.fund_id
            or type(kind) is not str
            or kind
            not in (
                "flat_debt_payment",
                "credit_payment",
                "scope_backstop",
                "bilateral_adl",
            )
        ):
            raise ValueError("invalid clearing request kind or participants")
        if (
            (self.asset is not None)
            != (self.kind in ("credit_payment", "bilateral_adl"))
            or (self.limit is not None) != (self.kind != "scope_backstop")
            or (self.evidence_digest is not None)
            != (self.kind in ("scope_backstop", "bilateral_adl"))
        ):
            raise ValueError("clearing request fields differ from kind")
        if self.asset is not None:
            symbol(self.asset)
        if self.limit is not None:
            amount(self.limit, "clearing limit", positive=True)
        if self.evidence_digest is not None:
            _pin(self.evidence_digest, "clearing evidence")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_request_v1",
            "operation_id": self.operation_id,
            "expected_head_digest": self.expected_head_digest,
            "user_id": self.user_id,
            "fund_id": self.fund_id,
            "kind": self.kind,
            "asset": self.asset,
            "limit": None if self.limit is None else str(self.limit),
            "evidence_digest": self.evidence_digest,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object) -> ClearingRequest:
        p = record(
            value,
            {
                "schema",
                "operation_id",
                "expected_head_digest",
                "user_id",
                "fund_id",
                "kind",
                "asset",
                "limit",
                "evidence_digest",
            },
            field="clearing request",
        )
        if type(p["schema"]) is not str or p["schema"] != "local_clearing_request_v1":
            raise ValueError("clearing request schema differs")
        return cls(
            p["operation_id"],
            p["expected_head_digest"],
            p["user_id"],
            p["fund_id"],
            p["kind"],
            p["asset"],
            None if p["limit"] is None else fraction(p["limit"], "clearing limit"),
            p["evidence_digest"],
        )


@dataclass(frozen=True, slots=True)
class ClearingSnapshot:
    plan_digest: str
    head_digest: str
    sequence: int
    members: tuple[ClearingMember, ...]

    def entry(self, account_id: str) -> ClearingMember:
        symbol(account_id)
        for m in self.members:
            if m.account_id == account_id:
                return m
        raise ValueError("clearing account is not registered")

    def member(self, account_id: str) -> NativeAccount:
        return self.entry(account_id).state

    @property
    def total_equity_quote(self) -> Fraction:
        return amount(sum((m.equity_quote for m in self.members), ZERO), "batch equity")


@dataclass(frozen=True, slots=True)
class ClearingCommit:
    request: ClearingRequest
    plan_digest: str
    sequence: int
    receipt: NativeReceipt
    members: tuple[ClearingMember, ...]

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_commit_v1",
            "plan_digest": self.plan_digest,
            "sequence": self.sequence,
            "request": self.request.payload(),
            "receipt": self.receipt.payload(),
            "receipt_digest": self.receipt.digest,
            "members": [m.payload() for m in self.members],
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @property
    def after(self) -> ClearingSnapshot:
        return ClearingSnapshot(
            self.plan_digest, self.digest, self.sequence, self.members
        )


def apply_clearing_request(
    plan: ClearingBatchPlan, before: ClearingSnapshot, request: ClearingRequest
) -> ClearingCommit:
    """Apply only to the supplied latest snapshot; persistence supplies the CAS."""
    if (
        before.plan_digest != plan.digest
        or request.expected_head_digest != before.head_digest
    ):
        raise ValueError("clearing request parent is stale")
    if before.sequence >= plan.max_operations:
        raise ValueError("clearing operation bound exhausted")
    user_entry, fund_entry = (
        before.entry(request.user_id),
        before.entry(request.fund_id),
    )
    if user_entry.economic_owner_id == fund_entry.economic_owner_id:
        raise ValueError("external clearing cannot use the same owner")
    user, fund = user_entry.state, fund_entry.state
    receipt: NativeReceipt
    updated_user: NativeAccount
    updated_fund: NativeAccount
    if isinstance(user, CreditOrderAccount) and isinstance(fund, CreditOrderAccount):
        if (
            request.kind != "credit_payment"
            or request.asset is None
            or request.limit is None
        ):
            raise ValueError("clearing request product differs")
        credit_pair = CreditClearingPair(request.user_id, request.fund_id, user, fund)
        receipt = pay_credit_default(
            credit_pair,
            request.asset,
            max_units=request.limit,
            expected_pair_digest=credit_pair.digest,
        )
        updated_user, updated_fund = receipt.after.debtor, receipt.after.fund
    elif isinstance(user, FuturesMarginAccount) and isinstance(
        fund, FuturesMarginAccount
    ):
        pair = FuturesClearingPair(request.user_id, request.fund_id, user, fund)
        if request.kind == "flat_debt_payment" and request.limit is not None:
            receipt = pay_flat_futures_debt(
                pair, max_payment_quote=request.limit, expected_pair_digest=pair.digest
            )
        elif request.kind == "scope_backstop":
            evidence = next(
                (e for e in plan.backstops if e.book.digest == request.evidence_digest),
                None,
            )
            if evidence is None:
                raise ValueError("backstop evidence not registered")
            receipt = transfer_backstop_scope(
                pair,
                prior_liquidation=evidence.prior,
                book_receipt=evidence.book,
                expected_book_digest=evidence.book.digest,
                expected_pair_digest=pair.digest,
            )
        elif (
            request.kind == "bilateral_adl"
            and request.asset is not None
            and request.limit is not None
        ):
            tape = next(
                (t for t in plan.tapes if t.digest == request.evidence_digest), None
            )
            if tape is None:
                raise ValueError("ADL tape not registered")
            receipt = reduce_adl_pair(
                pair,
                tape=tape,
                expected_tape_digest=tape.digest,
                asset=request.asset,
                max_quantity=request.limit,
                expected_pair_digest=pair.digest,
            )
        else:
            raise ValueError("clearing request product differs")
        updated_user, updated_fund = receipt.after.user, receipt.after.counterparty
    else:
        raise ValueError("clearing request product differs")
    updated = {request.user_id: updated_user, request.fund_id: updated_fund}
    members = tuple(
        replace(m, state=updated[m.account_id]) if m.account_id in updated else m
        for m in before.members
    )
    result = ClearingCommit(request, plan.digest, before.sequence + 1, receipt, members)
    if result.after.total_equity_quote != before.total_equity_quote:
        raise ValueError("clearing batch equity does not conserve")
    return result
