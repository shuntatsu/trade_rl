"""Native clearing roster and optional observed clock; no new monetary ledger."""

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
    revision,
    roster,
    symbol,
)
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.collateral_conversion import (
    CollateralConversion,
    convert_collateral,
)
from trade_rl.simulation.product_accounts.collateral_event import (
    MultiCollateralMarketEvent,
)
from trade_rl.simulation.product_accounts.credit_clearing import (
    CreditClearingPair,
    CreditClearingResult,
    pay_credit_default,
)
from trade_rl.simulation.product_accounts.credit_event import CreditMarketEvent
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount
from trade_rl.simulation.product_accounts.event import (
    HyperliquidEventResult,
    HyperliquidMarketEvent,
    HyperliquidMarketRow,
    _advance_marked_hyperliquid_event,
    _mark_hyperliquid_event,
)
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.hyperliquid import (
    HOUR_NS,
    HyperliquidAssetRule,
    HyperliquidFundingEvent,
)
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
from trade_rl.simulation.stateful.clearing_product_clock import (
    CreditClearingClock,
    MultiCollateralClearingClock,
    ProductClock,
    ProductClockReceipt,
    ProductEvent,
    ProductEventResult,
    advance_credit_clock,
    advance_multi_clock,
    common_market,
)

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
    """Trusted fixed roster and pinned evidence, not a venue registry."""

    batch_id: str
    members: tuple[ClearingMember, ...]
    backstops: tuple[BackstopEvidence, ...] = ()
    tapes: tuple[HyperliquidEventTape, ...] = ()
    max_operations: int = 128
    clock_enabled: bool = False
    product_clocks: tuple[ProductClock, ...] = ()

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
        if type(self.product_clocks) is not tuple or (
            self.product_clocks and not self.clock_enabled
        ):
            raise ValueError("product clearing clocks require explicit clock mode")
        if type(self.clock_enabled) is not bool:
            raise ValueError("clearing clock flag must be native bool")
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
        if self.product_clocks:
            _validate_product_plan(self)
        elif self.clock_enabled:
            _validate_clock_plan(self)
        elif any(
            t.events[0].dataset_id != first.dataset_id
            or not t.events[0].index < first.mark_index <= t.events[-1].index
            for t in self.tapes
        ):
            raise ValueError("ADL tape does not cover batch clock")
        _ = self.initial_snapshot().total_equity_quote

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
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
        if self.clock_enabled:
            payload.update(
                schema="local_clearing_clock_plan_v1",
                clock_enabled=True,
                clock_order="next_mark_all_then_account_id_order_funding_book_shared_capacity",
            )
        if self.product_clocks:
            payload.update(
                schema="local_clearing_product_clock_plan_v1",
                clock_order="next_row_native_account_id_order_shared_market_capacity",
                product_clocks=[c.payload() for c in self.product_clocks],
                conversion="explicit_owned_sale_current_row_shared_asset_capacity",
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    def initial_snapshot(self) -> ClearingSnapshot:
        return ClearingSnapshot(
            self.digest, self.digest, 0, self.members, self.backstops
        )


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
class ClearingClockRequest:
    """Advance the entire registered roster by exactly one pinned market row."""

    operation_id: str
    expected_head_digest: str
    next_index: int

    def __post_init__(self) -> None:
        symbol(self.operation_id)
        _pin(self.expected_head_digest, "clearing parent")
        revision(self.next_index)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_clock_request_v1",
            "operation_id": self.operation_id,
            "expected_head_digest": self.expected_head_digest,
            "next_index": self.next_index,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object) -> ClearingClockRequest:
        p = record(
            value,
            {"schema", "operation_id", "expected_head_digest", "next_index"},
            field="clearing clock request",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"] != "local_clearing_clock_request_v1"
        ):
            raise ValueError("clearing clock request schema differs")
        return cls(
            p["operation_id"], p["expected_head_digest"], revision(p["next_index"])
        )


@dataclass(frozen=True, slots=True)
class ClearingCollateralSaleRequest:
    operation_id: str
    expected_head_digest: str
    account_id: str
    asset: str
    units: Fraction

    def __post_init__(self) -> None:
        for name in (self.operation_id, self.account_id, self.asset):
            symbol(name)
        _pin(self.expected_head_digest, "clearing parent")
        amount(self.units, "owned collateral sale units", positive=True)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_collateral_sale_request_v1",
            "operation_id": self.operation_id,
            "expected_head_digest": self.expected_head_digest,
            "account_id": self.account_id,
            "asset": self.asset,
            "units": str(self.units),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object) -> ClearingCollateralSaleRequest:
        p = record(
            value,
            {
                "schema",
                "operation_id",
                "expected_head_digest",
                "account_id",
                "asset",
                "units",
            },
            field="clearing collateral sale request",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"] != "local_clearing_collateral_sale_request_v1"
        ):
            raise ValueError("clearing collateral sale request schema differs")
        return cls(
            p["operation_id"],
            p["expected_head_digest"],
            p["account_id"],
            p["asset"],
            fraction(p["units"], "collateral sale units"),
        )


ClearingOperation = (
    ClearingRequest | ClearingClockRequest | ClearingCollateralSaleRequest
)


def decode_clearing_operation(value: object) -> ClearingOperation:
    if (
        type(value) is dict
        and type(value.get("schema")) is str
        and value["schema"] == "local_clearing_clock_request_v1"
    ):
        return ClearingClockRequest.from_payload(value)
    if (
        type(value) is dict
        and type(value.get("schema")) is str
        and value["schema"] == "local_clearing_collateral_sale_request_v1"
    ):
        return ClearingCollateralSaleRequest.from_payload(value)
    return ClearingRequest.from_payload(value)


@dataclass(frozen=True, slots=True)
class ClearingClockReceipt:
    next_index: int
    timestamp_ns: int
    member_events: tuple[tuple[str, str, HyperliquidEventResult], ...]
    remaining_capacity: tuple[tuple[str, Fraction], ...]
    mark_delta_quote: Fraction
    funding_delta_quote: Fraction
    execution_delta_quote: Fraction
    backstops: tuple[BackstopEvidence, ...]

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_clock_receipt_v1",
            "next_index": self.next_index,
            "timestamp_ns": self.timestamp_ns,
            "members": [
                {
                    "account_id": key,
                    "observed_event_digest": observed,
                    "event_receipt": receipt.payload(),
                }
                for key, observed, receipt in self.member_events
            ],
            "remaining_capacity": [
                [name, str(q)] for name, q in self.remaining_capacity
            ],
            "mark_delta_quote": str(self.mark_delta_quote),
            "funding_delta_quote": str(self.funding_delta_quote),
            "execution_delta_quote": str(self.execution_delta_quote),
            "backstops": [e.payload() for e in self.backstops],
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class ClearingSnapshot:
    plan_digest: str
    head_digest: str
    sequence: int
    members: tuple[ClearingMember, ...]
    current_backstops: tuple[BackstopEvidence, ...] = ()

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
    request: ClearingOperation
    plan_digest: str
    sequence: int
    receipt: (
        NativeReceipt
        | ClearingClockReceipt
        | ProductClockReceipt
        | CollateralConversion
    )
    members: tuple[ClearingMember, ...]
    current_backstops: tuple[BackstopEvidence, ...] = ()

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
            self.plan_digest,
            self.digest,
            self.sequence,
            self.members,
            self.current_backstops,
        )


def apply_clearing_request(
    plan: ClearingBatchPlan, before: ClearingSnapshot, request: ClearingOperation
) -> ClearingCommit:
    """Apply only to the supplied latest snapshot; persistence supplies the CAS."""
    if (
        before.plan_digest != plan.digest
        or request.expected_head_digest != before.head_digest
    ):
        raise ValueError("clearing request parent is stale")
    if before.sequence >= plan.max_operations:
        raise ValueError("clearing operation bound exhausted")
    if type(request) is ClearingClockRequest:
        if plan.product_clocks:
            return _advance_product_clock(plan, before, request)
        return _advance_clock(plan, before, request)
    if type(request) is ClearingCollateralSaleRequest:
        return _sell_collateral(plan, before, request)
    if type(request) is not ClearingRequest:
        raise ValueError("clearing requires a native operation")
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
                (
                    e
                    for e in before.current_backstops
                    if e.book.digest == request.evidence_digest
                ),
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
    result = ClearingCommit(
        request,
        plan.digest,
        before.sequence + 1,
        receipt,
        members,
        tuple(
            e
            for e in before.current_backstops
            if any(m.state == e.book.after for m in members)
        ),
    )
    if result.after.total_equity_quote != before.total_equity_quote:
        raise ValueError("clearing batch equity does not conserve")
    return result


def _tape_for(plan: ClearingBatchPlan, state: NativeAccount) -> HyperliquidEventTape:
    if (
        type(state) is not FuturesMarginAccount
        or state.hyperliquid_rules is None
        or state.account.collateral is not None
    ):
        raise ValueError("clearing clock supports native Hyperliquid USDC scopes only")
    matches = tuple(
        t
        for t in plan.tapes
        if t.events[0].rules_digest == state.hyperliquid_rules.digest
    )
    if len(matches) != 1:
        raise ValueError(
            "clearing clock requires one pinned tape per native rule roster"
        )
    return matches[0]


def _at(tape: HyperliquidEventTape, index: int) -> HyperliquidMarketEvent:
    offset = index - tape.events[0].index
    if not 0 <= offset < len(tape.events):
        raise ValueError("clearing clock reached end of pinned tape")
    return tape.events[offset]


def _common_observations(
    events: tuple[HyperliquidMarketEvent, ...],
) -> dict[str, HyperliquidMarketRow]:
    """Reject conflicting overlapping observations; never add their capacity."""
    rows: dict[str, HyperliquidMarketRow] = {}
    funding: dict[str, HyperliquidFundingEvent] = {}
    first = events[0]
    for event in events:
        if (event.index, event.timestamp_ns, event.dataset_id) != (
            first.index,
            first.timestamp_ns,
            first.dataset_id,
        ):
            raise ValueError("clearing clock tape alignment differs")
        for row in event.rows:
            if rows.setdefault(row.symbol, row) != row:
                raise ValueError("clearing clock shared market observation differs")
        for item in event.funding:
            if funding.setdefault(item.symbol, item) != item:
                raise ValueError("clearing clock shared funding observation differs")
    return rows


def _require_current_observation(
    state: FuturesMarginAccount, event: HyperliquidMarketEvent
) -> None:
    rules = state.hyperliquid_rules
    if (
        rules is None
        or event.dataset_id != state.dataset_id
        or event.rules_digest != rules.digest
        or event.index != state.mark_index
        or event.timestamp_ns != state.mark_time_ns
        or tuple((r.symbol, r.mark_price) for r in event.rows)
        != tuple((p.contract.symbol, p.mark_price) for p in state.account.positions)
        or tuple(f.digest for f in event.funding) != state.funding_event_digests
    ):
        raise ValueError("clearing clock opening/current observation differs")
    rules._require_time(event.timestamp_ns)


def _validate_clock_plan(plan: ClearingBatchPlan) -> None:
    if not plan.tapes or plan.backstops:
        raise ValueError(
            "clearing clock requires tapes and no imported backstop evidence"
        )
    opening = plan.members[0].state.mark_index
    start = plan.tapes[0].events[0].index
    end = plan.tapes[0].events[-1].index
    if (
        start not in (opening, opening - 1)
        or not opening < end <= opening + plan.max_operations
        or sum(len(t.events) * len(t.events[0].rows) for t in plan.tapes) > 100_000
    ):
        raise ValueError("clearing clock opening or tape work bound differs")
    used: set[str] = set()
    common_rules: tuple[str, str, int, int] | None = None
    assets: dict[str, HyperliquidAssetRule] = {}
    work = 0
    for member in plan.members:
        state = member.state
        tape = _tape_for(plan, state)
        assert (
            isinstance(state, FuturesMarginAccount)
            and state.hyperliquid_rules is not None
        )
        rules = state.hyperliquid_rules
        identity = (
            rules.network,
            rules.source_sha256,
            rules.observed_at_ns,
            rules.valid_until_ns,
        )
        if common_rules is None:
            common_rules = identity
        if identity != common_rules or any(
            assets.setdefault(a.name, a) != a for a in rules.assets
        ):
            raise ValueError("clearing clock shared venue rules differ")
        work += len(rules.assets) * (end - opening + 1)
        if work > 100_000:
            raise ValueError("clearing clock member-event work bound exceeded")
        _require_current_observation(state, _at(tape, opening))
        rules._require_time(tape.events[-1].timestamp_ns)
        if tuple(r.symbol for r in tape.events[0].rows) != tuple(
            p.contract.symbol for p in state.account.positions
        ):
            raise ValueError("clearing clock tape roster differs")
        used.add(tape.digest)
    if used != {t.digest for t in plan.tapes} or any(
        (t.events[0].index, t.events[-1].index) != (start, end) for t in plan.tapes
    ):
        raise ValueError("clearing clock has unused or misaligned tape")
    for index in range(start, end + 1):
        _common_observations(tuple(_at(t, index) for t in plan.tapes))


def _advance_clock(
    plan: ClearingBatchPlan, before: ClearingSnapshot, request: ClearingClockRequest
) -> ClearingCommit:
    if not plan.clock_enabled:
        raise ValueError("clearing clock is disabled")
    current = before.members[0].state.mark_index
    if request.next_index != current + 1:
        raise ValueError("clearing clock requires next observed index")
    events = []
    states = []
    # Mark every member first, and use one shared observed capacity roster.
    for member in before.members:
        state = member.state
        tape = _tape_for(plan, state)
        assert isinstance(state, FuturesMarginAccount)
        _require_current_observation(state, _at(tape, current))
        if state.order_book.active_orders or state.reservations:
            raise ValueError("clearing clock refuses ordinary pending orders")
        event = _at(tape, request.next_index)
        states.append(state)
        events.append(event)
    shared = _common_observations(tuple(events))
    capacity = {name: row.executable_quantity for name, row in shared.items()}
    # All native marks/funding are settled at the same observed row. The
    # deterministic account-ID order allocates only the remaining capacity.
    marked = tuple(
        _mark_hyperliquid_event(s, e, expected_event_digest=e.digest)
        for s, e in zip(states, events, strict=True)
    )
    updated = []
    receipts = []
    backstops = []
    mark_delta = funding_delta = execution_delta = ZERO
    for member, state, event, mark_state in zip(
        before.members, states, events, marked, strict=True
    ):
        observed = replace(
            event,
            rows=tuple(
                replace(r, executable_quantity=capacity[r.symbol]) for r in event.rows
            ),
        )
        # Replay the exact pre-liquidation funded state for subsequent
        # backstop evidence. This is immutable; only the native result commits.
        funded = (
            mark_state.fund_hyperliquid_hour(event.funding)
            if event.funding
            else mark_state
        )
        result = _advance_marked_hyperliquid_event(state, observed, mark_state)
        if result.fills or result.expired_order_ids:
            raise ValueError("clearing clock unexpectedly executed ordinary orders")
        mark_change = sum(
            (
                p.quantity * p.contract.multiplier * (r.mark_price - p.mark_price)
                for p, r in zip(state.account.positions, event.rows, strict=True)
            ),
            ZERO,
        )
        funding_change = (
            -sum(
                (
                    p.quantity * p.contract.multiplier * f.oracle_price * f.hourly_rate
                    for p, f in zip(state.account.positions, event.funding, strict=True)
                ),
                ZERO,
            )
            if event.funding
            else ZERO
        )
        execution_change = ZERO
        book = result.liquidation
        if book is not None:
            position = funded.account.positions[funded.account._index(book.symbol)]
            execution_change = (
                book.filled_quantity
                * position.contract.multiplier
                * (position.mark_price - book.execution_price)
                - book.ordinary_fee_quote
                - book.clearance_fee_quote
            )
            if book.before_digest != funded.digest:
                raise ValueError("clearing clock liquidation preimage differs")
            if book.status == "still_breached" and book.backstop_threshold_crossed:
                backstops.append(BackstopEvidence(funded, book))
        if (
            mark_state.account.equity_quote - state.account.equity_quote != mark_change
            or funded.account.equity_quote - mark_state.account.equity_quote
            != funding_change
            or result.after.account.equity_quote - funded.account.equity_quote
            != execution_change
            or result.net_equity_delta_quote
            != mark_change + funding_change + execution_change
            or result.after.account.net_external_clearing_quote
            != state.account.net_external_clearing_quote
            or result.after.account.external_clearing_operations
            != state.account.external_clearing_operations
        ):
            raise ValueError(
                "clearing clock native financial components do not reconcile"
            )
        for row, remaining in zip(
            observed.rows, result.remaining_capacity, strict=True
        ):
            consumed = (
                abs(book.filled_quantity)
                if book is not None and book.symbol == row.symbol
                else ZERO
            )
            if remaining != capacity[row.symbol] - consumed or remaining < ZERO:
                raise ValueError("clearing clock shared capacity differs")
            capacity[row.symbol] = remaining
        updated.append(replace(member, state=result.after))
        receipts.append((member.account_id, event.digest, result))
        mark_delta += mark_change
        funding_delta += funding_change
        execution_delta += execution_change
    evidence = tuple(backstops)
    receipt = ClearingClockReceipt(
        request.next_index,
        events[0].timestamp_ns,
        tuple(receipts),
        tuple(sorted(capacity.items())),
        amount(mark_delta, "clock mark delta"),
        amount(funding_delta, "clock funding delta"),
        amount(execution_delta, "clock execution delta"),
        evidence,
    )
    commit = ClearingCommit(
        request, plan.digest, before.sequence + 1, receipt, tuple(updated), evidence
    )
    if (
        commit.after.total_equity_quote - before.total_equity_quote
        != mark_delta + funding_delta + execution_delta
    ):
        raise ValueError("clearing clock total equity does not reconcile")
    return commit


def _require_product_current(clock: ProductClock, state: NativeAccount) -> ProductEvent:
    if type(clock) is CreditClearingClock and type(state) is CreditOrderAccount:
        return clock.require_current(state)
    if (
        type(clock) is MultiCollateralClearingClock
        and type(state) is FuturesMarginAccount
    ):
        return clock.require_current(state)
    raise ValueError("clearing product clock differs from native account")


def _require_sale_capacity(members: tuple[ClearingMember, ...]) -> dict[str, Fraction]:
    available: dict[str, Fraction] = {}
    used: dict[str, Fraction] = {}
    for m in members:
        s = m.state
        if not isinstance(s, FuturesMarginAccount) or s.account.collateral is None:
            raise ValueError("collateral capacity requires multi-collateral accounts")
        inv = s.account.collateral
        for p, u in zip(inv.observation.prices, inv.used_capacity_units, strict=True):
            if available.setdefault(p.asset, p.executable_units) != p.executable_units:
                raise ValueError(
                    "shared collateral conversion capacity observation differs"
                )
            used[p.asset] = used.get(p.asset, ZERO) + u
    if any(used[name] > q for name, q in available.items()):
        raise ValueError("shared collateral conversion capacity exceeded")
    return {name: q - used[name] for name, q in available.items()}


def _validate_product_plan(plan: ClearingBatchPlan) -> None:
    clocks = plan.product_clocks
    if (
        plan.tapes
        or plan.backstops
        or len(clocks) != len(plan.members)
        or any(
            type(c) not in (CreditClearingClock, MultiCollateralClearingClock)
            for c in clocks
        )
        or tuple(c.account_id for c in clocks)
        != tuple(m.account_id for m in plan.members)
    ):
        raise ValueError(
            "product clearing requires one ordered native clock per member"
        )
    first = clocks[0]
    opening = plan.members[0].state.mark_index
    start, end = first.tape.events[0].index, first.tape.events[-1].index
    if not start <= opening < end <= opening + plan.max_operations:
        raise ValueError("product clearing opening or clock work bound differs")
    work = 0
    for m, c in zip(plan.members, clocks, strict=True):
        if type(c) is not type(first) or (
            c.tape.events[0].index,
            c.tape.events[-1].index,
        ) != (start, end):
            raise ValueError("product clearing clock rosters differ")
        _require_product_current(c, m.state)
        work += len(c.tape.events) * len(c.tape.events[0].rows)
        if isinstance(c, MultiCollateralClearingClock):
            work += len(c.tape.events) * len(c.tape.events[0].collateral.prices)
        if work > 100_000:
            raise ValueError("product clearing clock work bound exceeded")
    for index in range(start, end + 1):
        common_market(tuple(c.at(index) for c in clocks))
    if isinstance(first, MultiCollateralClearingClock):
        _require_sale_capacity(plan.members)


def _advance_product_clock(
    plan: ClearingBatchPlan, before: ClearingSnapshot, request: ClearingClockRequest
) -> ClearingCommit:
    current = before.members[0].state.mark_index
    if request.next_index != current + 1:
        raise ValueError("clearing clock requires next observed index")
    clocks = plan.product_clocks
    for m, c in zip(before.members, clocks, strict=True):
        if (
            m.account_id != c.account_id
            or m.state.mark_index != current
            or m.state.order_book.active_orders
            or m.state.reservations
        ):
            raise ValueError(
                "product clearing current roster or pending orders differs"
            )
        _require_product_current(c, m.state)
    events = tuple(c.at(request.next_index) for c in clocks)
    capacity = common_market(events)
    mark = interest = funding = execution = ZERO
    members = []
    receipts = []
    for m, c, e in zip(before.members, clocks, events, strict=True):
        state = m.state
        result: ProductEventResult
        updated: NativeAccount
        if (
            isinstance(c, CreditClearingClock)
            and isinstance(state, CreditOrderAccount)
            and isinstance(e, CreditMarketEvent)
        ):
            result, delta, charge, trade = advance_credit_clock(c, state, e, capacity)
            interest += charge
            updated = result.after.account
        elif (
            isinstance(c, MultiCollateralClearingClock)
            and isinstance(state, FuturesMarginAccount)
            and isinstance(e, MultiCollateralMarketEvent)
        ):
            result, delta, charge, trade = advance_multi_clock(c, state, e, capacity)
            funding += charge
            updated = result.after
        else:
            raise ValueError("product clearing clock type differs")
        mark += delta
        execution += trade
        members.append(replace(m, state=updated))
        receipts.append((m.account_id, e.digest, result))
    receipt = ProductClockReceipt(
        request.next_index,
        events[0].timestamp_ns,
        tuple(receipts),
        tuple(sorted(capacity.items())),
        amount(mark, "clock mark delta"),
        amount(interest, "clock interest delta"),
        amount(funding, "clock funding delta"),
        amount(execution, "clock execution delta"),
    )
    result_commit = ClearingCommit(
        request, plan.digest, before.sequence + 1, receipt, tuple(members)
    )
    if (
        result_commit.after.total_equity_quote - before.total_equity_quote
        != mark + interest + funding + execution
    ):
        raise ValueError("product clearing batch equity does not reconcile")
    return result_commit


def _sell_collateral(
    plan: ClearingBatchPlan,
    before: ClearingSnapshot,
    request: ClearingCollateralSaleRequest,
) -> ClearingCommit:
    if not plan.product_clocks or not isinstance(
        plan.product_clocks[0], MultiCollateralClearingClock
    ):
        raise ValueError("collateral sale requires multi-collateral clearing clock")
    member = before.entry(request.account_id)
    clock = next(c for c in plan.product_clocks if c.account_id == request.account_id)
    state = member.state
    if not isinstance(state, FuturesMarginAccount) or not isinstance(
        clock, MultiCollateralClearingClock
    ):
        raise ValueError("collateral sale requires native inventory")
    clock.require_current(state)
    available = _require_sale_capacity(before.members)
    if request.asset not in available or request.units > available[request.asset]:
        raise ValueError("shared collateral sale capacity exceeded")
    receipt = convert_collateral(
        state, request.asset, -request.units, processing_index=state.mark_index
    )
    clock.require_current(receipt.after)
    members = tuple(
        replace(m, state=receipt.after) if m.account_id == request.account_id else m
        for m in before.members
    )
    after_capacity = _require_sale_capacity(members)
    if after_capacity != {
        name: q - (request.units if name == request.asset else ZERO)
        for name, q in available.items()
    }:
        raise ValueError("shared collateral sale capacity does not reconcile")
    result = ClearingCommit(request, plan.digest, before.sequence + 1, receipt, members)
    inv = state.account.collateral
    assert inv is not None
    mark = inv.observation.prices[inv.policy.symbols.index(request.asset)].mark_quote
    if (
        result.after.total_equity_quote - before.total_equity_quote
        != -request.units * (mark - receipt.execution_price_quote) - receipt.fee_quote
    ):
        raise ValueError("clearing collateral sale equity does not reconcile")
    return result
