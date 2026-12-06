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
from trade_rl.simulation.product_accounts.clearing_capital import (
    ClearingCapitalTransfer,
    require_idle_capital,
    transfer_clearing_capital,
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
from trade_rl.simulation.product_accounts.hyperliquid_documented import (
    documented_adl_score,
    documented_priority_digest,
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
    reserve_account_ids: tuple[str, ...] = ()
    documented_priority: bool = False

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
        if type(self.reserve_account_ids) is not tuple:
            raise ValueError("reserve identities require native tuple")
        for reserve_id in self.reserve_account_ids:
            symbol(reserve_id)
        if self.reserve_account_ids != tuple(
            sorted(set(self.reserve_account_ids))
        ) or not set(self.reserve_account_ids) <= set(ids):
            raise ValueError("reserve identity roster differs")
        if self.reserve_account_ids:
            if len(ids) - len(self.reserve_account_ids) < 2:
                raise ValueError(
                    "reserve plan requires at least two initially active accounts"
                )
            for m in self.members:
                if m.account_id in self.reserve_account_ids:
                    require_idle_capital(m.state)
                    if m.equity_quote <= ZERO:
                        raise ValueError("opening reserve capital must be positive")
        if type(self.documented_priority) is not bool:
            raise ValueError("documented priority flag must be native bool")
        if self.documented_priority:
            if not self.clock_enabled or self.product_clocks:
                raise ValueError(
                    "documented priority requires native Hyperliquid clock"
                )
            owner_symbols: set[tuple[str, str]] = set()
            cross_owners: set[str] = set()
            for m in self.members:
                assert isinstance(m.state, FuturesMarginAccount)
                if m.state.account.collateral_scope != "isolated":
                    if m.economic_owner_id in cross_owners:
                        raise ValueError(
                            "documented priority refuses multiple cross scopes for one owner"
                        )
                    cross_owners.add(m.economic_owner_id)
                for position in m.state.account.positions:
                    key = (m.economic_owner_id, position.contract.symbol)
                    if key in owner_symbols:
                        raise ValueError(
                            "documented priority refuses duplicate owner symbol"
                        )
                    owner_symbols.add(key)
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
        if self.documented_priority:
            payload.update(
                schema="local_clearing_documented_priority_plan_v1",
                documented_priority_digest=documented_priority_digest(),
            )
        if self.reserve_account_ids:
            payload.update(
                schema="local_clearing_capital_lifecycle_plan_v1",
                underlying_plan_schema=payload["schema"],
                reserve_account_ids=list(self.reserve_account_ids),
                capital_lifecycle="pre_registered_finite_reserve_activation_and_permanent_retirement",
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    def initial_snapshot(self) -> ClearingSnapshot:
        return ClearingSnapshot(
            self.digest,
            self.digest,
            0,
            self.members,
            self.backstops,
            ClearingLifecycle(self.reserve_account_ids, ())
            if self.reserve_account_ids
            else None,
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


@dataclass(frozen=True, slots=True)
class ClearingCapitalTransferRequest:
    operation_id: str
    expected_head_digest: str
    source_id: str
    recipient_id: str
    asset: str
    units: Fraction

    def __post_init__(self) -> None:
        for name in (self.operation_id, self.source_id, self.recipient_id, self.asset):
            symbol(name)
        _pin(self.expected_head_digest, "clearing parent")
        amount(self.units, "capital transfer units", positive=True)
        if self.source_id == self.recipient_id:
            raise ValueError("capital transfer requires distinct accounts")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_capital_transfer_request_v1",
            "operation_id": self.operation_id,
            "expected_head_digest": self.expected_head_digest,
            "source_id": self.source_id,
            "recipient_id": self.recipient_id,
            "asset": self.asset,
            "units": str(self.units),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object) -> ClearingCapitalTransferRequest:
        p = record(
            value,
            {
                "schema",
                "operation_id",
                "expected_head_digest",
                "source_id",
                "recipient_id",
                "asset",
                "units",
            },
            field="capital transfer request",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"] != "local_clearing_capital_transfer_request_v1"
        ):
            raise ValueError("capital transfer request schema differs")
        return cls(
            p["operation_id"],
            p["expected_head_digest"],
            p["source_id"],
            p["recipient_id"],
            p["asset"],
            fraction(p["units"], "capital units"),
        )


@dataclass(frozen=True, slots=True)
class ClearingMembershipRequest:
    operation_id: str
    expected_head_digest: str
    account_id: str
    action: Literal["activate", "retire"]

    def __post_init__(self) -> None:
        symbol(self.operation_id)
        symbol(self.account_id)
        _pin(self.expected_head_digest, "clearing parent")
        action: object = self.action
        if type(action) is not str or action not in ("activate", "retire"):
            raise ValueError("invalid clearing membership action")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_membership_request_v1",
            "operation_id": self.operation_id,
            "expected_head_digest": self.expected_head_digest,
            "account_id": self.account_id,
            "action": self.action,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object) -> ClearingMembershipRequest:
        p = record(
            value,
            {"schema", "operation_id", "expected_head_digest", "account_id", "action"},
            field="clearing membership request",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"] != "local_clearing_membership_request_v1"
        ):
            raise ValueError("clearing membership request schema differs")
        return cls(
            p["operation_id"], p["expected_head_digest"], p["account_id"], p["action"]
        )


@dataclass(frozen=True, slots=True)
class ClearingLifecycle:
    reserve_ids: tuple[str, ...]
    retired_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for ids in (self.reserve_ids, self.retired_ids):
            if type(ids) is not tuple:
                raise ValueError("clearing lifecycle requires native identity tuples")
            for name in ids:
                symbol(name)
            if ids != tuple(sorted(set(ids))):
                raise ValueError("clearing lifecycle requires unique sorted identities")
        if set(self.reserve_ids) & set(self.retired_ids):
            raise ValueError("reserve and retired identities overlap")

    def active(self, account_id: str) -> bool:
        return account_id not in self.reserve_ids and account_id not in self.retired_ids

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_lifecycle_state_v1",
            "reserve_ids": list(self.reserve_ids),
            "retired_ids": list(self.retired_ids),
        }


@dataclass(frozen=True, slots=True)
class ClearingMembershipReceipt:
    account_id: str
    action: Literal["activate", "retire"]
    state_digest: str
    before: ClearingLifecycle
    after: ClearingLifecycle

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_membership_receipt_v1",
            "account_id": self.account_id,
            "action": self.action,
            "state_digest": self.state_digest,
            "before": self.before.payload(),
            "after": self.after.payload(),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class ClearingRankedAdlRequest:
    operation_id: str
    expected_head_digest: str
    user_id: str
    asset: str
    max_quantity: Fraction

    def __post_init__(self) -> None:
        for name in (self.operation_id, self.user_id, self.asset):
            symbol(name)
        _pin(self.expected_head_digest, "clearing parent")
        amount(self.max_quantity, "ranked ADL maximum quantity", positive=True)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_ranked_adl_request_v1",
            "operation_id": self.operation_id,
            "expected_head_digest": self.expected_head_digest,
            "user_id": self.user_id,
            "asset": self.asset,
            "max_quantity": str(self.max_quantity),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object) -> ClearingRankedAdlRequest:
        p = record(
            value,
            {
                "schema",
                "operation_id",
                "expected_head_digest",
                "user_id",
                "asset",
                "max_quantity",
            },
            field="ranked ADL request",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"] != "local_clearing_ranked_adl_request_v1"
        ):
            raise ValueError("ranked ADL request schema differs")
        return cls(
            p["operation_id"],
            p["expected_head_digest"],
            p["user_id"],
            p["asset"],
            fraction(p["max_quantity"], "ADL maximum quantity"),
        )


@dataclass(frozen=True, slots=True)
class ClearingRankedAdlReceipt:
    selected_account_id: str
    ranking: tuple[tuple[str, Fraction], ...]
    clearing: FuturesClearingResult

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_ranked_adl_receipt_v1",
            "documented_priority_digest": documented_priority_digest(),
            "selected_account_id": self.selected_account_id,
            "ranking": [[key, str(score)] for key, score in self.ranking],
            "clearing": self.clearing.payload(),
            "clearing_digest": self.clearing.digest,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


ClearingOperation = (
    ClearingRequest
    | ClearingClockRequest
    | ClearingCollateralSaleRequest
    | ClearingCapitalTransferRequest
    | ClearingMembershipRequest
    | ClearingRankedAdlRequest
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
    if type(value) is dict and type(value.get("schema")) is str:
        if value["schema"] == "local_clearing_capital_transfer_request_v1":
            return ClearingCapitalTransferRequest.from_payload(value)
        if value["schema"] == "local_clearing_membership_request_v1":
            return ClearingMembershipRequest.from_payload(value)
        if value["schema"] == "local_clearing_ranked_adl_request_v1":
            return ClearingRankedAdlRequest.from_payload(value)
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
    lifecycle: ClearingLifecycle | None = None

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
        | ClearingCapitalTransfer
        | ClearingMembershipReceipt
        | ClearingRankedAdlReceipt
    )
    members: tuple[ClearingMember, ...]
    current_backstops: tuple[BackstopEvidence, ...] = ()
    lifecycle: ClearingLifecycle | None = None

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_clearing_commit_v1",
            "plan_digest": self.plan_digest,
            "sequence": self.sequence,
            "request": self.request.payload(),
            "receipt": self.receipt.payload(),
            "receipt_digest": self.receipt.digest,
            "members": [m.payload() for m in self.members],
        }
        if self.lifecycle is not None:
            payload.update(
                schema="local_clearing_lifecycle_commit_v1",
                lifecycle=self.lifecycle.payload(),
            )
        return payload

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
            self.lifecycle,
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
    lifecycle = before.lifecycle
    _require_lifecycle(plan, before)
    if type(request) in (ClearingCapitalTransferRequest, ClearingMembershipRequest):
        if lifecycle is None:
            raise ValueError("clearing capital lifecycle is disabled")
        if isinstance(request, ClearingCapitalTransferRequest):
            result = _capital_transfer(plan, before, request, lifecycle)
        elif isinstance(request, ClearingMembershipRequest):
            result = _membership_transition(plan, before, request, lifecycle)
        else:
            raise ValueError("clearing lifecycle requires a native request")
    else:
        if lifecycle is not None:
            if isinstance(request, ClearingRequest) and not (
                lifecycle.active(request.user_id) and lifecycle.active(request.fund_id)
            ):
                raise ValueError("paired clearing requires active accounts")
            if isinstance(
                request, ClearingCollateralSaleRequest
            ) and not lifecycle.active(request.account_id):
                raise ValueError("collateral sale requires active account")
        result = replace(
            _apply_native_operation(plan, before, request), lifecycle=lifecycle
        )
    _require_lifecycle(plan, result.after)
    return result


def _apply_native_operation(
    plan: ClearingBatchPlan, before: ClearingSnapshot, request: ClearingOperation
) -> ClearingCommit:
    if type(request) is ClearingRankedAdlRequest:
        return _ranked_adl(plan, before, request)
    if type(request) is ClearingClockRequest:
        if plan.product_clocks:
            return _advance_product_clock(plan, before, request)
        return _advance_clock(plan, before, request)
    if type(request) is ClearingCollateralSaleRequest:
        return _sell_collateral(plan, before, request)
    if type(request) is not ClearingRequest:
        raise ValueError("clearing requires a native operation")
    if plan.documented_priority and request.kind == "bilateral_adl":
        raise ValueError("documented priority requires ranked ADL request")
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
    owner_partial: dict[str, int] = {}
    if plan.documented_priority:
        for member, state in zip(before.members, states, strict=True):
            partial = state.hyperliquid_last_partial_ms
            if partial is not None:
                owner = member.economic_owner_id
                owner_partial[owner] = max(owner_partial.get(owner, partial), partial)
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
        context = owner_partial.get(member.economic_owner_id)
        local = state.hyperliquid_last_partial_ms
        if local is not None and context is not None and context <= local:
            context = None
        result = _advance_marked_hyperliquid_event(
            state,
            observed,
            mark_state,
            owner_prior_partial_block_ms=context,
        )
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


def _require_lifecycle(plan: ClearingBatchPlan, state: ClearingSnapshot) -> None:
    life = state.lifecycle
    if not plan.reserve_account_ids:
        if life is not None:
            raise ValueError("unexpected clearing lifecycle state")
        return
    if type(life) is not ClearingLifecycle:
        raise ValueError("missing native clearing lifecycle state")
    if tuple(m.account_id for m in state.members) != tuple(
        m.account_id for m in plan.members
    ) or tuple(m.economic_owner_id for m in state.members) != tuple(
        m.economic_owner_id for m in plan.members
    ):
        raise ValueError("clearing lifecycle roster or ownership differs")
    if not set(life.reserve_ids) <= set(plan.reserve_account_ids) or not set(
        life.retired_ids
    ) <= {m.account_id for m in plan.members}:
        raise ValueError("clearing lifecycle identities differ")
    for m in state.members:
        if m.account_id in life.reserve_ids:
            require_idle_capital(m.state)
        elif m.account_id in life.retired_ids:
            require_idle_capital(m.state, empty=True)


def _capital_transfer(
    plan: ClearingBatchPlan,
    before: ClearingSnapshot,
    request: ClearingCapitalTransferRequest,
    life: ClearingLifecycle,
) -> ClearingCommit:
    if request.source_id not in life.reserve_ids:
        raise ValueError("capital source is not a restricted reserve")
    if not life.active(request.recipient_id):
        raise ValueError("capital recipient must be active")
    source, recipient = (
        before.entry(request.source_id),
        before.entry(request.recipient_id),
    )
    if source.economic_owner_id == recipient.economic_owner_id:
        raise ValueError("external capital transfer cannot use the same owner")
    pair: FuturesClearingPair | CreditClearingPair
    if isinstance(source.state, FuturesMarginAccount) and isinstance(
        recipient.state, FuturesMarginAccount
    ):
        pair = FuturesClearingPair(
            recipient.account_id, source.account_id, recipient.state, source.state
        )
    elif isinstance(source.state, CreditOrderAccount) and isinstance(
        recipient.state, CreditOrderAccount
    ):
        pair = CreditClearingPair(
            recipient.account_id, source.account_id, recipient.state, source.state
        )
    else:
        raise ValueError("capital transfer product differs")
    receipt = transfer_clearing_capital(
        pair, request.asset, request.units, expected_pair_digest=pair.digest
    )
    updated = {
        source.account_id: receipt.source_after,
        recipient.account_id: receipt.recipient_after,
    }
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
        life,
    )
    if result.after.total_equity_quote != before.total_equity_quote:
        raise ValueError("batch capital transfer does not conserve equity")
    return result


def _membership_transition(
    plan: ClearingBatchPlan,
    before: ClearingSnapshot,
    request: ClearingMembershipRequest,
    life: ClearingLifecycle,
) -> ClearingCommit:
    entry = before.entry(request.account_id)
    if request.action == "activate":
        if request.account_id not in life.reserve_ids:
            raise ValueError("activation requires a restricted reserve")
        require_idle_capital(entry.state)
        if entry.equity_quote <= ZERO:
            raise ValueError("activation requires positive reserve capital")
        updated = ClearingLifecycle(
            tuple(x for x in life.reserve_ids if x != request.account_id),
            life.retired_ids,
        )
    else:
        if request.account_id in life.retired_ids:
            raise ValueError("account is already retired")
        require_idle_capital(entry.state, empty=True)
        updated = ClearingLifecycle(
            tuple(x for x in life.reserve_ids if x != request.account_id),
            tuple(sorted((*life.retired_ids, request.account_id))),
        )
    receipt = ClearingMembershipReceipt(
        request.account_id, request.action, entry.state.digest, life, updated
    )
    result = ClearingCommit(
        request,
        plan.digest,
        before.sequence + 1,
        receipt,
        before.members,
        before.current_backstops,
        updated,
    )
    if result.after.total_equity_quote != before.total_equity_quote:
        raise ValueError("membership transition cannot change capital")
    return result


def _ranked_adl(
    plan: ClearingBatchPlan, before: ClearingSnapshot, request: ClearingRankedAdlRequest
) -> ClearingCommit:
    if not plan.documented_priority:
        raise ValueError("ranked ADL requires documented priority mode")
    user = before.entry(request.user_id)
    a = user.state
    if before.lifecycle is not None and not before.lifecycle.active(user.account_id):
        raise ValueError("ranked ADL requires active user")
    if (
        not isinstance(a, FuturesMarginAccount)
        or a.hyperliquid_rules is None
        or a.account.equity_quote >= ZERO
    ):
        raise ValueError("ranked ADL requires negative native scope equity")
    p = a.account.positions[a.account._index(request.asset)]
    if not p.quantity:
        raise ValueError("ranked ADL requires open position")
    candidates = []
    for member in before.members:
        if member.economic_owner_id == user.economic_owner_id or (
            before.lifecycle is not None
            and not before.lifecycle.active(member.account_id)
        ):
            continue
        b = member.state
        if not isinstance(b, FuturesMarginAccount) or b.hyperliquid_rules is None:
            raise ValueError("ranked ADL requires native futures roster")
        other = next(
            (x for x in b.account.positions if x.contract.symbol == request.asset), None
        )
        if (
            other is None
            or p.quantity * other.quantity >= ZERO
            or other.unrealized_pnl_quote <= ZERO
            or b.account.equity_quote <= ZERO
            or not b.margin.can_increase
        ):
            continue
        if a.hyperliquid_rules != b.hyperliquid_rules:
            # Do not silently skip a profitable eligible scope simply because
            # the existing bilateral native owner cannot align its full roster.
            raise ValueError("ranked ADL eligible opponent has unsupported rule roster")
        candidates.append(
            (member.account_id, documented_adl_score(other, b.account.equity_quote))
        )
    ranking = tuple(sorted(candidates, key=lambda item: (-item[1], item[0])))
    if not ranking:
        raise ValueError("ranked ADL has no eligible profitable opposite account")
    selected = before.entry(ranking[0][0])
    b = selected.state
    assert isinstance(b, FuturesMarginAccount)
    pair = FuturesClearingPair(user.account_id, selected.account_id, a, b)
    tape = _tape_for(plan, a)
    actual = reduce_adl_pair(
        pair,
        tape=tape,
        expected_tape_digest=tape.digest,
        asset=request.asset,
        max_quantity=request.max_quantity,
        expected_pair_digest=pair.digest,
    )
    receipt = ClearingRankedAdlReceipt(selected.account_id, ranking, actual)
    updated = {
        user.account_id: actual.after.user,
        selected.account_id: actual.after.counterparty,
    }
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
        before.lifecycle,
    )
    if result.after.total_equity_quote != before.total_equity_quote:
        raise ValueError("ranked ADL batch equity does not conserve")
    return result
