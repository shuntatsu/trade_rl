"""Causal offline credit clock, interest, ordinary fills and maintenance events.

Previous observed rates apply to elapsed principal; current rates are for the
next interval. All monetary changes use the existing immutable credit ledger.
The local liquidation priority is explicit, not a model of exchange priority.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderIntent, TimeInForce
from trade_rl.simulation.product_accounts._values import (
    ONE,
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
    roster,
    rows,
    symbol,
)
from trade_rl.simulation.product_accounts.binance_interest import (
    HOUR_NS,
    PRORATED_FROM_NS,
    SECOND_NS,
    BinanceFillInterest,
    first_interest_charge,
    interest_profile_digest,
    periodic_charges,
)
from trade_rl.simulation.product_accounts.credit_borrowing import (
    CreditBorrowingObservation,
)
from trade_rl.simulation.product_accounts.credit_liquidation import (
    CreditLiquidationResult,
    CreditLiquidationRule,
    CreditLiquidationSide,
    _healthy,
    liquidate_credit,
)
from trade_rl.simulation.product_accounts.credit_margin import CreditAdmissionError
from trade_rl.simulation.product_accounts.credit_reservation import (
    CreditCapacityFillResult,
    CreditFillLimits,
    CreditOrderAccount,
    _remaining,
)
from trade_rl.simulation.quantities import exact_quantity

_YEAR_NS = 365 * 86_400 * 1_000_000_000


def _pin(value: str, field: str) -> None:
    if type(value) is not str or value == "0" * 64:
        raise ValueError(f"{field} requires a native non-null digest")
    require_sha256(value, field=field)


def _rates(value: tuple[Fraction, ...], count: int) -> None:
    if type(value) is not tuple or len(value) != count:
        raise ValueError("credit rates require the complete quote-first asset roster")
    for rate in value:
        amount(rate, "observed annual borrowing rate", nonnegative=True)


@dataclass(frozen=True, slots=True)
class CreditEventPolicy:
    """Complete ordered base-asset liquidation rules with one maintenance boundary."""

    rules: tuple[CreditLiquidationRule, ...]
    binance_hourly_interest: bool = False
    binance_order_execution: bool = False

    def __post_init__(self) -> None:
        if type(self.binance_hourly_interest) is not bool:
            raise ValueError("Binance hourly interest flag must be native bool")
        if type(self.binance_order_execution) is not bool or (
            self.binance_order_execution and not self.binance_hourly_interest
        ):
            raise ValueError("Binance order execution requires explicit hourly policy")
        roster(self.rules, CreditLiquidationRule, field="credit event rules")
        first = self.rules[0]
        if len({r.asset for r in self.rules}) != len(self.rules) or any(
            r.dataset_id != first.dataset_id
            or r.reservation_policy_digest != first.reservation_policy_digest
            or r.minimum_equity_per_debt != first.minimum_equity_per_debt
            or exact_quantity(float(r.lot_size)) != r.lot_size
            for r in self.rules
        ):
            raise ValueError(
                "credit event rules differ in identity, maintenance or native lots"
            )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_event_policy_v1",
            "rules": [r.payload() for r in self.rules],
            "interest_clock": "previous_observed_rate_simple_act365f",
            "ordering": "mark_expire_accrue_maintenance_then_roster_fills_recheck",
            "liquidation_priority": "largest_coverable_net_debt_then_largest_sellable_net_asset_roster_ties",
        }
        if self.binance_hourly_interest:
            payload.update(
                schema="local_credit_binance_hourly_event_policy_v1",
                interest_clock="binance_observed_hourly_simple",
                ordering="mark_periodic_interest_maintenance_explicit_borrow_after_event",
                interest_profile_digest=interest_profile_digest(),
            )
        if self.binance_order_execution:
            payload.update(
                schema="local_credit_binance_order_event_policy_v1",
                ordering="mark_periodic_interest_maintenance_ioc_fills_with_first_charge_recheck",
                order_interest="observed_full_hour_reservation_actual_first_charge_on_borrow",
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object, *, expected_digest: str) -> CreditEventPolicy:
        schema = value.get("schema") if type(value) is dict else None
        orders = (
            type(schema) is str
            and schema == "local_credit_binance_order_event_policy_v1"
        )
        hourly = orders or (
            type(schema) is str
            and schema == "local_credit_binance_hourly_event_policy_v1"
        )
        p = record(
            value,
            {"schema", "rules", "interest_clock", "ordering", "liquidation_priority"}
            | ({"interest_profile_digest"} if hourly else set())
            | ({"order_interest"} if orders else set()),
            field="credit event policy",
        )
        policy = cls(
            tuple(
                CreditLiquidationRule.from_payload(r, expected_digest=content_digest(r))
                for r in rows(p["rules"], field="credit event rules")
            ),
            binance_hourly_interest=hourly,
            binance_order_execution=orders,
        )
        require_payload(policy.payload(), value, expected_digest)
        return policy

    def validate_account(self, account: CreditOrderAccount) -> None:
        if type(account) is not CreditOrderAccount:
            raise ValueError("credit event requires native order account")
        if tuple(b.asset for b in account.credit.account.balances[1:]) != tuple(
            r.asset for r in self.rules
        ) or any(
            r.dataset_id != account.dataset_id
            or r.reservation_policy_digest != account.policy_digest
            or r.minimum_equity_per_debt * account.credit.policy.max_debt_to_equity
            >= ONE
            or not r.valid_from_index <= account.mark_index < r.valid_until_index
            for r in self.rules
        ):
            raise ValueError(
                "credit event policy differs from account roster, time or limits"
            )
        if (
            self.binance_hourly_interest
            and not self.binance_order_execution
            and (account.order_book.active_orders or account.reservations)
        ):
            raise ValueError(
                "Binance hourly mode requires explicit operations without ordinary pending orders"
            )
        for order in account.order_book.active_orders:
            if self.binance_order_execution and (
                order.intent.time_in_force is not TimeInForce.IOC
                or order.intent.submit_index != account.mark_index
                or order.intent.eligible_index != account.mark_index + 1
            ):
                raise ValueError("Binance order mode requires next-event IOC")
            lot = self.rules[order.intent.symbol_index].lot_size
            if (_remaining(order) / lot).denominator != 1 or (
                exact_quantity(order.intent.requested_quantity) / lot
            ).denominator != 1:
                raise ValueError("pending credit quantity must be native lot aligned")


@dataclass(frozen=True, slots=True)
class CreditMarketRow:
    asset: str
    mark_price: Fraction
    buy_price: Fraction
    sell_price: Fraction
    executable_quantity: Fraction
    taker_fee_rate: Fraction

    def __post_init__(self) -> None:
        symbol(self.asset)
        for price in (self.mark_price, self.buy_price, self.sell_price):
            amount(price, "credit observed price", positive=True)
        if not self.sell_price <= self.mark_price <= self.buy_price:
            raise ValueError("credit executable prices must straddle the mark")
        amount(self.executable_quantity, "credit event capacity", nonnegative=True)
        amount(self.taker_fee_rate, "credit ordinary fee rate", nonnegative=True)
        if self.taker_fee_rate > ONE:
            raise ValueError("credit ordinary fee rate exceeds one")

    def payload(self) -> dict[str, object]:
        return {
            "asset": self.asset,
            "mark_price": str(self.mark_price),
            "buy_price": str(self.buy_price),
            "sell_price": str(self.sell_price),
            "executable_quantity": str(self.executable_quantity),
            "taker_fee_rate": str(self.taker_fee_rate),
        }

    @classmethod
    def from_payload(cls, value: object) -> CreditMarketRow:
        p = record(
            value,
            {
                "asset",
                "mark_price",
                "buy_price",
                "sell_price",
                "executable_quantity",
                "taker_fee_rate",
            },
            field="credit market row",
        )
        return cls(
            symbol(p["asset"]),
            *(
                fraction(p[k], k)
                for k in (
                    "mark_price",
                    "buy_price",
                    "sell_price",
                    "executable_quantity",
                    "taker_fee_rate",
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class CreditMarketEvent:
    dataset_id: str
    policy_digest: str
    source_sha256: str
    index: int
    timestamp_ns: int
    available_at_ns: int
    rows: tuple[CreditMarketRow, ...]
    next_annual_rates: tuple[Fraction, ...]
    borrowing: CreditBorrowingObservation | None = None
    hourly_interest_rates: tuple[Fraction, ...] | None = None

    def __post_init__(self) -> None:
        for key in ("dataset_id", "policy_digest", "source_sha256"):
            _pin(getattr(self, key), key)
        revision(self.index)
        revision(self.timestamp_ns)
        revision(self.available_at_ns)
        if self.available_at_ns > self.timestamp_ns:
            raise ValueError(
                "credit event information is not available at its timestamp"
            )
        roster(self.rows, CreditMarketRow, field="credit market roster")
        if len({r.asset for r in self.rows}) != len(self.rows):
            raise ValueError("duplicate credit market asset")
        _rates(self.next_annual_rates, len(self.rows) + 1)
        if self.hourly_interest_rates is not None:
            _rates(self.hourly_interest_rates, len(self.rows) + 1)
            if any(self.next_annual_rates):
                raise ValueError("hourly interest event refuses annual rate inputs")
        if self.borrowing is not None and (
            type(self.borrowing) is not CreditBorrowingObservation
            or self.borrowing.index != self.index
            or self.borrowing.assets[1:] != tuple(row.asset for row in self.rows)
        ):
            raise ValueError(
                "credit event borrowing observation differs from index or asset roster"
            )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_market_event_v1",
            "dataset_id": self.dataset_id,
            "policy_digest": self.policy_digest,
            "source_sha256": self.source_sha256,
            "index": self.index,
            "timestamp_ns": self.timestamp_ns,
            "available_at_ns": self.available_at_ns,
            "rows": [r.payload() for r in self.rows],
            "next_annual_rates": [str(r) for r in self.next_annual_rates],
        }
        if self.borrowing is not None:
            payload["schema"] = "local_credit_dynamic_market_event_v1"
            payload["borrowing"] = self.borrowing.payload()
            payload["borrowing_digest"] = self.borrowing.digest
        if self.hourly_interest_rates is not None:
            payload.update(
                schema="local_credit_binance_dynamic_market_event_v1"
                if self.borrowing is not None
                else "local_credit_binance_market_event_v1",
                hourly_interest_rates=[
                    str(rate) for rate in self.hourly_interest_rates
                ],
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object, *, expected_digest: str) -> CreditMarketEvent:
        schema = value.get("schema") if type(value) is dict else None
        hourly = type(schema) is str and schema in (
            "local_credit_binance_market_event_v1",
            "local_credit_binance_dynamic_market_event_v1",
        )
        dynamic = type(schema) is str and schema in (
            "local_credit_dynamic_market_event_v1",
            "local_credit_binance_dynamic_market_event_v1",
        )
        p = record(
            value,
            {
                "schema",
                "dataset_id",
                "policy_digest",
                "source_sha256",
                "index",
                "timestamp_ns",
                "available_at_ns",
                "rows",
                "next_annual_rates",
            }
            | ({"borrowing", "borrowing_digest"} if dynamic else set())
            | ({"hourly_interest_rates"} if hourly else set()),
            field="credit market event",
        )
        event = cls(
            p["dataset_id"],
            p["policy_digest"],
            p["source_sha256"],
            revision(p["index"]),
            revision(p["timestamp_ns"]),
            revision(p["available_at_ns"]),
            tuple(
                CreditMarketRow.from_payload(r)
                for r in rows(p["rows"], field="credit market rows")
            ),
            tuple(
                fraction(r, "next rate")
                for r in rows(p["next_annual_rates"], field="credit rates")
            ),
            CreditBorrowingObservation.from_payload(
                p["borrowing"], expected_digest=p["borrowing_digest"]
            )
            if dynamic
            else None,
            tuple(
                fraction(r, "hourly rate")
                for r in rows(p["hourly_interest_rates"], field="hourly rates")
            )
            if hourly
            else None,
        )
        require_payload(event.payload(), value, expected_digest)
        return event


@dataclass(frozen=True, slots=True)
class CreditEventState:
    """An observed account, clock anchor and rates already known for the next interval."""

    account: CreditOrderAccount
    policy: CreditEventPolicy
    timestamp_ns: int
    annual_rates: tuple[Fraction, ...]
    hourly_interest_rates: tuple[Fraction, ...] | None = None

    def __post_init__(self) -> None:
        if type(self.policy) is not CreditEventPolicy:
            raise ValueError("credit event state requires native policy")
        self.policy.validate_account(self.account)
        revision(self.timestamp_ns)
        _rates(self.annual_rates, len(self.account.credit.account.balances))
        if self.policy.binance_hourly_interest != (
            self.hourly_interest_rates is not None
        ):
            raise ValueError("credit state hourly interest mode differs from policy")
        if self.hourly_interest_rates is not None:
            _rates(
                self.hourly_interest_rates, len(self.account.credit.account.balances)
            )
            if any(self.annual_rates):
                raise ValueError("hourly interest state refuses annual rates")
            assets = tuple(b.asset for b in self.account.credit.account.balances)
            if self.timestamp_ns % HOUR_NS:
                if self.account.accrued_assets:
                    raise ValueError(
                        "hourly interest cannot be posted at non-hourly row"
                    )
            elif self.account.accrued_assets != assets and (
                self.account.accrued_assets
                or any(b.principal for b in self.account.credit.account.balances)
            ):
                raise ValueError(
                    "hourly state requires completed current periodic interest"
                )

    @classmethod
    def open(
        cls,
        account: CreditOrderAccount,
        *,
        policy: CreditEventPolicy,
        expected_policy_digest: str,
        timestamp_ns: int,
        annual_rates: tuple[Fraction, ...],
        hourly_interest_rates: tuple[Fraction, ...] | None = None,
    ) -> CreditEventState:
        _pin(expected_policy_digest, "credit event policy")
        if (
            type(policy) is not CreditEventPolicy
            or policy.digest != expected_policy_digest
        ):
            raise ValueError("credit event policy digest mismatch")
        return cls(account, policy, timestamp_ns, annual_rates, hourly_interest_rates)

    def hourly_clock_features(self) -> tuple[Fraction, int]:
        if self.hourly_interest_rates is None:
            raise ValueError("hourly clock features require observed hourly rates")
        return Fraction(3600 - self.timestamp_ns // SECOND_NS % 3600), int(
            self.timestamp_ns >= PRORATED_FROM_NS
        )

    def reserve(
        self,
        intent: OrderIntent,
        *,
        price_bound: Fraction,
        fee_rate_ceiling: Fraction,
        auto_borrow: bool = False,
        auto_repay: bool = False,
    ) -> CreditEventState:
        if (
            self.policy.binance_hourly_interest
            and not self.policy.binance_order_execution
        ):
            raise ValueError("Binance hourly mode refuses ordinary orders")
        self.account._validate_intent(intent)
        fill_interest = None
        if self.policy.binance_order_execution:
            if (
                intent.time_in_force is not TimeInForce.IOC
                or intent.eligible_index != self.account.mark_index + 1
            ):
                raise ValueError("Binance order mode requires next-event IOC")
            assert self.hourly_interest_rates is not None
            fill_interest = BinanceFillInterest(
                self.timestamp_ns, self.hourly_interest_rates
            )
        if (
            exact_quantity(intent.requested_quantity)
            / self.policy.rules[intent.symbol_index].lot_size
        ).denominator != 1:
            raise ValueError("credit order quantity must be native lot aligned")
        return replace(
            self,
            account=self.account.reserve(
                intent,
                price_bound=price_bound,
                fee_rate_ceiling=fee_rate_ceiling,
                auto_borrow=auto_borrow,
                auto_repay=auto_repay,
                fill_interest=fill_interest,
            ),
        )

    def cancel(self, order_id: str) -> CreditEventState:
        return replace(
            self,
            account=self.account.cancel(
                order_id, processing_index=self.account.mark_index
            ),
        )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_event_state_v1",
            "account": self.account.payload(),
            "account_digest": self.account.digest,
            "policy_digest": self.policy.digest,
            "timestamp_ns": self.timestamp_ns,
            "annual_rates": [str(r) for r in self.annual_rates],
        }
        if self.hourly_interest_rates is not None:
            payload.update(
                schema="local_credit_binance_event_state_v1",
                hourly_interest_rates=[
                    str(rate) for rate in self.hourly_interest_rates
                ],
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        expected_digest: str,
        policy: CreditEventPolicy,
        expected_policy_digest: str,
    ) -> CreditEventState:
        if type(policy) is not CreditEventPolicy:
            raise ValueError("credit event state requires native policy")
        p = record(
            value,
            {
                "schema",
                "account",
                "account_digest",
                "policy_digest",
                "timestamp_ns",
                "annual_rates",
            }
            | ({"hourly_interest_rates"} if policy.binance_hourly_interest else set()),
            field="credit event state",
        )
        if (
            type(policy) is not CreditEventPolicy
            or policy.digest != expected_policy_digest
            or p["policy_digest"] != expected_policy_digest
        ):
            raise ValueError("credit event state policy digest mismatch")
        account = CreditOrderAccount.from_payload(
            p["account"],
            expected_digest=p["account_digest"],
            expected_policy_digest=policy.rules[0].reservation_policy_digest,
        )
        state = cls.open(
            account,
            policy=policy,
            expected_policy_digest=expected_policy_digest,
            timestamp_ns=revision(p["timestamp_ns"]),
            annual_rates=tuple(
                fraction(r, "observed annual rate")
                for r in rows(p["annual_rates"], field="credit rates")
            ),
            hourly_interest_rates=tuple(
                fraction(r, "hourly rate")
                for r in rows(p["hourly_interest_rates"], field="hourly rates")
            )
            if policy.binance_hourly_interest
            else None,
        )
        require_payload(state.payload(), value, expected_digest)
        return state


@dataclass(frozen=True, slots=True)
class CreditFractionalClose:
    asset: str
    quantity: Fraction
    price: Fraction
    fee_quote: Fraction
    before_digest: str
    after_digest: str
    net_equity_delta_quote: Fraction

    def payload(self) -> dict[str, object]:
        return {
            "asset": self.asset,
            "quantity": str(self.quantity),
            "price": str(self.price),
            "fee_quote": str(self.fee_quote),
            "before_digest": self.before_digest,
            "after_digest": self.after_digest,
            "net_equity_delta_quote": str(self.net_equity_delta_quote),
        }


def _fractional_terminal_close(
    state: CreditOrderAccount,
    policy: CreditEventPolicy,
    event: CreditMarketEvent,
    capacity: list[Fraction],
    fee_ceiling: Fraction,
) -> tuple[CreditOrderAccount, tuple[CreditFractionalClose, ...]]:
    """Local exact sublot conversion, after ordinary fills and maintenance.

    No new orders, credit, capacity, or assumed price improvement. Close only
    a complete remaining sublot net position, at the observed side quote.
    Sell owned residuals before covering residual debt. Failed candidates
    leave native balances and the row capacity unchanged.
    """
    if state.order_book.active_orders or state.reservations:
        raise ValueError("fractional terminal settlement requires no pending orders")
    if state.liquidation_attempted or not _healthy(
        state.credit.account, policy.rules[0]
    ):
        return state, ()
    fills = []
    for selling in (True, False):
        for i, (row, rule) in enumerate(zip(event.rows, policy.rules, strict=True)):
            ledger = state.credit.account
            balance = ledger.balances[i + 1]
            q = amount(balance.debt - balance.free, "fractional close quantity")
            if (
                not q
                or (q < ZERO) != selling
                or abs(q) >= rule.lot_size
                or abs(q) > capacity[i]
                or row.taker_fee_rate > fee_ceiling
            ):
                continue
            price = row.sell_price if selling else row.buy_price
            fee = amount(
                abs(q) * price * row.taker_fee_rate,
                "fractional close fee",
                nonnegative=True,
            )
            try:
                credit = state.credit.trade(
                    row.asset, q, price, fee, auto_borrow=False, auto_repay=True
                )
            except CreditAdmissionError:
                continue
            if not _healthy(credit.account, policy.rules[0]):
                continue
            after = replace(state, credit=credit)
            target = credit.account.balance(row.asset)
            delta = amount(
                credit.account.equity_quote - ledger.equity_quote,
                "fractional close equity delta",
            )
            if (
                target.free != target.debt
                or any(
                    b.principal > a.principal
                    for a, b in zip(
                        ledger.balances, credit.account.balances, strict=True
                    )
                )
                or credit.account.fees_quote - ledger.fees_quote != fee
                or delta != q * (row.mark_price - price) - fee
            ):
                raise ValueError("fractional terminal settlement does not reconcile")
            fills.append(
                CreditFractionalClose(
                    row.asset, q, price, fee, state.digest, after.digest, delta
                )
            )
            capacity[i] = amount(
                capacity[i] - abs(q),
                "remaining fractional close capacity",
                nonnegative=True,
            )
            state = after
    return state, tuple(fills)


@dataclass(frozen=True, slots=True)
class CreditEventResult:
    before_digest: str
    event_digest: str
    elapsed_years: Fraction
    interest_units: tuple[Fraction, ...]
    expired_order_ids: tuple[str, ...]
    fills: tuple[CreditCapacityFillResult, ...]
    liquidation: CreditLiquidationResult | None
    remaining_capacity: tuple[Fraction, ...]
    net_equity_delta_quote: Fraction
    after: CreditEventState
    fill_limits: CreditFillLimits | None = None
    terminal_fractional_fee_ceiling: Fraction | None = None
    fractional_fills: tuple[CreditFractionalClose, ...] = ()

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_event_receipt_v1"
            if self.fill_limits is None
            else "local_credit_event_risk_receipt_v1",
            "before_digest": self.before_digest,
            "event_digest": self.event_digest,
            "after_digest": self.after.digest,
            "elapsed_years": str(self.elapsed_years),
            "interest_units": [str(q) for q in self.interest_units],
            "expired_order_ids": list(self.expired_order_ids),
            "fills": [r.payload() for r in self.fills],
            "liquidation": None
            if self.liquidation is None
            else self.liquidation.payload(),
            "remaining_capacity": [str(q) for q in self.remaining_capacity],
            "net_equity_delta_quote": str(self.net_equity_delta_quote),
        }
        if self.fill_limits is not None:
            payload["fill_limits"] = self.fill_limits.payload()
        if self.after.policy.binance_hourly_interest:
            payload.update(
                schema="local_credit_binance_hourly_event_receipt_v1",
                interest_profile_digest=interest_profile_digest(),
                interest_charge_kind="PERIODIC"
                if self.after.timestamp_ns % HOUR_NS == 0
                else "NONE",
            )
        if self.after.policy.binance_order_execution:
            payload["schema"] = "local_credit_binance_order_event_receipt_v1"
        if self.terminal_fractional_fee_ceiling is not None:
            payload["schema"] = (
                str(payload["schema"]).removesuffix("_v1") + "_fractional_terminal_v1"
            )
            payload["fractional_terminal_settlement"] = {
                "model": "local_observed_sublot_conversion_v1",
                "fee_rate_ceiling": str(self.terminal_fractional_fee_ceiling),
                "fills": [fill.payload() for fill in self.fractional_fills],
            }
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _liquidation_leg(
    account: CreditOrderAccount,
    policy: CreditEventPolicy,
    market: tuple[CreditMarketRow, ...],
    capacity: list[Fraction],
) -> tuple[int, CreditLiquidationSide]:
    """Rank executable net debt covers, then net collateral sales; stable roster ties.

    Account liquidation itself owns the same-asset sweep and actual fill. The
    projected free/debt after the sweep is used only to choose an executable leg.
    """
    balances = account.credit.account.balances
    quote = balances[0]
    cash = max(ZERO, quote.free - quote.debt)
    covers: list[tuple[Fraction, int]] = []
    sales: list[tuple[Fraction, int]] = []
    for i, (b, rule, row, available) in enumerate(
        zip(balances[1:], policy.rules, market, capacity, strict=True)
    ):
        net_debt = max(ZERO, b.debt - b.free)
        net_free = max(ZERO, b.free - b.debt)
        fee = rule.execution_fee_rate + rule.liquidation_fee_rate
        affordable = cash / (row.buy_price * (ONE + fee))
        if min(net_debt, available, affordable) >= rule.lot_size:
            covers.append((net_debt * row.mark_price, i))
        if min(net_free, available) >= rule.lot_size:
            sales.append((net_free * row.mark_price, i))
    if covers:
        return max(covers, key=lambda v: (v[0], -v[1]))[1], "buy_to_cover"
    if sales:
        return max(sales, key=lambda v: (v[0], -v[1]))[1], "sell_collateral"
    # No executable leg: still let the canonical transition cancel reservations
    # and sweep same-asset funds, with zero capacity, rather than invent a fill.
    return 0, "buy_to_cover"


def advance_credit_event(
    before: CreditEventState,
    event: CreditMarketEvent,
    *,
    expected_event_digest: str,
    fill_limits: CreditFillLimits | None = None,
    terminal_fractional_fee_ceiling: Fraction | None = None,
) -> CreditEventResult:
    """One pure observed transition, with interest and maintenance before orders."""
    if fill_limits is not None and type(fill_limits) is not CreditFillLimits:
        raise ValueError("credit fill risk limits must be native")
    _pin(expected_event_digest, "credit market event")
    if type(before) is not CreditEventState or type(event) is not CreditMarketEvent:
        raise ValueError("credit event requires native state and observation")
    if (
        event.digest != expected_event_digest
        or event.dataset_id != before.account.dataset_id
        or event.policy_digest != before.policy.digest
        or event.index != before.account.mark_index + 1
        or event.timestamp_ns <= before.timestamp_ns
        or tuple(r.asset for r in event.rows)
        != tuple(r.asset for r in before.policy.rules)
    ):
        raise ValueError("credit event identity, clock or ordered roster differs")
    if terminal_fractional_fee_ceiling is not None:
        amount(
            terminal_fractional_fee_ceiling,
            "fractional terminal fee ceiling",
            nonnegative=True,
        )
        if (
            terminal_fractional_fee_ceiling > ONE
            or any(r.auto_borrow for r in before.account.reservations)
            or (
                fill_limits is not None
                and (fill_limits.max_gross or fill_limits.max_abs_weight)
            )
        ):
            raise ValueError(
                "fractional terminal settlement requires debt-free order financing and zero target risk ceilings"
            )
    if any(
        not r.valid_from_index <= event.index < r.valid_until_index
        for r in before.policy.rules
    ):
        raise ValueError("credit event falls outside pinned rule validity")
    hourly = before.policy.binance_hourly_interest
    if hourly != (event.hourly_interest_rates is not None):
        raise ValueError("credit event hourly interest mode differs from policy")
    if hourly and not before.policy.binance_order_execution and fill_limits is not None:
        raise ValueError("Binance hourly mode refuses ordinary fill risk path")
    charges: list[Fraction] = []
    if event.hourly_interest_rates is not None:
        charges = list(
            periodic_charges(
                tuple(b.principal for b in before.account.credit.account.balances),
                event.hourly_interest_rates,
                before.timestamp_ns,
                event.timestamp_ns,
            )
        )
    elapsed = amount(
        Fraction(event.timestamp_ns - before.timestamp_ns, _YEAR_NS),
        "credit elapsed ACT/365F",
        positive=True,
    )
    state = before.account.mark(
        tuple(r.mark_price for r in event.rows),
        processing_index=event.index,
        borrowing=event.borrowing,
    )
    active = {o.order_id for o in state.order_book.active_orders}
    expired = tuple(
        o.order_id
        for o in before.account.order_book.active_orders
        if o.order_id not in active
    )
    if hourly:
        if event.timestamp_ns % HOUR_NS == 0:
            for b, charge in zip(state.credit.account.balances, charges, strict=True):
                state = state._post_periodic_interest(
                    b.asset, charge, processing_index=event.index
                )
    else:
        for b, rate in zip(
            state.credit.account.balances, before.annual_rates, strict=True
        ):
            charges.append(
                amount(
                    b.principal * rate * elapsed,
                    "elapsed credit interest",
                    nonnegative=True,
                )
            )
            state = state.accrue(b.asset, rate, elapsed, processing_index=event.index)
    fill_interest = None
    if before.policy.binance_order_execution:
        assert event.hourly_interest_rates is not None
        fill_interest = BinanceFillInterest(
            event.timestamp_ns, event.hourly_interest_rates
        )
    capacity = [r.executable_quantity for r in event.rows]
    fills = []
    threshold = before.policy.rules[0]
    # Maintenance takes precedence over voluntary fills, even if an earlier
    # order would have happened to reduce debt. No look-ahead into new decisions.
    for i, (row, rule) in enumerate(zip(event.rows, before.policy.rules, strict=True)):
        if not _healthy(state.credit.account, threshold):
            break
        active_orders = state.order_book.active_for_symbol(i)
        if not active_orders:
            continue
        order = active_orders[0]
        if order.intent.eligible_index > event.index:
            continue
        fill = state.fill_available(
            order.order_id,
            price=row.buy_price if _remaining(order) > ZERO else row.sell_price,
            fee_rate=row.taker_fee_rate,
            lot_size=rule.lot_size,
            max_executable_quantity=capacity[i],
            processing_index=event.index,
            fill_limits=fill_limits,
            fill_interest=fill_interest,
        )
        fills.append(fill)
        capacity[i] -= abs(fill.filled_quantity)
        state = fill.after
    liquidation = None
    if not _healthy(state.credit.account, threshold):
        i, side = _liquidation_leg(state, before.policy, event.rows, capacity)
        row, rule = event.rows[i], before.policy.rules[i]
        liquidation = liquidate_credit(
            state,
            rule,
            expected_rule_digest=rule.digest,
            side=side,
            price=row.buy_price if side == "buy_to_cover" else row.sell_price,
            max_executable_quantity=capacity[i],
            processing_index=event.index,
        )
        capacity[i] -= abs(liquidation.filled_quantity)
        state = liquidation.after
    fractional_fills: tuple[CreditFractionalClose, ...] = ()
    if terminal_fractional_fee_ceiling is not None:
        state, fractional_fills = _fractional_terminal_close(
            state, before.policy, event, capacity, terminal_fractional_fee_ceiling
        )
    after = CreditEventState(
        state,
        before.policy,
        event.timestamp_ns,
        event.next_annual_rates,
        event.hourly_interest_rates,
    )
    delta = amount(
        state.credit.account.equity_quote - before.account.credit.account.equity_quote,
        "credit event equity delta",
    )
    return CreditEventResult(
        before.digest,
        event.digest,
        elapsed,
        tuple(charges),
        expired,
        tuple(fills),
        liquidation,
        tuple(capacity),
        delta,
        after,
        fill_limits,
        terminal_fractional_fee_ceiling,
        fractional_fills,
    )


def verify_credit_event(
    before: CreditEventState,
    event: CreditMarketEvent,
    value: object,
    *,
    expected_event_digest: str,
    expected_digest: str,
    fill_limits: CreditFillLimits | None = None,
    terminal_fractional_fee_ceiling: Fraction | None = None,
) -> CreditEventResult:
    result = advance_credit_event(
        before,
        event,
        expected_event_digest=expected_event_digest,
        fill_limits=fill_limits,
        terminal_fractional_fee_ceiling=terminal_fractional_fee_ceiling,
    )
    require_payload(result.payload(), value, expected_digest)
    return result


@dataclass(frozen=True, slots=True)
class BinanceCreditBorrowReceipt:
    before_digest: str
    event_digest: str
    asset: str
    principal_units: Fraction
    charge_units: Fraction
    after: CreditEventState

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_binance_on_borrow_receipt_v1",
            "interest_profile_digest": interest_profile_digest(),
            "before_digest": self.before_digest,
            "event_digest": self.event_digest,
            "asset": self.asset,
            "principal_units": str(self.principal_units),
            "charge_units": str(self.charge_units),
            "after_digest": self.after.digest,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def borrow_binance_credit(
    before: CreditEventState,
    event: CreditMarketEvent,
    asset: str,
    units: Fraction,
    *,
    expected_event_digest: str,
) -> BinanceCreditBorrowReceipt:
    """Explicit observed borrow and first interest, with actual charged admission."""
    _pin(expected_event_digest, "Binance borrowing observation")
    symbol(asset)
    amount(units, "borrowed principal", positive=True)
    if (
        type(before) is not CreditEventState
        or type(event) is not CreditMarketEvent
        or not before.policy.binance_hourly_interest
    ):
        raise ValueError("explicit borrow requires Binance hourly credit mode")
    rates = event.hourly_interest_rates
    native = before.account
    if native.order_book.active_orders or native.reservations:
        raise ValueError("Binance explicit borrow refuses pending orders")
    a = native.credit.account
    if (
        rates is None
        or before.hourly_interest_rates != rates
        or event.digest != expected_event_digest
        or event.policy_digest != before.policy.digest
        or event.dataset_id != native.dataset_id
        or event.index != native.mark_index
        or event.timestamp_ns != before.timestamp_ns
        or event.borrowing != native.credit.borrowing
        or tuple((row.asset, row.mark_price) for row in event.rows)
        != tuple((b.asset, b.mark_price_quote) for b in a.balances[1:])
    ):
        raise ValueError(
            "Binance borrow requires pinned current observation and hourly rates"
        )
    if not _healthy(a, before.policy.rules[0]):
        raise CreditAdmissionError("maintenance breach refuses Binance borrowing")
    charge = first_interest_charge(units, rates[a._index(asset)], event.timestamp_ns)
    borrowed = native.borrow(asset, units)
    charged = borrowed.credit.account._post_interest_charge(asset, charge)
    # Admit the actual fee-inclusive liability against the original account;
    # passing principal-only admission is not enough.
    credit = native.credit._admit(charged, borrowed=True)
    if not _healthy(charged, before.policy.rules[0]):
        raise CreditAdmissionError("initial interest charge leaves maintenance breach")
    accrued = native.accrued_assets
    if event.timestamp_ns % HOUR_NS == 0:
        # Pristine flat openings at a boundary have no prior principal to
        # settle; mark the zero-charge roster before starting the new loan.
        accrued = tuple(b.asset for b in a.balances)
    after = replace(
        before, account=replace(borrowed, credit=credit, accrued_assets=accrued)
    )
    b, c = a.balance(asset), charged.balance(asset)
    if (
        c.free != b.free + units
        or c.principal != b.principal + units
        or c.interest != b.interest + charge
        or charged.equity_quote != a.equity_quote - charge * b.mark_price_quote
        or charged.fees_quote != a.fees_quote
    ):
        raise ValueError("Binance first interest does not reconcile")
    return BinanceCreditBorrowReceipt(
        before.digest, event.digest, asset, units, charge, after
    )


def verify_binance_credit_borrow(
    before: CreditEventState,
    event: CreditMarketEvent,
    payload: object,
    *,
    expected_event_digest: str,
    expected_digest: str,
) -> BinanceCreditBorrowReceipt:
    p = record(
        payload,
        {
            "schema",
            "interest_profile_digest",
            "before_digest",
            "event_digest",
            "asset",
            "principal_units",
            "charge_units",
            "after_digest",
        },
        field="Binance borrow receipt",
    )
    result = borrow_binance_credit(
        before,
        event,
        symbol(p["asset"]),
        fraction(p["principal_units"], "borrowed principal"),
        expected_event_digest=expected_event_digest,
    )
    require_payload(result.payload(), payload, expected_digest)
    return result
