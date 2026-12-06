"""Persistent exact credit commitments over the single cash-credit ledger.

Reservations earmark existing units and prospective borrowing capacity without
borrowing or assuming future sale/repayment proceeds. Explicit fills alone
change the monetary ledger. This conservative model is not venue admission.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal, cast

from trade_rl._validation import require_sha256
from trade_rl.artifacts.canonical import to_json_value
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import (
    OrderBookState,
    OrderIntent,
    OrderStatus,
    OrderType,
    PendingOrder,
    TimeInForce,
)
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
)
from trade_rl.simulation.product_accounts.binance_interest import (
    INTEREST_QUANTUM,
    BinanceFillInterest,
    rounded_interest,
)
from trade_rl.simulation.product_accounts.credit_borrowing import (
    CreditBorrowingObservation,
)
from trade_rl.simulation.product_accounts.credit_margin import (
    CreditAdmissionError,
    CreditMarginAccount,
)
from trade_rl.simulation.quantities import exact_quantity

_SCHEMA = "local_cash_credit_order_account_v1"
_MAX_HISTORY = 100_000
_MAX_SEARCH_LOTS = 1024


def _remaining(order: PendingOrder) -> Fraction:
    return amount(
        exact_quantity(order.intent.requested_quantity)
        - fraction(order.exact_cumulative_filled_quantity, "filled quantity"),
        "credit order remainder",
    )


@dataclass(frozen=True, slots=True)
class CreditReservation:
    order_id: str
    price_bound: Fraction  # upper buy price, lower sell price
    fee_rate_ceiling: Fraction
    auto_borrow: bool
    auto_repay: bool

    def __post_init__(self) -> None:
        if type(self.order_id) is not str:
            raise ValueError("credit reservation identity must be native")
        require_sha256(self.order_id, field="credit reservation order ID")
        amount(self.price_bound, "credit reservation price", positive=True)
        amount(self.fee_rate_ceiling, "credit reservation fee", nonnegative=True)
        if self.fee_rate_ceiling > ONE:
            raise ValueError("credit reservation fee rate exceeds one")
        if type(self.auto_borrow) is not bool or type(self.auto_repay) is not bool:
            raise ValueError("credit reservation financing flags must be native bool")

    def payload(self) -> dict[str, object]:
        return {
            "order_id": self.order_id,
            "price_bound": str(self.price_bound),
            "fee_rate_ceiling": str(self.fee_rate_ceiling),
            "auto_borrow": self.auto_borrow,
            "auto_repay": self.auto_repay,
        }

    @classmethod
    def from_payload(cls, value: object) -> CreditReservation:
        p = record(
            value,
            {
                "order_id",
                "price_bound",
                "fee_rate_ceiling",
                "auto_borrow",
                "auto_repay",
            },
            field="credit reservation",
        )
        return cls(
            p["order_id"],
            fraction(p["price_bound"], "price bound"),
            fraction(p["fee_rate_ceiling"], "fee ceiling"),
            p["auto_borrow"],
            p["auto_repay"],
        )


@dataclass(frozen=True, slots=True)
class CreditReservationSnapshot:
    required_units: tuple[Fraction, ...]
    cash_only_units: tuple[Fraction, ...]
    prospective_borrow_units: tuple[Fraction, ...]
    projected_debt_units: tuple[Fraction, ...]
    worst_equity_quote: Fraction
    projected_liability_quote: Fraction
    can_admit: bool


@dataclass(frozen=True, slots=True)
class CreditFillLimits:
    """Decision-bound exact ceilings for non-reducing ordinary credit fills."""

    max_gross: Fraction
    max_abs_weight: Fraction

    def __post_init__(self) -> None:
        amount(self.max_gross, "credit fill gross ceiling", nonnegative=True)
        amount(self.max_abs_weight, "credit fill symbol ceiling", nonnegative=True)
        if not self.max_abs_weight <= self.max_gross <= 10:
            raise ValueError("invalid credit fill risk limits")

    def payload(self) -> dict[str, str]:
        return {
            "max_gross": str(self.max_gross),
            "max_abs_weight": str(self.max_abs_weight),
        }

    def require(
        self, before: CreditOrderAccount, after: CreditOrderAccount, symbol_index: int
    ) -> None:
        old = before.credit.account.balances[symbol_index + 1]
        new = after.credit.account.balances[symbol_index + 1]
        previous, current = old.free - old.debt, new.free - new.debt
        # Drift may leave the account outside the decision envelope.
        # A true same-side reduction remains possible; a reversal is not one.
        if abs(current) < abs(previous) and previous * current >= ZERO:
            return
        ledger = after.credit.account
        equity = ledger.equity_quote
        notionals = tuple(abs(b.net_value_quote) for b in ledger.balances[1:])
        if (
            equity <= ZERO
            or sum(notionals, ZERO) > equity * self.max_gross
            or any(n > equity * self.max_abs_weight for n in notionals)
        ):
            raise CreditAdmissionError(
                "actual credit fill exceeds hard exposure risk limits"
            )


@dataclass(frozen=True, slots=True)
class CreditCapacityFillResult:
    before_digest: str
    order_id: str
    processing_index: int
    price: Fraction
    fee_rate: Fraction
    lot_size: Fraction
    max_executable_quantity: Fraction
    filled_quantity: Fraction
    fee_quote: Fraction
    outcome: Literal["filled", "no_capacity", "unaffordable"]
    after: CreditOrderAccount
    fill_limits: CreditFillLimits | None = None
    fill_interest: BinanceFillInterest | None = None
    borrowed_units: tuple[Fraction, ...] = ()
    on_borrow_interest_units: tuple[Fraction, ...] = ()

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_capacity_fill_v1"
            if self.fill_limits is None
            else "local_credit_capacity_risk_fill_v1",
            "before_digest": self.before_digest,
            "after_digest": self.after.digest,
            "order_id": self.order_id,
            "processing_index": self.processing_index,
            "price": str(self.price),
            "fee_rate": str(self.fee_rate),
            "lot_size": str(self.lot_size),
            "max_executable_quantity": str(self.max_executable_quantity),
            "filled_quantity": str(self.filled_quantity),
            "fee_quote": str(self.fee_quote),
            "outcome": self.outcome,
        }
        if self.fill_limits is not None:
            payload["fill_limits"] = self.fill_limits.payload()
        if self.fill_interest is not None:
            payload.update(
                schema="local_credit_binance_capacity_risk_fill_v1"
                if self.fill_limits is not None
                else "local_credit_binance_capacity_fill_v1",
                fill_interest=self.fill_interest.payload(),
                borrowed_units=[str(q) for q in self.borrowed_units],
                on_borrow_interest_units=[
                    str(q) for q in self.on_borrow_interest_units
                ],
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class CreditOrderAccount:
    credit: CreditMarginAccount
    dataset_id: str
    mark_index: int
    order_book: OrderBookState
    reservations: tuple[CreditReservation, ...]
    accrued_assets: tuple[str, ...] = ()
    liquidation_attempted: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.credit) is not CreditMarginAccount
            or type(self.order_book) is not OrderBookState
        ):
            raise ValueError(
                "credit order account requires native ledger and order book"
            )
        if type(self.dataset_id) is not str or self.dataset_id == "0" * 64:
            raise ValueError("credit order account requires a native dataset ID")
        require_sha256(self.dataset_id, field="credit order dataset ID")
        revision(self.mark_index)
        if (
            self.credit.borrowing is not None
            and self.credit.borrowing.index != self.mark_index
        ):
            raise ValueError("credit borrowing observation differs from current mark")
        roster(
            self.reservations,
            CreditReservation,
            field="credit reservations",
            empty=True,
        )
        active = self.order_book.active_orders
        if type(self.liquidation_attempted) is not bool or (
            self.liquidation_attempted and active
        ):
            raise ValueError("invalid credit liquidation event state")
        if (
            type(active) is not tuple
            or any(type(o) is not PendingOrder for o in active)
            or len(active) != len(self.reservations)
            or tuple(o.order_id for o in active)
            != tuple(r.order_id for r in self.reservations)
            or len({o.intent.symbol_index for o in active}) != len(active)
            or len(self.order_book.terminal_orders) > _MAX_HISTORY
        ):
            raise ValueError("credit active order/reservation roster differs")
        if (
            type(self.accrued_assets) is not tuple
            or any(type(a) is not str for a in self.accrued_assets)
            or len(set(self.accrued_assets)) != len(self.accrued_assets)
            or not set(self.accrued_assets)
            <= {b.asset for b in self.credit.account.balances}
        ):
            raise ValueError("invalid accrued credit asset roster")
        for o, r in zip(active, self.reservations, strict=True):
            self._validate_intent(o.intent)
            self._validate_active(o, r)
        _ = self.snapshot

    @classmethod
    def open(
        cls, credit: CreditMarginAccount, *, dataset_id: str, mark_index: int = 0
    ) -> CreditOrderAccount:
        return cls(credit, dataset_id, mark_index, OrderBookState.empty(), ())

    @property
    def policy_digest(self) -> str:
        return content_digest(
            {
                "schema": "local_cash_credit_reservation_policy_v1",
                "credit_policy_digest": self.credit.policy.digest,
                "reservation": "aggregate_debits_no_unfilled_receipts_or_repayment_credit",
                "clock": "current_observed_mark_next_eligible_market_gtc_ioc",
                "fill": "explicit_exact_decimal_quantity_price_bound_fee_ceiling",
                "capacity": "largest_admitted_whole_lot_descending_max_1024",
                "liquidation": "one_attempt_per_mark_caller_pinned_maintenance_rule",
            }
        )

    def _validate_intent(self, intent: OrderIntent) -> None:
        if (
            type(intent) is not OrderIntent
            or type(intent.time_in_force) is not TimeInForce
            or type(intent.symbol_index) is not int
            or any(
                type(getattr(intent, field)) is not str
                for field in (
                    "order_id",
                    "dataset_id",
                    "target_identity",
                    "execution_policy_digest",
                )
            )
            or any(
                type(getattr(intent, field)) is not float
                for field in (
                    "requested_quantity",
                    "submission_reference_price",
                    "decision_equity",
                )
            )
            or intent != OrderIntent.from_mapping(intent.canonical_payload())
            or intent.dataset_id != self.dataset_id
            or intent.execution_policy_digest != self.policy_digest
            or not 0 <= intent.symbol_index < len(self.credit.account.balances) - 1
            or intent.order_type is not OrderType.MARKET
            or intent.time_in_force not in (TimeInForce.GTC, TimeInForce.IOC)
            or intent.reduce_only
            or intent.replaced_order_id is not None
            or intent.eligible_index <= intent.submit_index
        ):
            raise ValueError("unsupported or unbound credit order intent")
        revision(intent.submit_index)
        revision(intent.eligible_index)
        if intent.expiry_index is not None:
            revision(intent.expiry_index)

    def _validate_active(self, o: PendingOrder, r: CreditReservation) -> None:
        requested = exact_quantity(o.intent.requested_quantity)
        remaining = _remaining(o)
        partial = o.status is OrderStatus.PARTIALLY_FILLED
        if (
            o.status not in (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED)
            or not remaining
            or requested * remaining <= 0
            or abs(remaining) > abs(requested)
            or partial != (requested != remaining)
            or partial != bool(o.cumulative_filled_notional)
            or o.trigger_index is not None
            or (not partial and o.last_processed_index is not None)
            or (
                partial
                and (
                    type(o.last_processed_index) is not int
                    or not o.intent.eligible_index
                    <= o.last_processed_index
                    <= self.mark_index
                )
            )
            or o.intent.submit_index > self.mark_index
            or (
                o.intent.expiry_index is not None
                and o.intent.expiry_index < self.mark_index
            )
            or (
                o.intent.time_in_force is TimeInForce.IOC
                and (partial or self.mark_index > o.intent.eligible_index)
            )
        ):
            raise ValueError("invalid active credit order state or clock")
        reference = exact_quantity(o.intent.submission_reference_price)
        if (requested > 0 and r.price_bound < reference) or (
            requested < 0 and r.price_bound > reference
        ):
            raise ValueError("credit price bound inconsistent with decision reference")

    @property
    def snapshot(self) -> CreditReservationSnapshot:
        return self._snapshot()

    def _snapshot(
        self, fill_interest: BinanceFillInterest | None = None
    ) -> CreditReservationSnapshot:
        balances = self.credit.account.balances
        if fill_interest is not None and (
            type(fill_interest) is not BinanceFillInterest
            or len(fill_interest.hourly_rates) != len(balances)
        ):
            raise ValueError("credit reservation interest roster differs")
        borrow_counts = [0 for _ in balances]
        required = [ZERO for _ in balances]
        cash_only = [ZERO for _ in balances]
        loss = ZERO
        for order, reservation in zip(
            self.order_book.active_orders, self.reservations, strict=True
        ):
            index = order.intent.symbol_index + 1
            q = _remaining(order)
            mark = balances[index].mark_price_quote
            price, rate = reservation.price_bound, reservation.fee_rate_ceiling
            if q > 0:
                debit = q * price * (ONE + rate)
                debit_index = 0
                worst_loss = debit - q * mark
            else:
                debit = -q
                debit_index = index
                worst_loss = -q * (mark - price * (ONE - rate))
            required[debit_index] = amount(
                required[debit_index] + debit, "reserved asset units"
            )
            if not reservation.auto_borrow or not self.credit.borrowing_allowed(
                balances[index].asset, q
            ):
                cash_only[debit_index] = amount(
                    cash_only[debit_index] + debit, "cash-only reserve"
                )
            else:
                borrow_counts[debit_index] += 1
            # Never count an anticipated positive execution gain or repayment.
            loss = amount(loss + max(ZERO, worst_loss), "reserved equity loss")
        prospective = tuple(
            amount(max(ZERO, units - balance.free), "prospective borrowing")
            for units, balance in zip(required, balances, strict=True)
        )
        # A full hour at the current observed rate bounds any individual
        # prorated charge at that rate. Multiple independently rounded
        # fills may add up to count-1 quanta beyond one aggregate ceiling.
        # Future rate changes are NOT predicted; actual fills re-admit.
        charges = (ZERO,) * len(balances)
        if fill_interest is not None:
            charges = tuple(
                rounded_interest(extra, rate) + max(0, count - 1) * INTEREST_QUANTUM
                if extra and rate
                else ZERO
                for extra, rate, count in zip(
                    prospective, fill_interest.hourly_rates, borrow_counts, strict=True
                )
            )
            loss = amount(
                loss
                + sum(
                    (
                        charge * b.mark_price_quote
                        for charge, b in zip(charges, balances, strict=True)
                    ),
                    ZERO,
                ),
                "reserved interest and execution loss",
            )
        debts = tuple(
            amount(b.debt + extra + charge, "projected credit debt")
            for b, extra, charge in zip(balances, prospective, charges, strict=True)
        )
        equity = amount(
            self.credit.account.equity_quote - loss, "reserved worst equity"
        )
        liability = amount(
            sum(
                (
                    debt * b.mark_price_quote
                    for debt, b in zip(debts, balances, strict=True)
                ),
                ZERO,
            ),
            "projected credit liabilities",
        )
        policy = self.credit.policy
        admitted = (
            self.credit.within_limits
            and equity > 0
            and all(
                units <= b.free for units, b in zip(cash_only, balances, strict=True)
            )
            and all(
                debt <= cap.max_debt_units
                for debt, cap in zip(debts, policy.limits, strict=True)
            )
            and liability <= policy.max_debt_to_equity * equity
            and (
                self.credit.borrowing is None
                or all(
                    extra + charge <= cap
                    for extra, charge, cap in zip(
                        prospective,
                        charges,
                        self.credit.borrow_headroom_units,
                        strict=True,
                    )
                )
            )
        )
        return CreditReservationSnapshot(
            tuple(required),
            tuple(cash_only),
            prospective,
            debts,
            equity,
            liability,
            admitted,
        )

    def _require_reservations(
        self, fill_interest: BinanceFillInterest | None = None
    ) -> CreditOrderAccount:
        if self.reservations and not self._snapshot(fill_interest).can_admit:
            raise CreditAdmissionError(
                "insufficient credit limits or assets including pending reservations"
            )
        return self

    def reserve(
        self,
        intent: OrderIntent,
        *,
        price_bound: Fraction,
        fee_rate_ceiling: Fraction,
        auto_borrow: bool = False,
        auto_repay: bool = False,
        fill_interest: BinanceFillInterest | None = None,
    ) -> CreditOrderAccount:
        if self.liquidation_attempted:
            raise ValueError("credit liquidation already attempted at this mark")
        self._validate_intent(intent)
        if intent.submit_index != self.mark_index:
            raise ValueError("credit order must use current observed mark")
        balance = self.credit.account.balances[intent.symbol_index + 1]
        if (
            intent.submission_reference_price != float(balance.mark_price_quote)
            or intent.decision_equity != float(self.credit.account.equity_quote)
            or self.order_book.active_for_symbol(intent.symbol_index)
        ):
            raise ValueError("credit order decision or active symbol differs")
        reservation = CreditReservation(
            intent.order_id, price_bound, fee_rate_ceiling, auto_borrow, auto_repay
        )
        return replace(
            self,
            order_book=self.order_book.add(PendingOrder.from_intent(intent)),
            reservations=(*self.reservations, reservation),
        )._require_reservations(fill_interest)

    def _active(self, order_id: str) -> tuple[PendingOrder, CreditReservation]:
        if type(order_id) is not str:
            raise ValueError("credit order identity must be native")
        for order, reservation in zip(
            self.order_book.active_orders, self.reservations, strict=True
        ):
            if order.order_id == order_id:
                return order, reservation
        raise ValueError("no active credit reservation")

    def _replace_order(
        self, order: PendingOrder, credit: CreditMarginAccount | None = None
    ) -> CreditOrderAccount:
        return replace(
            self,
            credit=self.credit if credit is None else credit,
            order_book=self.order_book.replace(order),
            reservations=tuple(
                r
                for r in self.reservations
                if not order.terminal or r.order_id != order.order_id
            ),
        )

    def _current(self, processing_index: int) -> None:
        if revision(processing_index) != self.mark_index:
            raise ValueError("credit transition must use current observed index")

    def cancel(self, order_id: str, *, processing_index: int) -> CreditOrderAccount:
        self._current(processing_index)
        order, _ = self._active(order_id)
        return self._replace_order(
            order.cancel(processing_index=processing_index, reason="cancelled")
        )

    def mark(
        self,
        marks: tuple[Fraction, ...],
        *,
        processing_index: int,
        borrowing: CreditBorrowingObservation | None = None,
    ) -> CreditOrderAccount:
        if revision(processing_index) <= self.mark_index:
            raise ValueError("credit mark index must advance")
        book = self.order_book
        expired = set()
        for order in book.active_orders:
            if (
                order.intent.expiry_index is not None
                and processing_index > order.intent.expiry_index
            ) or (
                order.intent.time_in_force is TimeInForce.IOC
                and processing_index > order.intent.eligible_index
            ):
                book = book.replace(
                    order.expire(
                        processing_index=processing_index,
                        reason="time_in_force_expired",
                    )
                )
                expired.add(order.order_id)
        return replace(
            self,
            credit=self.credit.mark(marks, borrowing=borrowing),
            mark_index=processing_index,
            order_book=book,
            accrued_assets=(),
            liquidation_attempted=False,
            reservations=tuple(
                r for r in self.reservations if r.order_id not in expired
            ),
        )

    def accrue(
        self,
        asset: str,
        annual_rate: Fraction,
        elapsed_years: Fraction,
        *,
        processing_index: int,
    ) -> CreditOrderAccount:
        self._current(processing_index)
        if self.liquidation_attempted:
            raise ValueError("credit interest must precede liquidation at this mark")
        if asset in self.accrued_assets:
            raise ValueError("credit interest already booked at this mark")
        return replace(
            self,
            credit=self.credit.accrue(asset, annual_rate, elapsed_years),
            accrued_assets=(*self.accrued_assets, asset),
        )

    def _post_periodic_interest(
        self, asset: str, charge: Fraction, *, processing_index: int
    ) -> CreditOrderAccount:
        self._current(processing_index)
        if self.liquidation_attempted or asset in self.accrued_assets:
            raise ValueError(
                "periodic credit interest already booked or liquidation attempted"
            )
        return replace(
            self,
            credit=replace(
                self.credit,
                account=self.credit.account._post_interest_charge(asset, charge),
            ),
            accrued_assets=(*self.accrued_assets, asset),
        )

    def borrow(self, asset: str, quantity: Fraction) -> CreditOrderAccount:
        if self.liquidation_attempted:
            raise ValueError("credit liquidation already attempted at this mark")
        return replace(
            self, credit=self.credit.borrow(asset, quantity)
        )._require_reservations()

    def repay(self, asset: str, quantity: Fraction) -> CreditOrderAccount:
        return replace(
            self, credit=self.credit.repay(asset, quantity)
        )._require_reservations()

    def fill(
        self,
        order_id: str,
        *,
        quantity: Fraction,
        price: Fraction,
        fee_quote: Fraction,
        processing_index: int,
        fill_interest: BinanceFillInterest | None = None,
    ) -> CreditOrderAccount:
        self._current(processing_index)
        amount(quantity, "credit fill quantity")
        amount(price, "credit fill price", positive=True)
        amount(fee_quote, "credit fill fee", nonnegative=True)
        order, reserve = self._active(order_id)
        remaining = _remaining(order)
        if not quantity or quantity * remaining <= 0 or abs(quantity) > abs(remaining):
            raise ValueError("credit fill exceeds exact remaining quantity")
        if exact_quantity(float(quantity)) != quantity:
            raise ValueError("credit fill requires exact native decimal quantity")
        if order.last_processed_index == processing_index:
            raise ValueError("only one realized fill per order and mark index")
        if processing_index < order.intent.eligible_index or (
            order.intent.time_in_force is TimeInForce.IOC
            and processing_index != order.intent.eligible_index
        ):
            raise ValueError("credit fill outside eligible interval")
        notional = amount(abs(quantity) * price, "credit fill notional", positive=True)
        if (
            (quantity > 0 and price > reserve.price_bound)
            or (quantity < 0 and price < reserve.price_bound)
            or fee_quote > notional * reserve.fee_rate_ceiling
        ):
            raise CreditAdmissionError("credit fill exceeds price or fee reservation")
        updated = order.apply_fill(
            quantity=float(quantity),
            notional=float(notional),
            processing_index=processing_index,
        )
        if _remaining(updated) != remaining - quantity:
            raise ValueError(
                "credit native order completion differs from exact filled quantity"
            )
        if order.intent.time_in_force is TimeInForce.IOC and not updated.terminal:
            updated = updated.expire(
                processing_index=processing_index, reason="ioc_remainder"
            )
        asset = self.credit.account.balances[order.intent.symbol_index + 1].asset
        credit = self.credit.trade(
            asset,
            quantity,
            price,
            fee_quote,
            auto_borrow=reserve.auto_borrow,
            auto_repay=reserve.auto_repay,
            fill_interest=fill_interest,
        )
        return self._replace_order(updated, credit)._require_reservations(fill_interest)

    def fill_available(
        self,
        order_id: str,
        *,
        price: Fraction,
        fee_rate: Fraction,
        lot_size: Fraction,
        max_executable_quantity: Fraction,
        processing_index: int,
        fill_limits: CreditFillLimits | None = None,
        fill_interest: BinanceFillInterest | None = None,
    ) -> CreditCapacityFillResult:
        """Choose the largest admitted whole-lot fill under explicit capacity.

        Post-fill credit and pending commitments need not be monotone when
        repayment, fees and IOC expiry interact. Enumerate the bounded exact
        candidates rather than infer monotonicity or silently shrink the cap.
        Only classified economic refusals are skipped, including the optional
        post-fill risk check on each candidate's actual marked account.
        """
        if fill_limits is not None and type(fill_limits) is not CreditFillLimits:
            raise ValueError("credit fill risk limits must be native")
        if fill_interest is not None and (
            type(fill_interest) is not BinanceFillInterest
            or len(fill_interest.hourly_rates) != len(self.credit.account.balances)
        ):
            raise ValueError("credit fill interest roster differs")
        self._current(processing_index)
        amount(price, "credit executable price", positive=True)
        amount(fee_rate, "credit executable fee rate", nonnegative=True)
        amount(lot_size, "credit lot size", positive=True)
        amount(max_executable_quantity, "credit executable quantity", nonnegative=True)
        if fee_rate > ONE:
            raise ValueError("credit executable fee rate exceeds one")
        if exact_quantity(float(lot_size)) != lot_size:
            raise ValueError("credit lot size requires an exact native decimal")
        order, _ = self._active(order_id)
        if order.last_processed_index == processing_index:
            raise ValueError("only one realized fill per order and mark index")
        if processing_index < order.intent.eligible_index or (
            order.intent.time_in_force is TimeInForce.IOC
            and processing_index != order.intent.eligible_index
        ):
            raise ValueError("credit fill outside eligible interval")
        remaining = _remaining(order)
        lots = min(abs(remaining), max_executable_quantity) // lot_size
        if lots > _MAX_SEARCH_LOTS:
            raise ValueError("credit affordable-lot search exceeds explicit bound")
        sign = ONE if remaining > ZERO else -ONE
        for count in range(lots, 0, -1):
            quantity = amount(sign * count * lot_size, "credit capacity fill")
            fee = amount(abs(quantity) * price * fee_rate, "credit capacity fee")
            try:
                after = self.fill(
                    order_id,
                    quantity=quantity,
                    price=price,
                    fee_quote=fee,
                    processing_index=processing_index,
                    fill_interest=fill_interest,
                )
                if fill_limits is not None:
                    fill_limits.require(self, after, order.intent.symbol_index)
            except CreditAdmissionError:
                continue
            borrowed = (
                self.credit._fill_financing(
                    self.credit.account.balances[order.intent.symbol_index + 1].asset,
                    quantity,
                    price,
                    fee,
                )
                if fill_interest is not None
                else ()
            )
            charges = (
                fill_interest.charges(borrowed) if fill_interest is not None else ()
            )
            if fill_interest is not None:
                ledger = self.credit.account
                mark = ledger.balances[order.intent.symbol_index + 1].mark_price_quote
                marked_interest = sum(
                    (
                        q * b.mark_price_quote
                        for q, b in zip(charges, ledger.balances, strict=True)
                    ),
                    ZERO,
                )
                if (
                    after.credit.account.equity_quote - ledger.equity_quote
                    != quantity * (mark - price) - fee - marked_interest
                ):
                    raise ValueError("Binance actual fill equity does not reconcile")
            return CreditCapacityFillResult(
                self.digest,
                order_id,
                processing_index,
                price,
                fee_rate,
                lot_size,
                max_executable_quantity,
                quantity,
                fee,
                "filled",
                after,
                fill_limits,
                fill_interest,
                borrowed,
                charges,
            )
        outcome: Literal["no_capacity", "unaffordable"] = (
            "unaffordable" if lots else "no_capacity"
        )
        after = self
        if order.intent.time_in_force is TimeInForce.IOC:
            after = self._replace_order(
                order.expire(processing_index=processing_index, reason="ioc_" + outcome)
            )
        return CreditCapacityFillResult(
            self.digest,
            order_id,
            processing_index,
            price,
            fee_rate,
            lot_size,
            max_executable_quantity,
            ZERO,
            ZERO,
            outcome,
            after,
            fill_limits,
            fill_interest,
            (ZERO,) * len(self.credit.account.balances)
            if fill_interest is not None
            else (),
            (ZERO,) * len(self.credit.account.balances)
            if fill_interest is not None
            else (),
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA
            if self.credit.borrowing is None
            else "local_cash_credit_dynamic_order_account_v1",
            "dataset_id": self.dataset_id,
            "mark_index": self.mark_index,
            "policy_digest": self.policy_digest,
            "credit": self.credit.payload(),
            "credit_digest": self.credit.digest,
            "credit_policy_digest": self.credit.policy.digest,
            "active_orders": [to_json_value(o) for o in self.order_book.active_orders],
            "terminal_orders": [
                to_json_value(o) for o in self.order_book.terminal_orders
            ],
            "reservations": [r.payload() for r in self.reservations],
            "accrued_assets": list(self.accrued_assets),
            "liquidation_attempted": self.liquidation_attempted,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str, expected_policy_digest: str
    ) -> CreditOrderAccount:
        p = record(
            value,
            {
                "schema",
                "dataset_id",
                "mark_index",
                "policy_digest",
                "credit",
                "credit_digest",
                "credit_policy_digest",
                "active_orders",
                "terminal_orders",
                "reservations",
                "accrued_assets",
                "liquidation_attempted",
            },
            field="credit order account",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"]
            not in (_SCHEMA, "local_cash_credit_dynamic_order_account_v1")
            or type(expected_policy_digest) is not str
        ):
            raise ValueError("unsupported credit order account schema or policy")
        terminal = p["terminal_orders"]
        if type(terminal) is not list or len(terminal) > _MAX_HISTORY:
            raise ValueError("invalid credit terminal history")

        def decode_order(row: object) -> PendingOrder:
            if type(row) is not dict:
                raise ValueError("credit order payload must be native object")
            return PendingOrder.from_mapping(cast(dict[str, object], row))

        credit = CreditMarginAccount.from_payload(
            p["credit"],
            expected_digest=p["credit_digest"],
            expected_policy_digest=p["credit_policy_digest"],
        )
        state = cls(
            credit,
            p["dataset_id"],
            revision(p["mark_index"]),
            OrderBookState(
                tuple(
                    decode_order(row)
                    for row in rows(
                        p["active_orders"], field="credit active", empty=True
                    )
                ),
                tuple(decode_order(row) for row in terminal),
            ),
            tuple(
                CreditReservation.from_payload(row)
                for row in rows(p["reservations"], field="credit reserves", empty=True)
            ),
            tuple(
                cast(str, a)
                for a in rows(p["accrued_assets"], field="accrued assets", empty=True)
            ),
            p["liquidation_attempted"],
        )
        if state.policy_digest != expected_policy_digest:
            raise ValueError("credit reservation policy differs from external pin")
        for order in state.order_book.terminal_orders:
            state._validate_intent(order.intent)
            requested = exact_quantity(order.intent.requested_quantity)
            remaining = _remaining(order)
            filled = requested - remaining
            if (
                order.status
                not in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED)
                or (order.status is OrderStatus.FILLED) != (remaining == ZERO)
                or (remaining and remaining * requested <= ZERO)
                or abs(remaining) > abs(requested)
                or bool(filled) != bool(order.cumulative_filled_notional)
                or order.trigger_index is not None
                or type(order.last_processed_index) is not int
                or not order.intent.submit_index
                <= order.last_processed_index
                <= state.mark_index
                or (filled and order.last_processed_index < order.intent.eligible_index)
            ):
                raise ValueError(
                    "credit terminal order quantity, status or clock differs"
                )
        require_payload(state.payload(), value, expected_digest)
        return state


def verify_credit_capacity_fill(
    before: CreditOrderAccount,
    value: object,
    *,
    expected_digest: str,
    fill_limits: CreditFillLimits | None = None,
    fill_interest: BinanceFillInterest | None = None,
) -> CreditCapacityFillResult:
    """Recompute the exact capacity transition from a pinned prior account."""
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "after_digest",
            "order_id",
            "processing_index",
            "price",
            "fee_rate",
            "lot_size",
            "max_executable_quantity",
            "filled_quantity",
            "fee_quote",
            "outcome",
        }
        | ({"fill_limits"} if fill_limits is not None else set())
        | (
            {"fill_interest", "borrowed_units", "on_borrow_interest_units"}
            if fill_interest is not None
            else set()
        ),
        field="credit capacity fill",
    )
    if type(before) is not CreditOrderAccount or p["before_digest"] != before.digest:
        raise ValueError("credit capacity fill prior identity differs")
    result = before.fill_available(
        p["order_id"],
        price=fraction(p["price"], "price"),
        fee_rate=fraction(p["fee_rate"], "fee rate"),
        lot_size=fraction(p["lot_size"], "lot size"),
        max_executable_quantity=fraction(p["max_executable_quantity"], "capacity"),
        processing_index=revision(p["processing_index"]),
        fill_limits=fill_limits,
        fill_interest=fill_interest,
    )
    require_payload(result.payload(), value, expected_digest)
    return result
