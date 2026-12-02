"""Exact-unit target session over the observed local credit lifecycle.

Targets are caller-supplied signed net base units, not weights or a leverage
policy. The underlying ledger and credit admissions remain authoritative.
No execution quote, next interest rate or future capacity sizes an order.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderIntent, OrderType, TimeInForce
from trade_rl.simulation.product_accounts._values import ONE, ZERO, amount
from trade_rl.simulation.product_accounts.credit_event import (
    CreditEventPolicy,
    CreditEventResult,
    CreditEventState,
    CreditMarketEvent,
    _pin,
    advance_credit_event,
)
from trade_rl.simulation.product_accounts.credit_margin import (
    CreditAdmissionError,
    CreditLimitPolicy,
)
from trade_rl.simulation.product_accounts.credit_reservation import _MAX_SEARCH_LOTS
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.simulation.quantities import exact_quantity

Targets = tuple[Fraction | None, ...]
Repayments = tuple[tuple[str, Fraction], ...]


def _target_payload(targets: Targets) -> list[str | None]:
    return [None if value is None else str(value) for value in targets]


@dataclass(frozen=True, slots=True)
class CreditTargetSessionConfig:
    initial_quote: Fraction
    allow_borrow: bool
    price_buffer_rate: Fraction
    fee_rate_ceiling: Fraction
    terminal_reserve_events: int
    max_order_lots: int

    def __post_init__(self) -> None:
        amount(self.initial_quote, "initial quote", positive=True)
        amount(self.price_buffer_rate, "credit price buffer", nonnegative=True)
        amount(self.fee_rate_ceiling, "credit fee ceiling", nonnegative=True)
        if (
            type(self.allow_borrow) is not bool
            or self.price_buffer_rate >= ONE
            or self.fee_rate_ceiling > ONE
            or type(self.terminal_reserve_events) is not int
            or self.terminal_reserve_events < 1
            or type(self.max_order_lots) is not int
            or not 1 <= self.max_order_lots <= _MAX_SEARCH_LOTS
        ):
            raise ValueError("invalid credit target session configuration")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_target_session_config_v1",
            "initial_quote": str(self.initial_quote),
            "allow_borrow": self.allow_borrow,
            "price_buffer_rate": str(self.price_buffer_rate),
            "fee_rate_ceiling": str(self.fee_rate_ceiling),
            "terminal_reserve_events": self.terminal_reserve_events,
            "max_order_lots": self.max_order_lots,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _sweep(state: CreditEventState) -> tuple[CreditEventState, Repayments]:
    """Repay actual matching free units, including sublot interest, without trades."""
    account = state.account
    if account.order_book.active_orders:
        raise RuntimeError("credit settlement cannot sweep reserved balances")
    payments = []
    for balance in account.credit.account.balances:
        quantity = min(balance.free, balance.debt)
        if quantity:
            account = account.repay(balance.asset, quantity)
            payments.append((balance.asset, quantity))
    return replace(state, account=account), tuple(payments)


def _cash_only(state: CreditEventState) -> bool:
    account = state.account
    balances = account.credit.account.balances
    return (
        not account.order_book.active_orders
        and not balances[0].debt
        and not any(b.free or b.debt for b in balances[1:])
    )


@dataclass(frozen=True, slots=True)
class CreditTargetTransition:
    kind: str
    before_digest: str
    requested_lot_deltas: tuple[Fraction, ...]
    submitted_orders: tuple[str, ...]
    refused_orders: tuple[tuple[int, str], ...]
    pre_repayments: Repayments
    event: CreditEventResult
    post_repayments: Repayments
    after_digest: str

    def payload(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "before_digest": self.before_digest,
            "requested_lot_deltas": [str(q) for q in self.requested_lot_deltas],
            "submitted_orders": list(self.submitted_orders),
            "refused_orders": [list(r) for r in self.refused_orders],
            "pre_repayments": [[a, str(q)] for a, q in self.pre_repayments],
            "event": self.event.payload(),
            "post_repayments": [[a, str(q)] for a, q in self.post_repayments],
            "after_digest": self.after_digest,
        }


@dataclass(frozen=True, slots=True)
class CreditTargetStep:
    session_digest: str
    requested_targets: Targets
    transitions: tuple[CreditTargetTransition, ...]
    after: CreditEventState
    reward: Fraction
    terminated: bool
    settlement_complete: bool
    objective_endpoint_valid: bool

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_target_step_v1",
            "session_digest": self.session_digest,
            "requested_targets": _target_payload(self.requested_targets),
            "transitions": [t.payload() for t in self.transitions],
            "after_digest": self.after.digest,
            "reward": str(self.reward),
            "terminated": self.terminated,
            "settlement_complete": self.settlement_complete,
            "objective_endpoint_valid": self.objective_endpoint_valid,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


class CreditTargetSession:
    """Next-event IOC unit targets with a reserved cash-settlement horizon."""

    def __init__(
        self,
        tape: CreditEventTape,
        policy: CreditEventPolicy,
        limits: CreditLimitPolicy,
        *,
        config: CreditTargetSessionConfig,
        expected_tape_digest: str,
        expected_policy_digest: str,
        published_dataset_artifact_digest: str | None = None,
    ) -> None:
        if (
            type(tape) is not CreditEventTape
            or type(config) is not CreditTargetSessionConfig
        ):
            raise ValueError("credit target session requires native tape and config")
        if config.terminal_reserve_events >= len(tape.events) - 1:
            raise ValueError("credit target session has no actor window")
        if published_dataset_artifact_digest is not None:
            _pin(published_dataset_artifact_digest, "published credit Dataset artifact")
        self._state = tape.open_flat(
            policy=policy,
            limits=limits,
            initial_quote=config.initial_quote,
            expected_tape_digest=expected_tape_digest,
            expected_policy_digest=expected_policy_digest,
        )
        self._tape = tape
        self._config = config
        self._published_dataset_artifact_digest = published_dataset_artifact_digest
        self._offset = 0
        self._agent_stop = len(tape.events) - 1 - config.terminal_reserve_events
        self._terminated = False
        self._session_digest = content_digest(self.context_payload())

    def context_payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_target_session_v1",
            "tape_digest": self._tape.digest,
            "event_policy_digest": self._state.policy.digest,
            "credit_limit_policy_digest": self._state.account.credit.policy.digest,
            "config": self._config.payload(),
            "published_dataset_artifact_digest": self._published_dataset_artifact_digest,
        }

    def _require_context(self) -> None:
        if (
            type(self._state) is not CreditEventState
            or type(self._tape) is not CreditEventTape
            or type(self._config) is not CreditTargetSessionConfig
            or type(self._offset) is not int
            or not 0 <= self._offset < len(self._tape.events)
            or type(self._agent_stop) is not int
            or self._agent_stop
            != len(self._tape.events) - 1 - self._config.terminal_reserve_events
            or type(self._terminated) is not bool
            or self._terminated != (self._offset == len(self._tape.events) - 1)
            or content_digest(self.context_payload()) != self._session_digest
        ):
            raise ValueError("credit target session context drift")
        event = self._tape.events[self._offset]
        if (
            self._state.account.dataset_id != event.dataset_id
            or self._state.account.mark_index != event.index
            or self._state.timestamp_ns != event.timestamp_ns
            or self._state.annual_rates != event.next_annual_rates
            or tuple(
                b.mark_price_quote
                for b in self._state.account.credit.account.balances[1:]
            )
            != tuple(row.mark_price for row in event.rows)
        ):
            raise ValueError(
                "credit target session observed state differs from context"
            )

    @property
    def digest(self) -> str:
        self._require_context()
        return self._session_digest

    @property
    def state(self) -> CreditEventState:
        return self._state

    @property
    def current_event(self) -> CreditMarketEvent:
        return self._tape.events[self._offset]

    @property
    def remaining_actor_events(self) -> int:
        return 0 if self._terminated else max(0, self._agent_stop - self._offset)

    def _advance_one(
        self,
        state: CreditEventState,
        offset: int,
        targets: Targets,
        *,
        terminal: bool,
    ) -> tuple[CreditTargetTransition, CreditEventState]:
        if state.account.order_book.active_orders:
            raise RuntimeError("credit target session retained IOC orders")
        before = state.digest
        pre: Repayments = ()
        if terminal:
            state, pre = _sweep(state)
        account = state.account
        ledger = account.credit.account
        decision_equity = ledger.equity_quote
        deltas: list[Fraction] = []
        submitted: list[str] = []
        refused: list[tuple[int, str]] = []
        target_id = content_digest(
            {
                "schema": "local_credit_target_intent_v1",
                "before_digest": before,
                "observed_event": self._tape.event_digests[offset],
                "config_digest": self._config.digest,
                "targets": _target_payload(targets),
                "terminal": terminal,
            }
        )
        for i, (balance, rule, target) in enumerate(
            zip(ledger.balances[1:], state.policy.rules, targets, strict=True)
        ):
            raw_delta = (
                ZERO
                if target is None
                else amount(
                    target - (balance.free - balance.debt), "credit net target delta"
                )
            )
            lots = min(abs(raw_delta) // rule.lot_size, self._config.max_order_lots)
            delta = amount(
                (1 if raw_delta >= 0 else -1) * lots * rule.lot_size,
                "credit target order quantity",
            )
            deltas.append(delta)
            if not delta:
                continue
            if decision_equity <= ZERO or account.liquidation_attempted:
                refused.append((i, "nonpositive_equity_or_liquidation_barrier"))
                continue
            projected = float(delta)
            if exact_quantity(projected) != delta:
                raise ValueError(
                    "credit target lot quantity is not exactly representable"
                )
            mark = balance.mark_price_quote
            buffer = self._config.price_buffer_rate
            price = (
                max(mark, exact_quantity(float(mark))) * (ONE + buffer)
                if delta > ZERO
                else min(mark, exact_quantity(float(mark))) * (ONE - buffer)
            )
            intent = OrderIntent.create(
                dataset_id=account.dataset_id,
                target_identity=target_id,
                execution_policy_digest=account.policy_digest,
                symbol_index=i,
                requested_quantity=projected,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.IOC,
                limit_price=None,
                stop_price=None,
                submit_index=account.mark_index,
                eligible_index=account.mark_index + 1,
                expiry_index=account.mark_index + 1,
                submission_reference_price=float(mark),
                decision_equity=float(decision_equity),
            )
            try:
                state = state.reserve(
                    intent,
                    price_bound=price,
                    fee_rate_ceiling=self._config.fee_rate_ceiling,
                    auto_borrow=self._config.allow_borrow and not terminal,
                    auto_repay=True,
                )
            except CreditAdmissionError as error:
                refused.append((i, str(error)))
            else:
                submitted.append(intent.order_id)
        result = advance_credit_event(
            state,
            self._tape.events[offset + 1],
            expected_event_digest=self._tape.event_digests[offset + 1],
        )
        after = result.after
        if after.account.order_book.active_orders:
            raise RuntimeError("credit IOC execution retained outstanding orders")
        post: Repayments = ()
        if terminal:
            after, post = _sweep(after)
        return CreditTargetTransition(
            "terminal_settlement" if terminal else "actor_action",
            before,
            tuple(deltas),
            tuple(submitted),
            tuple(refused),
            pre,
            result,
            post,
            after.digest,
        ), after

    def step(self, targets: Targets) -> CreditTargetStep:
        self._require_context()
        if self._terminated or self._offset >= self._agent_stop:
            raise RuntimeError("credit target session is not accepting actor actions")
        if type(targets) is not tuple or len(targets) != len(self._state.policy.rules):
            raise ValueError("credit targets must match the ordered base asset roster")
        for target, rule in zip(targets, self._state.policy.rules, strict=True):
            if target is not None:
                amount(target, "signed net credit target")
                if (target / rule.lot_size).denominator != 1:
                    raise ValueError("credit target must be native lot aligned")
        state, offset = self._state, self._offset
        initial_equity = state.account.credit.account.equity_quote
        transitions = []
        terminal = initial_equity <= ZERO
        while offset < len(self._tape.events) - 1:
            transition, state = self._advance_one(
                state,
                offset,
                (ZERO,) * len(targets) if terminal else targets,
                terminal=terminal,
            )
            transitions.append(transition)
            offset += 1
            if (
                offset >= self._agent_stop
                or state.account.credit.account.equity_quote <= ZERO
                or terminal
            ):
                terminal = True
                continue
            break
        done = offset == len(self._tape.events) - 1
        complete = done and _cash_only(state)
        result = CreditTargetStep(
            self.digest,
            targets,
            tuple(transitions),
            state,
            amount(
                (state.account.credit.account.equity_quote - initial_equity)
                / self._config.initial_quote,
                "credit target reward",
            ),
            done,
            complete,
            complete,
        )
        _ = result.digest
        self._state, self._offset, self._terminated = state, offset, done
        return result
