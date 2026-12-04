"""Exact-unit target session over the observed local credit lifecycle.

Targets are signed net base units, or opt-in risk-projected exposure weights.
The underlying ledger and credit admissions remain authoritative.
No execution quote, next interest rate or future capacity sizes an order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.risk.pretrade import PreTradeRiskConfig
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
from trade_rl.simulation.product_accounts.credit_reservation import (
    _MAX_SEARCH_LOTS,
    CreditFillLimits,
)
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.simulation.quantities import exact_quantity
from trade_rl.simulation.stateful.credit_risk import (
    CreditWeightDecision,
    WeightTargets,
    project_credit_weights,
)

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
    risk_config: PreTradeRiskConfig | None = None
    terminal_fractional_settlement: bool = False

    def __post_init__(self) -> None:
        amount(self.initial_quote, "initial quote", positive=True)
        amount(self.price_buffer_rate, "credit price buffer", nonnegative=True)
        amount(self.fee_rate_ceiling, "credit fee ceiling", nonnegative=True)
        if (
            type(self.allow_borrow) is not bool
            or type(self.terminal_fractional_settlement) is not bool
            or self.price_buffer_rate >= ONE
            or self.fee_rate_ceiling > ONE
            or type(self.terminal_reserve_events) is not int
            or self.terminal_reserve_events < 1
            or type(self.max_order_lots) is not int
            or not 1 <= self.max_order_lots <= _MAX_SEARCH_LOTS
            or (
                self.risk_config is not None
                and type(self.risk_config) is not PreTradeRiskConfig
            )
        ):
            raise ValueError("invalid credit target session configuration")

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_target_session_config_v1"
            if self.risk_config is None
            else "local_credit_weight_session_config_v1",
            "initial_quote": str(self.initial_quote),
            "allow_borrow": self.allow_borrow,
            "price_buffer_rate": str(self.price_buffer_rate),
            "fee_rate_ceiling": str(self.fee_rate_ceiling),
            "terminal_reserve_events": self.terminal_reserve_events,
            "max_order_lots": self.max_order_lots,
        }
        if self.risk_config is not None:
            payload["risk_config"] = asdict(self.risk_config)
        if self.terminal_fractional_settlement:
            payload["schema"] = (
                str(payload["schema"]).removesuffix("_v1") + "_fractional_terminal_v1"
            )
            payload["terminal_fractional_settlement"] = (
                "local_observed_sublot_conversion_v1"
            )
        return payload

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
    weight_decision: CreditWeightDecision | None = None
    peak_equity: Fraction | None = None
    max_drawdown: Fraction | None = None

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_target_step_v1"
            if self.weight_decision is None
            else "local_credit_weight_step_v1",
            "session_digest": self.session_digest,
            "requested_targets": _target_payload(self.requested_targets),
            "transitions": [t.payload() for t in self.transitions],
            "after_digest": self.after.digest,
            "reward": str(self.reward),
            "terminated": self.terminated,
            "settlement_complete": self.settlement_complete,
            "objective_endpoint_valid": self.objective_endpoint_valid,
        }
        if self.after.policy.binance_order_execution:
            payload["schema"] = (
                "local_credit_binance_target_step_v1"
                if self.weight_decision is None
                else "local_credit_binance_weight_step_v1"
            )
        if self.weight_decision is not None:
            payload["weight_decision"] = self.weight_decision.payload()
            payload["peak_equity"] = str(self.peak_equity)
            payload["max_drawdown"] = str(self.max_drawdown)
        return payload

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
        if (
            type(policy) is CreditEventPolicy
            and policy.binance_hourly_interest
            and not policy.binance_order_execution
        ):
            raise ValueError(
                "Binance hourly interest requires explicit borrow/repay path, not target session"
            )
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
        self._peak = config.initial_quote
        self._drawdown = ZERO
        self._session_digest = content_digest(self.context_payload())

    def context_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_credit_target_session_v1"
            if self._config.risk_config is None
            else "local_credit_weight_session_v1",
            "tape_digest": self._tape.digest,
            "event_policy_digest": self._state.policy.digest,
            "credit_limit_policy_digest": self._state.account.credit.policy.digest,
            "config": self._config.payload(),
            "published_dataset_artifact_digest": self._published_dataset_artifact_digest,
        }
        if self._state.policy.binance_order_execution:
            payload["schema"] = (
                "local_credit_binance_target_session_v1"
                if self._config.risk_config is None
                else "local_credit_binance_weight_session_v1"
            )
        return payload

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
        if self._config.risk_config is not None:
            amount(self._peak, "credit peak equity", positive=True)
            amount(self._drawdown, "credit drawdown", nonnegative=True)
            equity = self._state.account.credit.account.equity_quote
            if (
                self._peak < max(self._config.initial_quote, equity)
                or self._drawdown > ONE
                or self._drawdown < min(ONE, (self._peak - equity) / self._peak)
            ):
                raise ValueError("credit weight risk state drift")
        event = self._tape.events[self._offset]
        if (
            self._state.account.dataset_id != event.dataset_id
            or self._state.account.mark_index != event.index
            or self._state.timestamp_ns != event.timestamp_ns
            or self._state.annual_rates != event.next_annual_rates
            or self._state.hourly_interest_rates != event.hourly_interest_rates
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
    def peak_equity(self) -> Fraction:
        self._require_context()
        if self._config.risk_config is None:
            raise ValueError("credit peak equity requires weight mode")
        return self._peak

    @property
    def max_drawdown(self) -> Fraction:
        self._require_context()
        if self._config.risk_config is None:
            raise ValueError("credit drawdown requires weight mode")
        return self._drawdown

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
        fill_limits: CreditFillLimits | None = None,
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
        intent_context: dict[str, object] = {
            "schema": "local_credit_target_intent_v1"
            if fill_limits is None
            else "local_credit_weight_intent_v1",
            "before_digest": before,
            "observed_event": self._tape.event_digests[offset],
            "config_digest": self._config.digest,
            "targets": _target_payload(targets),
            "terminal": terminal,
        }
        if fill_limits is not None:
            intent_context["fill_limits"] = fill_limits.payload()
        target_id = content_digest(intent_context)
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
            fill_limits=fill_limits,
            terminal_fractional_fee_ceiling=self._config.fee_rate_ceiling
            if terminal and self._config.terminal_fractional_settlement
            else None,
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

    def _require_actor(self) -> None:
        self._require_context()
        if self._terminated or self._offset >= self._agent_stop:
            raise RuntimeError("credit target session is not accepting actor actions")

    def step(self, targets: Targets) -> CreditTargetStep:
        self._require_actor()
        if self._config.risk_config is not None:
            raise ValueError("configured credit weight session requires step_weights")
        return self._step(targets)

    def step_weights(self, targets: WeightTargets) -> CreditTargetStep:
        self._require_actor()
        config = self._config.risk_config
        if config is None:
            raise ValueError("credit weight targets require an explicit risk config")
        units, decision = project_credit_weights(
            self._state, config, targets, drawdown=self._drawdown
        )
        return self._step(units, weight_decision=decision)

    def _step(
        self, targets: Targets, *, weight_decision: CreditWeightDecision | None = None
    ) -> CreditTargetStep:
        if (self._config.risk_config is None) != (weight_decision is None):
            raise ValueError("credit target decision mode differs from pinned config")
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
        peak, drawdown = self._peak, self._drawdown
        terminal = initial_equity <= ZERO
        while offset < len(self._tape.events) - 1:
            transition, state = self._advance_one(
                state,
                offset,
                (ZERO,) * len(targets) if terminal else targets,
                terminal=terminal,
                fill_limits=None
                if weight_decision is None
                else (
                    CreditFillLimits(ZERO, ZERO)
                    if terminal
                    else weight_decision.fill_limits
                ),
            )
            transitions.append(transition)
            offset += 1
            if weight_decision is not None:
                equity = state.account.credit.account.equity_quote
                peak = max(peak, equity)
                drawdown = max(drawdown, min(ONE, (peak - equity) / peak))
                amount(drawdown, "credit maximum drawdown", nonnegative=True)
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
            weight_decision,
            peak if weight_decision is not None else None,
            drawdown if weight_decision is not None else None,
        )
        _ = result.digest
        self._state, self._offset, self._terminated = state, offset, done
        self._peak, self._drawdown = peak, drawdown
        return result
