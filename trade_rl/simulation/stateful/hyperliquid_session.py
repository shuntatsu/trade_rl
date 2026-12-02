"""Shared offline numeric-target session over the exact Hyperliquid wallet.

No strategy, Gym, exchange connector or legacy signed-notional book is involved.
The caller owns data authentication and selects an explicit synthetic episode.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np

from trade_rl.artifacts.hashing import content_digest
from trade_rl.risk.pretrade import PreTradeRisk, PreTradeRiskConfig
from trade_rl.simulation.orders.model import OrderIntent, OrderType, TimeInForce
from trade_rl.simulation.product_accounts._values import ZERO, amount
from trade_rl.simulation.product_accounts.event import (
    HyperliquidEventResult,
    HyperliquidFillLimits,
    HyperliquidMarketEvent,
    advance_hyperliquid_event,
)
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidRules
from trade_rl.simulation.product_accounts.reservation import (
    FuturesAdmissionError,
    FuturesMarginAccount,
    _is_reduction,
)
from trade_rl.simulation.quantities import exact_quantity


@dataclass(frozen=True, slots=True)
class HyperliquidSessionConfig:
    initial_wallet: Fraction
    selected_leverages: tuple[int, ...]
    risk_config: PreTradeRiskConfig
    price_buffer_rate: Fraction
    fee_rate_ceiling: Fraction
    terminal_reserve_events: int

    def __post_init__(self) -> None:
        amount(self.initial_wallet, "initial wallet", positive=True)
        if (
            type(self.selected_leverages) is not tuple
            or not 1 <= len(self.selected_leverages) <= 1024
            or any(
                type(v) is not int or not 1 <= v <= 10 for v in self.selected_leverages
            )
            or type(self.risk_config) is not PreTradeRiskConfig
        ):
            raise ValueError("invalid selected leverages or product risk config")
        if self.risk_config.max_gross > max(self.selected_leverages):
            raise ValueError("gross risk exceeds selected account leverage ceiling")
        amount(self.price_buffer_rate, "reservation price buffer", nonnegative=True)
        amount(self.fee_rate_ceiling, "reservation fee ceiling", nonnegative=True)
        if self.price_buffer_rate > 1 or self.fee_rate_ceiling > 1:
            raise ValueError("invalid reservation buffer or fee ceiling")
        if (
            type(self.terminal_reserve_events) is not int
            or self.terminal_reserve_events < 1
        ):
            raise ValueError("terminal settlement requires at least one reserved event")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_numeric_session_config_v1",
            "initial_wallet": str(self.initial_wallet),
            "selected_leverages": list(self.selected_leverages),
            "risk_config": asdict(self.risk_config),
            "price_buffer_rate": str(self.price_buffer_rate),
            "fee_rate_ceiling": str(self.fee_rate_ceiling),
            "terminal_reserve_events": self.terminal_reserve_events,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class HyperliquidSessionTransition:
    kind: str
    before_digest: str
    approved_weights: tuple[float, ...]
    effective_holds: tuple[int, ...]
    risk_reasons: tuple[str, ...]
    submitted_orders: tuple[str, ...]
    refused_orders: tuple[tuple[int, str], ...]
    event: HyperliquidEventResult

    def payload(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "before_digest": self.before_digest,
            "approved_weights": list(self.approved_weights),
            "effective_holds": list(self.effective_holds),
            "risk_reasons": list(self.risk_reasons),
            "submitted_orders": list(self.submitted_orders),
            "refused_orders": [list(v) for v in self.refused_orders],
            "event_receipt": self.event.payload(),
        }


@dataclass(frozen=True, slots=True)
class HyperliquidSessionStep:
    tape_digest: str
    config_digest: str
    requested_targets: tuple[float | None, ...]
    after: FuturesMarginAccount
    transitions: tuple[HyperliquidSessionTransition, ...]
    reward: Fraction
    peak_equity: Fraction
    max_drawdown: Fraction
    terminated: bool
    settlement_complete: bool
    objective_endpoint_valid: bool

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_numeric_session_step_v1",
            "tape_digest": self.tape_digest,
            "config_digest": self.config_digest,
            "requested_targets": list(self.requested_targets),
            "after_digest": self.after.digest,
            "transitions": [t.payload() for t in self.transitions],
            "reward": str(self.reward),
            "peak_equity": str(self.peak_equity),
            "max_drawdown": str(self.max_drawdown),
            "terminated": self.terminated,
            "settlement_complete": self.settlement_complete,
            "objective_endpoint_valid": self.objective_endpoint_valid,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


class HyperliquidPortfolioSession:
    """One actor decision, next-event IOC execution, reserved terminal settlement.

    Numeric None is exact HOLD unless the existing hard-risk projection changes
    that symbol. Only the current observed state is used to propose/reserve.
    Actor decisions cannot consume the reserved terminal events. This class
    commits its in-memory state only after the whole step is computed.
    """

    def __init__(
        self,
        tape: HyperliquidEventTape,
        rules: HyperliquidRules,
        *,
        config: HyperliquidSessionConfig,
        expected_tape_digest: str,
    ) -> None:
        if (
            type(tape) is not HyperliquidEventTape
            or type(expected_tape_digest) is not str
            or tape.digest != expected_tape_digest
        ):
            raise ValueError("pinned event tape digest mismatch")
        if (
            type(rules) is not HyperliquidRules
            or type(config) is not HyperliquidSessionConfig
        ):
            raise ValueError("session requires native rules and config")
        first, last = tape.events[0], tape.events[-1]
        if (
            first.rules_digest != rules.digest
            or tuple(r.symbol for r in first.rows)
            != tuple(a.name for a in rules.assets)
            or len(config.selected_leverages) != len(rules.assets)
            or any(
                v > a.tiers[0].max_leverage
                for v, a in zip(config.selected_leverages, rules.assets, strict=True)
            )
            or config.terminal_reserve_events >= len(tape.events) - 1
        ):
            raise ValueError(
                "session rule roster, leverage or terminal window mismatch"
            )
        rules._require_time(first.timestamp_ns)
        rules._require_time(last.timestamp_ns)
        contracts = tuple(
            LinearContract(
                a.name,
                Fraction(1),
                Fraction(v),
                Fraction(v),
                Fraction(1, 2 * a.tiers[0].max_leverage),
            )
            for a, v in zip(rules.assets, config.selected_leverages, strict=True)
        )
        wallet = FuturesAccount.open(
            "USDC",
            config.initial_wallet,
            contracts,
            tuple(r.mark_price for r in first.rows),
        )
        account = FuturesMarginAccount.open(
            wallet,
            dataset_id=first.dataset_id,
            mark_index=first.index,
            mark_time_ns=first.timestamp_ns,
            hyperliquid_rules=rules,
        )
        if first.funding:
            account = account.fund_hyperliquid_hour(first.funding)
        self._tape = tape
        self._config = config
        self._risk = PreTradeRisk(config.risk_config)
        self._account = account
        self._offset = 0
        self._peak = config.initial_wallet
        self._drawdown = ZERO
        self._terminated = False
        self._agent_stop = len(tape.events) - 1 - config.terminal_reserve_events

    @property
    def account(self) -> FuturesMarginAccount:
        return self._account

    @property
    def current_event(self) -> HyperliquidMarketEvent:
        return self._tape.events[self._offset]

    @property
    def peak_equity(self) -> Fraction:
        return self._peak

    @property
    def max_drawdown(self) -> Fraction:
        return self._drawdown

    @property
    def remaining_actor_events(self) -> int:
        return max(0, self._agent_stop - self._offset) if not self._terminated else 0

    @staticmethod
    def _flat(account: FuturesMarginAccount) -> bool:
        return (
            not any(p.quantity for p in account.account.positions)
            and not account.order_book.active_orders
        )

    def _advance_one(
        self,
        account: FuturesMarginAccount,
        offset: int,
        drawdown: Fraction,
        targets: tuple[float | None, ...],
        *,
        terminal: bool,
    ) -> HyperliquidSessionTransition:
        if account.order_book.active_orders:
            raise RuntimeError("IOC session cannot start with outstanding orders")
        equity = account.account.equity_quote
        positions = account.account.positions
        before_digest = account.digest
        current = np.asarray(
            [float(p.mark_notional / equity) if equity > 0 else 0.0 for p in positions],
            dtype=np.float64,
        )
        requested = np.asarray(
            [current[i] if v is None else v for i, v in enumerate(targets)],
            dtype=np.float64,
        )
        constrained = self._risk.constrain(
            requested,
            current=current,
            drawdown=float(drawdown),
            emergency_flatten_mask=np.ones(len(positions), dtype=np.bool_)
            if terminal
            else None,
        )
        weights = tuple(float(v) for v in constrained.weights)
        holds = tuple(
            i
            for i, v in enumerate(targets)
            if v is None and weights[i] == current[i] and not terminal and equity > 0
        )
        risk = self._config.risk_config
        scale = exact_quantity(constrained.risk_scale)
        limits = HyperliquidFillLimits(
            exact_quantity(float(risk.max_gross)) * scale,
            exact_quantity(float(risk.max_abs_weight)) * scale,
        )
        submitted: list[str] = []
        refused: list[tuple[int, str]] = []
        if equity > 0:
            assert account.hyperliquid_rules is not None
            target_id = content_digest(
                {
                    "schema": "hyperliquid_target_v1",
                    "config_digest": self._config.digest,
                    "event_digest": self._tape.event_digests[offset],
                    "before_digest": before_digest,
                    "weights": list(weights),
                    "holds": list(holds),
                    "terminal": terminal,
                }
            )
            for i, p in enumerate(positions):
                if i in holds:
                    continue
                lot = account.hyperliquid_rules.assets[i].lot_size
                raw = exact_quantity(weights[i]) * equity / p.mark_price
                # Target inventory, not delta, is rounded toward zero.
                target = (1 if raw >= 0 else -1) * (abs(raw) // lot) * lot
                delta = amount(target - p.quantity, "target order quantity")
                if not delta:
                    continue
                projected = float(delta)
                if exact_quantity(projected) != delta:
                    raise ValueError(
                        "target lot quantity cannot be represented exactly"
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
                    submission_reference_price=float(p.mark_price),
                    decision_equity=float(equity),
                    reduce_only=_is_reduction(p.quantity, delta),
                )
                try:
                    account = account.reserve(
                        intent,
                        price_ceiling=p.mark_price
                        * (1 + self._config.price_buffer_rate),
                        fee_rate_ceiling=self._config.fee_rate_ceiling,
                    )
                except FuturesAdmissionError as error:
                    refused.append((i, error.code))
                else:
                    submitted.append(intent.order_id)
        event = advance_hyperliquid_event(
            account,
            self._tape.events[offset + 1],
            expected_event_digest=self._tape.event_digests[offset + 1],
            fill_limits=limits,
        )
        if event.after.order_book.active_orders:
            raise RuntimeError("IOC session retained active orders")
        return HyperliquidSessionTransition(
            "terminal_settlement" if terminal else "actor_action",
            before_digest,
            weights,
            holds,
            constrained.reasons,
            tuple(submitted),
            tuple(refused),
            event,
        )

    def step(self, targets: tuple[float | None, ...]) -> HyperliquidSessionStep:
        if self._terminated or self._offset >= self._agent_stop:
            raise RuntimeError("product session is not accepting actor actions")
        if (
            type(targets) is not tuple
            or len(targets) != len(self._account.account.positions)
            or any(
                v is not None
                and (type(v) is not float or not np.isfinite(v) or abs(v) > 10)
                for v in targets
            )
        ):
            raise ValueError("invalid numeric product target vector")
        account, offset, peak, drawdown = (
            self._account,
            self._offset,
            self._peak,
            self._drawdown,
        )
        before_equity = account.account.equity_quote
        transitions: list[HyperliquidSessionTransition] = []
        terminal = False
        while offset < len(self._tape.events) - 1:
            t = self._advance_one(
                account,
                offset,
                drawdown,
                (0.0,) * len(targets) if terminal else targets,
                terminal=terminal,
            )
            transitions.append(t)
            account = t.event.after
            offset += 1
            equity = account.account.equity_quote
            peak = max(peak, equity)
            drawdown = max(drawdown, min(Fraction(1), (peak - equity) / peak))
            if equity <= 0 and self._flat(account):
                break
            if offset >= self._agent_stop or equity <= 0 or terminal:
                terminal = True
                continue
            break
        done = offset == len(self._tape.events) - 1 or (
            account.account.equity_quote <= 0 and self._flat(account)
        )
        complete = done and self._flat(account)
        reward = amount(
            (account.account.equity_quote - before_equity)
            / self._config.initial_wallet,
            "session reward",
        )
        result = HyperliquidSessionStep(
            self._tape.digest,
            self._config.digest,
            targets,
            account,
            tuple(transitions),
            reward,
            peak,
            drawdown,
            done,
            complete,
            complete,
        )
        _ = result.digest
        self._account, self._offset, self._peak, self._drawdown, self._terminated = (
            account,
            offset,
            peak,
            drawdown,
            done,
        )
        return result
