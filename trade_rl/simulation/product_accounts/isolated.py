"""Explicit mixed cross/isolated collateral partitions for local USDC perps.

Each scope owns an existing FuturesMarginAccount, with the native FuturesAccount
as its only monetary ledger. Transfers move equity between scopes, not through
PnL or fees. This is an explicitly prefunded local model, not venue allocation
or backstop simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderIntent
from trade_rl.simulation.product_accounts._values import (
    ONE,
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
    rows,
    symbol,
)
from trade_rl.simulation.product_accounts.event import HyperliquidMarketEvent, _digest
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.hyperliquid import HOUR_NS, HyperliquidRules
from trade_rl.simulation.product_accounts.reservation import (
    FuturesAdmissionError,
    FuturesMarginAccount,
)


@dataclass(frozen=True, slots=True)
class HyperliquidCollateralPolicy:
    """Fix the full standard-perp rules, capital and scope roster before opening."""

    rules: HyperliquidRules
    dataset_id: str
    initial_quote: Fraction
    selected_leverages: tuple[int, ...]
    isolated_allocations: tuple[tuple[str, Fraction], ...]

    def __post_init__(self) -> None:
        if type(self.rules) is not HyperliquidRules:
            raise ValueError("partition policy requires native Hyperliquid rules")
        _digest(self.dataset_id, "partition dataset")
        amount(self.initial_quote, "partition initial quote", positive=True)
        names = self.symbols
        if (
            type(self.selected_leverages) is not tuple
            or len(self.selected_leverages) != len(names)
            or any(
                type(v) is not int or not 1 <= v <= min(10, a.tiers[0].max_leverage)
                for v, a in zip(self.selected_leverages, self.rules.assets, strict=True)
            )
            or type(self.isolated_allocations) is not tuple
            or not 1 <= len(self.isolated_allocations) <= len(names)
            or any(
                type(row) is not tuple or len(row) != 2
                for row in self.isolated_allocations
            )
        ):
            raise ValueError(
                "partition policy requires explicit isolated allocation and leverage roster"
            )
        isolated = tuple(symbol(name) for name, _ in self.isolated_allocations)
        if isolated != tuple(name for name in names if name in isolated):
            raise ValueError("isolated allocation must be unique and in rule order")
        for _, value in self.isolated_allocations:
            amount(value, "initial isolated collateral", positive=True)
        remaining = amount(
            self.initial_quote - sum((q for _, q in self.isolated_allocations), ZERO),
            "unassigned initial collateral",
            nonnegative=True,
        )
        if self.cross_symbols and remaining <= ZERO:
            raise ValueError("cross scope requires positive initial capital")
        # All initial scope denominators are positive and immutable. The
        # global objective always uses initial_quote, not a child reward.

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.rules.assets)

    @property
    def cross_symbols(self) -> tuple[str, ...]:
        allocated = {name for name, _ in self.isolated_allocations}
        return tuple(name for name in self.symbols if name not in allocated)

    @property
    def scope_symbols(self) -> tuple[tuple[str, ...], ...]:
        return ((self.cross_symbols,) if self.cross_symbols else ()) + tuple(
            (name,) for name, _ in self.isolated_allocations
        )

    @property
    def scope_ids(self) -> tuple[str, ...]:
        return (("cross",) if self.cross_symbols else ()) + tuple(
            "isolated:" + name for name, _ in self.isolated_allocations
        )

    @property
    def initial_allocations(self) -> tuple[Fraction, ...]:
        values = tuple(q for _, q in self.isolated_allocations)
        return (
            (self.initial_quote - sum(values, ZERO),) if self.cross_symbols else ()
        ) + values

    def contracts_for(self, names: tuple[str, ...]) -> tuple[LinearContract, ...]:
        return tuple(
            LinearContract(
                name,
                ONE,
                Fraction(self.selected_leverages[self.symbols.index(name)]),
                Fraction(self.selected_leverages[self.symbols.index(name)]),
                Fraction(1, 2 * self.rules.asset(name).tiers[0].max_leverage),
            )
            for name in names
        )

    def rules_for(self, names: tuple[str, ...]) -> HyperliquidRules:
        return replace(
            self.rules, assets=tuple(self.rules.asset(name) for name in names)
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_collateral_partition_policy_v1",
            "dataset_id": self.dataset_id,
            "rules_digest": self.rules.digest,
            "initial_quote": str(self.initial_quote),
            "selected_leverages": list(self.selected_leverages),
            "isolated_allocations": [
                {"symbol": name, "initial_quote": str(q)}
                for name, q in self.isolated_allocations
            ],
            "transfer": "explicit_scope_equity_minus_max_initial_or_tenth_notional_and_reserves",
            "allocation": "prefunded_static_scope_roster_no_automatic_transfer",
            "liquidation": "existing_local_book_model_once_per_scope_per_mark_no_backstop",
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def require_partition_event(
    policy: HyperliquidCollateralPolicy,
    event: HyperliquidMarketEvent,
    expected_digest: str,
) -> None:
    _digest(expected_digest, "partition event")
    if (
        type(event) is not HyperliquidMarketEvent
        or event.digest != expected_digest
        or event.dataset_id != policy.dataset_id
        or event.rules_digest != policy.rules.digest
        or tuple(r.symbol for r in event.rows) != policy.symbols
    ):
        raise ValueError("partition event identity or roster differs")
    policy.rules._require_time(event.timestamp_ns)


@dataclass(frozen=True, slots=True)
class HyperliquidCollateralPortfolio:
    policy: HyperliquidCollateralPolicy
    scopes: tuple[FuturesMarginAccount, ...]

    def __post_init__(self) -> None:
        if type(self.policy) is not HyperliquidCollateralPolicy:
            raise ValueError("partition account requires native policy")
        if type(self.scopes) is not tuple or len(self.scopes) != len(
            self.policy.scope_ids
        ):
            raise ValueError("partition scope roster differs")
        for name, names, initial, state in zip(
            self.policy.scope_ids,
            self.policy.scope_symbols,
            self.policy.initial_allocations,
            self.scopes,
            strict=True,
        ):
            mode = "cross" if name == "cross" else "isolated"
            if (
                type(state) is not FuturesMarginAccount
                or state.dataset_id != self.policy.dataset_id
                or state.hyperliquid_rules != self.policy.rules_for(names)
                or state.account.quote_currency != "USDC"
                or state.account.collateral_scope != mode
                or state.account.initial_wallet_quote != initial
                or tuple(p.contract for p in state.account.positions)
                != self.policy.contracts_for(names)
                or state.mark_index != self.scopes[0].mark_index
                or state.mark_time_ns != self.scopes[0].mark_time_ns
                or bool(state.funded_symbols) != bool(self.scopes[0].funded_symbols)
            ):
                raise ValueError(
                    "partition scope identity, allocation or clock differs"
                )
        if self.mark_time_ns % HOUR_NS == 0 and not self.scopes[0].funded_symbols:
            raise ValueError("partition hourly state requires complete funding")
        transfers = sum(
            (s.account.net_collateral_transfers_quote for s in self.scopes), ZERO
        )
        if self.policy.cross_symbols and transfers != ZERO:
            raise ValueError("cross/isolated transfers must conserve collateral")
        amount(self.unallocated_quote, "unallocated quote", nonnegative=True)
        _ = self.wallet_quote
        _ = self.equity_quote

    @classmethod
    def open(
        cls,
        policy: HyperliquidCollateralPolicy,
        event: HyperliquidMarketEvent,
        *,
        expected_policy_digest: str,
        expected_event_digest: str,
    ) -> HyperliquidCollateralPortfolio:
        _digest(expected_policy_digest, "partition policy")
        if (
            type(policy) is not HyperliquidCollateralPolicy
            or policy.digest != expected_policy_digest
        ):
            raise ValueError("partition policy digest differs")
        require_partition_event(policy, event, expected_event_digest)
        scopes = []
        for key, names, initial in zip(
            policy.scope_ids,
            policy.scope_symbols,
            policy.initial_allocations,
            strict=True,
        ):
            account = FuturesAccount.open(
                "USDC",
                initial,
                policy.contracts_for(names),
                tuple(r.mark_price for r in event.rows if r.symbol in names),
                collateral_scope="cross" if key == "cross" else "isolated",
            )
            scope = FuturesMarginAccount.open(
                account,
                dataset_id=policy.dataset_id,
                mark_index=event.index,
                mark_time_ns=event.timestamp_ns,
                hyperliquid_rules=policy.rules_for(names),
            )
            if event.funding:
                scope = scope.fund_hyperliquid_hour(
                    tuple(f for f in event.funding if f.symbol in names)
                )
            scopes.append(scope)
        return cls(policy, tuple(scopes))

    @property
    def mark_index(self) -> int:
        return self.scopes[0].mark_index

    @property
    def mark_time_ns(self) -> int:
        stamp = self.scopes[0].mark_time_ns
        assert stamp is not None
        return stamp

    @property
    def unallocated_quote(self) -> Fraction:
        return amount(
            self.policy.initial_quote
            - sum(
                (
                    s.account.initial_wallet_quote
                    + s.account.net_collateral_transfers_quote
                    for s in self.scopes
                ),
                ZERO,
            ),
            "unallocated collateral",
            nonnegative=True,
        )

    @property
    def wallet_quote(self) -> Fraction:
        return amount(
            self.unallocated_quote
            + sum((s.account.wallet_quote for s in self.scopes), ZERO),
            "partition wallet",
        )

    @property
    def equity_quote(self) -> Fraction:
        return amount(
            self.unallocated_quote
            + sum((s.account.equity_quote for s in self.scopes), ZERO),
            "partition marked equity",
        )

    @property
    def realized_debt_quote(self) -> Fraction:
        # Do not net a flat compartment's deficit with another's positive cash.
        return amount(
            sum(
                (
                    max(ZERO, -s.account.wallet_quote)
                    for s in self.scopes
                    if not s.margin.gross_notional_quote
                ),
                ZERO,
            ),
            "flat scope debt",
            nonnegative=True,
        )

    def _scope_index(self, name: str) -> int:
        symbol(name)
        for i, names in enumerate(self.policy.scope_symbols):
            if name in names:
                return i
        raise ValueError("unknown partition symbol")

    def scope_for_symbol(self, name: str) -> FuturesMarginAccount:
        return self.scopes[self._scope_index(name)]

    def _replace_scope(
        self, i: int, scope: FuturesMarginAccount
    ) -> HyperliquidCollateralPortfolio:
        updated = list(self.scopes)
        updated[i] = scope
        return replace(self, scopes=tuple(updated))

    def reserve(
        self,
        name: str,
        intent: OrderIntent,
        *,
        price_ceiling: Fraction,
        fee_rate_ceiling: Fraction,
    ) -> HyperliquidCollateralPortfolio:
        i = self._scope_index(name)
        scope = self.scopes[i]
        if type(
            intent
        ) is not OrderIntent or intent.symbol_index != scope.account._index(name):
            raise ValueError("reservation symbol differs from compartment")
        return self._replace_scope(
            i,
            scope.reserve(
                intent, price_ceiling=price_ceiling, fee_rate_ceiling=fee_rate_ceiling
            ),
        )

    def cancel(
        self, name: str, order_id: str, *, processing_index: int
    ) -> HyperliquidCollateralPortfolio:
        i = self._scope_index(name)
        scope = self.scopes[i]
        order, _ = scope._active(order_id)
        if order.intent.symbol_index != scope.account._index(name):
            raise ValueError("cancellation symbol differs from compartment")
        return self._replace_scope(
            i, scope.cancel(order_id, processing_index=processing_index)
        )

    @staticmethod
    def _change(scope: FuturesMarginAccount, delta: Fraction) -> FuturesMarginAccount:
        if delta < ZERO:
            margin = scope.margin
            required = max(
                margin.position_initial_quote, margin.gross_notional_quote / 10
            )
            available = max(
                ZERO,
                margin.equity_quote
                - required
                - margin.reserved_initial_quote
                - margin.reserved_fee_quote,
            )
            if margin.maintenance_breached or -delta > available:
                raise FuturesAdmissionError(
                    "initial_margin", "insufficient transferable scope collateral"
                )
        account = scope.account
        return replace(
            scope,
            account=replace(
                account,
                net_collateral_transfers_quote=amount(
                    account.net_collateral_transfers_quote + delta, "scope transfers"
                ),
                revision=account.revision + 1,
            ),
        )

    def transfer(
        self, name: str, quantity_quote: Fraction, *, processing_index: int
    ) -> CollateralTransfer:
        """Positive funds isolated scope from cross/free; negative explicitly releases it."""
        if revision(processing_index) != self.mark_index:
            raise ValueError("collateral transfer must use current observed index")
        amount(quantity_quote, "signed collateral transfer")
        i = self._scope_index(name)
        if not quantity_quote or self.policy.scope_ids[i] != "isolated:" + name:
            raise ValueError("transfer requires a nonzero amount and isolated symbol")
        if self.mark_time_ns % HOUR_NS == 0 and not self.scopes[0].funded_symbols:
            raise ValueError("funding must finish before collateral transfer")
        updated = list(self.scopes)
        if self.policy.cross_symbols:
            updated[0] = self._change(updated[0], -quantity_quote)
        elif quantity_quote > self.unallocated_quote:
            raise FuturesAdmissionError(
                "initial_margin", "insufficient unallocated collateral"
            )
        updated[i] = self._change(updated[i], quantity_quote)
        after = replace(self, scopes=tuple(updated))
        if (
            after.equity_quote != self.equity_quote
            or after.wallet_quote != self.wallet_quote
        ):
            raise ValueError(
                "internal collateral transfer does not conserve equity and wallet"
            )
        return CollateralTransfer(
            self.digest,
            self.policy.digest,
            name,
            processing_index,
            quantity_quote,
            after,
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_collateral_portfolio_v1",
            "policy": self.policy.payload(),
            "policy_digest": self.policy.digest,
            "scopes": [
                {
                    "scope_id": key,
                    "state": state.payload(),
                    "state_digest": state.digest,
                }
                for key, state in zip(self.policy.scope_ids, self.scopes, strict=True)
            ],
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        policy: HyperliquidCollateralPolicy,
        expected_policy_digest: str,
        expected_digest: str,
    ) -> HyperliquidCollateralPortfolio:
        _digest(expected_policy_digest, "partition policy")
        _digest(expected_digest, "partition portfolio")
        p = record(
            value,
            {"schema", "policy", "policy_digest", "scopes"},
            field="collateral portfolio",
        )
        if (
            type(policy) is not HyperliquidCollateralPolicy
            or policy.digest != expected_policy_digest
            or p["policy_digest"] != expected_policy_digest
            or content_digest(p["policy"]) != expected_policy_digest
        ):
            raise ValueError("partition restore requires pinned policy")
        members = rows(p["scopes"], field="partition scopes")
        if len(members) != len(policy.scope_ids):
            raise ValueError("partition restore scope roster differs")
        scopes = []
        for member, key, names in zip(
            members, policy.scope_ids, policy.scope_symbols, strict=True
        ):
            row = record(
                member, {"scope_id", "state", "state_digest"}, field="partition scope"
            )
            if (
                row["scope_id"] != key
                or content_digest(row["state"]) != row["state_digest"]
            ):
                raise ValueError("partition scope identity or digest differs")
            scopes.append(
                FuturesMarginAccount.from_payload(
                    row["state"],
                    expected_digest=row["state_digest"],
                    hyperliquid_rules=policy.rules_for(names),
                )
            )
        result = cls(policy, tuple(scopes))
        require_payload(result.payload(), value, expected_digest)
        return result


@dataclass(frozen=True, slots=True)
class CollateralTransfer:
    before_digest: str
    policy_digest: str
    symbol: str
    processing_index: int
    quantity_quote: Fraction
    after: HyperliquidCollateralPortfolio

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_collateral_transfer_v1",
            "before_digest": self.before_digest,
            "policy_digest": self.policy_digest,
            "symbol": self.symbol,
            "processing_index": self.processing_index,
            "quantity_quote": str(self.quantity_quote),
            "after_digest": self.after.digest,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def verify_collateral_transfer(
    before: HyperliquidCollateralPortfolio, value: object, *, expected_digest: str
) -> CollateralTransfer:
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "policy_digest",
            "symbol",
            "processing_index",
            "quantity_quote",
            "after_digest",
        },
        field="collateral transfer",
    )
    result = before.transfer(
        symbol(p["symbol"]),
        fraction(p["quantity_quote"], "collateral transfer"),
        processing_index=revision(p["processing_index"]),
    )
    require_payload(result.payload(), value, expected_digest)
    return result
