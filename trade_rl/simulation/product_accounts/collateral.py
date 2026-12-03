"""Exact owned non-quote collateral for a single-settlement-currency account.

Price and capacity observations are caller-pinned local inputs. Eligible
margin is not settlement cash. This is not Hyperliquid portfolio margin,
a lending market, or automatic collateral liquidation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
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


def _pin(value: str, field: str) -> None:
    if type(value) is not str or value == "0" * 64:
        raise ValueError(f"{field} requires native non-null digest")
    require_sha256(value, field=field)


@dataclass(frozen=True, slots=True)
class CollateralAssetRule:
    asset: str
    initial_units: Fraction
    initial_ratio: Fraction
    maintenance_ratio: Fraction
    max_eligible_units: Fraction

    def __post_init__(self) -> None:
        symbol(self.asset)
        amount(self.initial_units, "initial collateral units", nonnegative=True)
        amount(self.max_eligible_units, "eligible collateral cap", nonnegative=True)
        amount(self.initial_ratio, "initial collateral ratio", nonnegative=True)
        amount(self.maintenance_ratio, "maintenance collateral ratio", nonnegative=True)
        if not self.initial_ratio <= self.maintenance_ratio <= ONE:
            raise ValueError(
                "collateral ratios must satisfy 0 <= initial <= maintenance <= 1"
            )

    def payload(self) -> dict[str, object]:
        return {
            "asset": self.asset,
            "initial_units": str(self.initial_units),
            "initial_ratio": str(self.initial_ratio),
            "maintenance_ratio": str(self.maintenance_ratio),
            "max_eligible_units": str(self.max_eligible_units),
        }

    @classmethod
    def from_payload(cls, value: object) -> CollateralAssetRule:
        p = record(
            value,
            {
                "asset",
                "initial_units",
                "initial_ratio",
                "maintenance_ratio",
                "max_eligible_units",
            },
            field="collateral asset rule",
        )
        return cls(
            symbol(p["asset"]),
            *(
                fraction(p[k], k)
                for k in (
                    "initial_units",
                    "initial_ratio",
                    "maintenance_ratio",
                    "max_eligible_units",
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class CollateralPolicy:
    dataset_id: str
    quote_currency: str
    source_digest: str
    assets: tuple[CollateralAssetRule, ...]

    def __post_init__(self) -> None:
        _pin(self.dataset_id, "collateral Dataset")
        _pin(self.source_digest, "collateral policy source")
        symbol(self.quote_currency)
        roster(self.assets, CollateralAssetRule, field="collateral asset rules")
        names = self.symbols
        if self.quote_currency in names or len(set(names)) != len(names):
            raise ValueError("non-quote collateral roster must be unique")
        if not any(a.initial_units for a in self.assets):
            raise ValueError(
                "multi-collateral mode requires some owned initial inventory"
            )

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(a.asset for a in self.assets)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_owned_collateral_policy_v1",
            "dataset_id": self.dataset_id,
            "quote_currency": self.quote_currency,
            "source_digest": self.source_digest,
            "assets": [a.payload() for a in self.assets],
            "valuation": "gross_market_equity_separate_capped_initial_and_maintenance_credit",
            "conversion": "owned_units_and_quote_cash_only_explicit_observed_side_price_capacity_fee",
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object, *, expected_digest: str) -> CollateralPolicy:
        p = record(
            value,
            {
                "schema",
                "dataset_id",
                "quote_currency",
                "source_digest",
                "assets",
                "valuation",
                "conversion",
            },
            field="collateral policy",
        )
        policy = cls(
            p["dataset_id"],
            symbol(p["quote_currency"]),
            p["source_digest"],
            tuple(
                CollateralAssetRule.from_payload(a)
                for a in rows(p["assets"], field="collateral policy assets")
            ),
        )
        require_payload(policy.payload(), value, expected_digest)
        return policy


@dataclass(frozen=True, slots=True)
class CollateralPrice:
    asset: str
    mark_quote: Fraction
    buy_quote: Fraction
    sell_quote: Fraction
    executable_units: Fraction
    fee_rate: Fraction

    def __post_init__(self) -> None:
        symbol(self.asset)
        for price in (self.mark_quote, self.buy_quote, self.sell_quote):
            amount(price, "collateral price in settlement quote", positive=True)
        if not self.sell_quote <= self.mark_quote <= self.buy_quote:
            raise ValueError("collateral conversion prices must bracket mark")
        amount(
            self.executable_units, "collateral conversion capacity", nonnegative=True
        )
        amount(self.fee_rate, "collateral conversion fee rate", nonnegative=True)
        if self.fee_rate > ONE:
            raise ValueError("collateral conversion fee exceeds proceeds")

    def payload(self) -> dict[str, object]:
        return {
            "asset": self.asset,
            **{
                name: str(getattr(self, name))
                for name in (
                    "mark_quote",
                    "buy_quote",
                    "sell_quote",
                    "executable_units",
                    "fee_rate",
                )
            },
        }

    @classmethod
    def from_payload(cls, value: object) -> CollateralPrice:
        fields = (
            "mark_quote",
            "buy_quote",
            "sell_quote",
            "executable_units",
            "fee_rate",
        )
        p = record(value, {"asset", *fields}, field="collateral price")
        return cls(symbol(p["asset"]), *(fraction(p[k], k) for k in fields))


@dataclass(frozen=True, slots=True)
class CollateralMarketObservation:
    policy_digest: str
    dataset_id: str
    index: int
    source_digest: str
    prices: tuple[CollateralPrice, ...]

    def __post_init__(self) -> None:
        _pin(self.policy_digest, "collateral policy")
        _pin(self.dataset_id, "collateral Dataset")
        _pin(self.source_digest, "collateral observation source")
        revision(self.index)
        roster(self.prices, CollateralPrice, field="collateral price roster")
        if len({p.asset for p in self.prices}) != len(self.prices):
            raise ValueError("duplicate collateral observation asset")

    def require(self, policy: CollateralPolicy, expected_digest: str) -> None:
        _pin(expected_digest, "collateral observation")
        if (
            type(policy) is not CollateralPolicy
            or self.digest != expected_digest
            or self.dataset_id != policy.dataset_id
            or self.policy_digest != policy.digest
            or tuple(p.asset for p in self.prices) != policy.symbols
        ):
            raise ValueError(
                "collateral observation policy, Dataset, roster or digest differs"
            )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_collateral_market_observation_v1",
            "policy_digest": self.policy_digest,
            "dataset_id": self.dataset_id,
            "index": self.index,
            "source_digest": self.source_digest,
            "prices": [p.payload() for p in self.prices],
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> CollateralMarketObservation:
        p = record(
            value,
            {
                "schema",
                "policy_digest",
                "dataset_id",
                "index",
                "source_digest",
                "prices",
            },
            field="collateral observation",
        )
        observation = cls(
            p["policy_digest"],
            p["dataset_id"],
            revision(p["index"]),
            p["source_digest"],
            tuple(
                CollateralPrice.from_payload(x)
                for x in rows(p["prices"], field="collateral prices")
            ),
        )
        require_payload(observation.payload(), value, expected_digest)
        return observation


@dataclass(frozen=True, slots=True)
class CollateralInventory:
    policy: CollateralPolicy
    initial_observation: CollateralMarketObservation
    observation: CollateralMarketObservation
    quantities: tuple[Fraction, ...]
    used_capacity_units: tuple[Fraction, ...]
    gross_conversion_cash_quote: Fraction = ZERO
    conversion_fees_quote: Fraction = ZERO

    def __post_init__(self) -> None:
        if type(self.policy) is not CollateralPolicy or any(
            type(o) is not CollateralMarketObservation
            for o in (self.initial_observation, self.observation)
        ):
            raise ValueError("native collateral policy and observations required")
        self.initial_observation.require(self.policy, self.initial_observation.digest)
        self.observation.require(self.policy, self.observation.digest)
        if self.observation.index < self.initial_observation.index or (
            self.observation.index == self.initial_observation.index
            and self.observation != self.initial_observation
        ):
            raise ValueError(
                "collateral observation precedes or conflicts with initial mark"
            )
        if any(
            type(v) is not tuple or len(v) != len(self.policy.assets)
            for v in (self.quantities, self.used_capacity_units)
        ):
            raise ValueError("collateral units/capacity roster differs")
        for q, u, p in zip(
            self.quantities,
            self.used_capacity_units,
            self.observation.prices,
            strict=True,
        ):
            amount(q, "owned collateral units", nonnegative=True)
            amount(u, "consumed collateral capacity", nonnegative=True)
            if u > p.executable_units:
                raise ValueError("collateral capacity exceeded")
        amount(self.gross_conversion_cash_quote, "gross conversion cash flow")
        amount(self.conversion_fees_quote, "conversion fees", nonnegative=True)
        if self.observation.index == self.initial_observation.index:
            if any(
                abs(q - r.initial_units) > u
                for q, r, u in zip(
                    self.quantities,
                    self.policy.assets,
                    self.used_capacity_units,
                    strict=True,
                )
            ):
                raise ValueError(
                    "initial mark collateral inventory exceeds observed turnover"
                )
            # On the opening observation, total buy/sell units are uniquely
            # determined by net inventory change and consumed turnover.
            gross = fees = ZERO
            for q, r, u, price in zip(
                self.quantities,
                self.policy.assets,
                self.used_capacity_units,
                self.observation.prices,
                strict=True,
            ):
                bought = (u + q - r.initial_units) / 2
                sold = (u - q + r.initial_units) / 2
                gross += sold * price.sell_quote - bought * price.buy_quote
                fees += (
                    sold * price.sell_quote + bought * price.buy_quote
                ) * price.fee_rate
            if (
                gross != self.gross_conversion_cash_quote
                or fees != self.conversion_fees_quote
            ):
                raise ValueError(
                    "initial collateral conversion cash or fees do not reconcile"
                )
        _ = self.initial_market_value_quote
        _ = self.market_value_quote
        _ = self.initial_credit_quote
        _ = self.maintenance_credit_quote
        _ = self.net_conversion_cash_quote

    @classmethod
    def open(
        cls,
        policy: CollateralPolicy,
        observation: CollateralMarketObservation,
        *,
        expected_policy_digest: str,
        expected_observation_digest: str,
    ) -> CollateralInventory:
        _pin(expected_policy_digest, "collateral policy")
        if (
            type(policy) is not CollateralPolicy
            or policy.digest != expected_policy_digest
            or type(observation) is not CollateralMarketObservation
        ):
            raise ValueError("collateral opening policy or observation differs")
        observation.require(policy, expected_observation_digest)
        return cls(
            policy,
            observation,
            observation,
            tuple(a.initial_units for a in policy.assets),
            (ZERO,) * len(policy.assets),
        )

    @property
    def initial_market_value_quote(self) -> Fraction:
        return amount(
            sum(
                (
                    r.initial_units * p.mark_quote
                    for r, p in zip(
                        self.policy.assets, self.initial_observation.prices, strict=True
                    )
                ),
                ZERO,
            ),
            "original collateral value",
            positive=True,
        )

    @property
    def market_value_quote(self) -> Fraction:
        return amount(
            sum(
                (
                    q * p.mark_quote
                    for q, p in zip(
                        self.quantities, self.observation.prices, strict=True
                    )
                ),
                ZERO,
            ),
            "collateral market value",
            nonnegative=True,
        )

    def _credit(self, *, maintenance: bool) -> Fraction:
        return amount(
            sum(
                (
                    min(q, r.max_eligible_units)
                    * p.mark_quote
                    * (r.maintenance_ratio if maintenance else r.initial_ratio)
                    for q, r, p in zip(
                        self.quantities,
                        self.policy.assets,
                        self.observation.prices,
                        strict=True,
                    )
                ),
                ZERO,
            ),
            "eligible collateral value",
            nonnegative=True,
        )

    @property
    def initial_credit_quote(self) -> Fraction:
        return self._credit(maintenance=False)

    @property
    def maintenance_credit_quote(self) -> Fraction:
        return self._credit(maintenance=True)

    @property
    def net_conversion_cash_quote(self) -> Fraction:
        return amount(
            self.gross_conversion_cash_quote - self.conversion_fees_quote,
            "net collateral conversion cash",
        )

    def mark(
        self, observation: CollateralMarketObservation, *, expected_digest: str
    ) -> CollateralInventory:
        if type(observation) is not CollateralMarketObservation:
            raise ValueError("mark requires native collateral observation")
        observation.require(self.policy, expected_digest)
        if observation.index <= self.observation.index:
            raise ValueError("collateral observation index must advance")
        return replace(
            self,
            observation=observation,
            used_capacity_units=(ZERO,) * len(self.quantities),
        )

    def _convert(
        self, asset: str, quantity: Fraction
    ) -> tuple[CollateralInventory, Fraction, Fraction]:
        symbol(asset)
        amount(quantity, "signed collateral conversion units")
        if not quantity or asset not in self.policy.symbols:
            raise ValueError("unknown asset or zero conversion")
        i = self.policy.symbols.index(asset)
        price = self.observation.prices[i]
        units = list(self.quantities)
        used = list(self.used_capacity_units)
        units[i] += quantity
        used[i] += abs(quantity)
        if units[i] < ZERO or used[i] > price.executable_units:
            raise ValueError("conversion exceeds owned inventory or remaining capacity")
        execution_price = price.buy_quote if quantity > ZERO else price.sell_quote
        gross = amount(-quantity * execution_price, "conversion gross quote cash")
        fee = amount(
            abs(gross) * price.fee_rate, "conversion quote fee", nonnegative=True
        )
        return (
            replace(
                self,
                quantities=tuple(units),
                used_capacity_units=tuple(used),
                gross_conversion_cash_quote=amount(
                    self.gross_conversion_cash_quote + gross,
                    "cumulative gross conversion cash",
                ),
                conversion_fees_quote=amount(
                    self.conversion_fees_quote + fee,
                    "cumulative conversion fees",
                    nonnegative=True,
                ),
            ),
            execution_price,
            fee,
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_owned_collateral_inventory_v1",
            "policy": self.policy.payload(),
            "policy_digest": self.policy.digest,
            "initial_observation": self.initial_observation.payload(),
            "initial_observation_digest": self.initial_observation.digest,
            "observation": self.observation.payload(),
            "observation_digest": self.observation.digest,
            "quantities": [str(v) for v in self.quantities],
            "used_capacity_units": [str(v) for v in self.used_capacity_units],
            "gross_conversion_cash_quote": str(self.gross_conversion_cash_quote),
            "conversion_fees_quote": str(self.conversion_fees_quote),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> CollateralInventory:
        p = record(
            value,
            {
                "schema",
                "policy",
                "policy_digest",
                "initial_observation",
                "initial_observation_digest",
                "observation",
                "observation_digest",
                "quantities",
                "used_capacity_units",
                "gross_conversion_cash_quote",
                "conversion_fees_quote",
            },
            field="collateral inventory",
        )
        state = cls(
            CollateralPolicy.from_payload(
                p["policy"], expected_digest=p["policy_digest"]
            ),
            CollateralMarketObservation.from_payload(
                p["initial_observation"],
                expected_digest=p["initial_observation_digest"],
            ),
            CollateralMarketObservation.from_payload(
                p["observation"], expected_digest=p["observation_digest"]
            ),
            tuple(
                fraction(v, "owned collateral units")
                for v in rows(p["quantities"], field="collateral quantities")
            ),
            tuple(
                fraction(v, "used collateral capacity")
                for v in rows(p["used_capacity_units"], field="collateral capacity")
            ),
            fraction(p["gross_conversion_cash_quote"], "gross conversion cash"),
            fraction(p["conversion_fees_quote"], "conversion fees"),
        )
        require_payload(state.payload(), value, expected_digest)
        return state
