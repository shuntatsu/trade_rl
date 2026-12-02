"""Pinned, offline rules for the standard USDC Hyperliquid perpetual DEX.

Rules are derived from caller-preserved public meta bytes, not live accounts.
The metadata hash authenticates content identity only, not venue provenance or
historical validity. This is a rule/target adapter, not a second wallet, an
order router, or evidence that a liquidation request was filled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from typing import Any, Literal

from trade_rl._validation import require_sha256
from trade_rl.artifacts.canonical import strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.margin import _progressive_margin_requirements
from trade_rl.simulation.product_accounts._values import ZERO, amount, revision

_MAX_META_BYTES = 4 * 1024 * 1024
_MAX_ROWS = 4096
_MAX_TIERS = 64
_COIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?\Z")
Network = Literal["mainnet", "testnet"]
HOUR_NS = 3_600_000_000_000


def _integer(value: object, name: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid Hyperliquid {name}")
    return value


def _network(value: object) -> None:
    if type(value) is not str or value not in ("mainnet", "testnet"):
        raise ValueError("invalid Hyperliquid network")


def _coin(value: object) -> str:
    if type(value) is not str or _COIN.fullmatch(value) is None:
        raise ValueError("invalid standard Hyperliquid asset name")
    return value


def _object(value: object, name: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(k) is not str for k in value):
        raise ValueError(f"invalid Hyperliquid {name} object")
    return value


def _rows(value: object, name: str, *, limit: int = _MAX_ROWS) -> list[Any]:
    if type(value) is not list or len(value) > limit:
        raise ValueError(f"invalid Hyperliquid {name} roster")
    return value


def _decimal(value: object) -> Fraction:
    if type(value) is not str or len(value) > 64 or _DECIMAL.fullmatch(value) is None:
        raise ValueError("Hyperliquid lowerBound must be a bounded decimal string")
    return amount(Fraction(value), "Hyperliquid lowerBound", nonnegative=True)


@dataclass(frozen=True, slots=True)
class HyperliquidFundingEvent:
    """A caller-supplied observed hourly rate, not an eight-hour rate."""

    dataset_id: str
    symbol: str
    timestamp_ns: int
    oracle_price: Fraction
    hourly_rate: Fraction

    def __post_init__(self) -> None:
        if type(self.dataset_id) is not str or self.dataset_id == "0" * 64:
            raise ValueError("Hyperliquid funding requires a dataset identity")
        require_sha256(self.dataset_id, field="Hyperliquid funding dataset")
        _coin(self.symbol)
        if revision(self.timestamp_ns) % HOUR_NS:
            raise ValueError(
                "Hyperliquid funding requires an exact UTC hourly boundary"
            )
        amount(self.oracle_price, "Hyperliquid funding oracle price", positive=True)
        amount(self.hourly_rate, "Hyperliquid hourly funding rate")
        if abs(self.hourly_rate) > Fraction(1, 200):
            raise ValueError("Hyperliquid hourly funding rate exceeds the declared cap")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_observed_hourly_funding_v1",
            "dataset_id": self.dataset_id,
            "symbol": self.symbol,
            "timestamp_ns": self.timestamp_ns,
            "oracle_price": str(self.oracle_price),
            "hourly_rate": str(self.hourly_rate),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class HyperliquidTier:
    lower_notional: Fraction
    max_leverage: int

    def __post_init__(self) -> None:
        amount(self.lower_notional, "Hyperliquid tier lower notional", nonnegative=True)
        _integer(self.max_leverage, "tier leverage", minimum=1, maximum=50)


def _validate_tiers(table_id: int, tiers: tuple[HyperliquidTier, ...]) -> None:
    if (
        type(tiers) is not tuple
        or not 1 <= len(tiers) <= _MAX_TIERS
        or any(type(t) is not HyperliquidTier for t in tiers)
        or tiers[0].lower_notional != 0
    ):
        raise ValueError("Hyperliquid tiers must begin at zero")
    for prev, current in zip(tiers, tiers[1:]):
        if (
            current.lower_notional <= prev.lower_notional
            or current.max_leverage > prev.max_leverage
        ):
            raise ValueError("Hyperliquid tier bounds or leverage are not monotone")
    if table_id < 50 and tiers != (HyperliquidTier(ZERO, table_id),):
        raise ValueError("Hyperliquid implicit margin table differs from its ID")


@dataclass(frozen=True, slots=True)
class HyperliquidAssetRule:
    name: str
    asset_id: int
    sz_decimals: int
    margin_table_id: int
    tiers: tuple[HyperliquidTier, ...]

    def __post_init__(self) -> None:
        _coin(self.name)
        _integer(self.asset_id, "asset ID", minimum=0, maximum=_MAX_ROWS - 1)
        _integer(self.sz_decimals, "size decimals", minimum=0, maximum=6)
        _integer(self.margin_table_id, "margin table ID", minimum=1, maximum=2**31 - 1)
        _validate_tiers(self.margin_table_id, self.tiers)

    @property
    def lot_size(self) -> Fraction:
        return Fraction(1, 10**self.sz_decimals)

    def _margin(self, notional: Fraction, selected_leverage: int) -> HyperliquidMargin:
        leverage = _integer(
            selected_leverage,
            "selected leverage",
            minimum=1,
            maximum=self.tiers[0].max_leverage,
        )
        cap = self.tiers[0].max_leverage
        # At a tier boundary use the more restrictive cap until the exact
        # venue admission boundary has been certified. Maintenance is continuous.
        for tier in self.tiers[1:]:
            if notional >= tier.lower_notional:
                cap = tier.max_leverage
        initial, maintenance = _progressive_margin_requirements(
            notional,
            (
                (
                    self.tiers[i + 1].lower_notional
                    if i + 1 < len(self.tiers)
                    else None,
                    Fraction(1, leverage),
                    Fraction(1, 2 * tier.max_leverage),
                )
                for i, tier in enumerate(self.tiers)
            ),
        )
        return HyperliquidMargin(
            amount(initial, "Hyperliquid initial USDC", nonnegative=True),
            amount(maintenance, "Hyperliquid maintenance USDC", nonnegative=True),
            cap,
            leverage <= cap,
        )

    def payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "asset_id": self.asset_id,
            "sz_decimals": self.sz_decimals,
            "margin_table_id": self.margin_table_id,
            "tiers": [
                {
                    "lower_notional": str(t.lower_notional),
                    "max_leverage": t.max_leverage,
                }
                for t in self.tiers
            ],
        }


@dataclass(frozen=True, slots=True)
class HyperliquidMargin:
    initial_usdc: Fraction
    maintenance_usdc: Fraction
    max_leverage: int
    leverage_permitted: bool


@dataclass(frozen=True, slots=True)
class HyperliquidLiquidationTarget:
    """Raw signed order target, never a fill or a backstop transfer."""

    requested_quantity: Fraction
    partial: bool
    lot_aligned: bool
    backstop_threshold_crossed: bool
    clearance_fee_usdc: Fraction = ZERO


@dataclass(frozen=True, slots=True)
class HyperliquidRules:
    network: Network
    source_sha256: str
    observed_at_ns: int
    valid_until_ns: int
    assets: tuple[HyperliquidAssetRule, ...]

    def __post_init__(self) -> None:
        _network(self.network)
        if type(self.source_sha256) is not str or self.source_sha256 == "0" * 64:
            raise ValueError("invalid Hyperliquid source digest")
        require_sha256(self.source_sha256, field="Hyperliquid source SHA-256")
        revision(self.observed_at_ns)
        revision(self.valid_until_ns)
        if self.observed_at_ns >= self.valid_until_ns:
            raise ValueError("Hyperliquid metadata validity interval is empty")
        if (
            type(self.assets) is not tuple
            or not 1 <= len(self.assets) <= _MAX_ROWS
            or any(type(a) is not HyperliquidAssetRule for a in self.assets)
            or len({a.name for a in self.assets}) != len(self.assets)
            or len({a.asset_id for a in self.assets}) != len(self.assets)
        ):
            raise ValueError("invalid selected Hyperliquid asset roster")

    @classmethod
    def from_meta_bytes(
        cls,
        raw: bytes,
        *,
        expected_sha256: str,
        network: Network,
        observed_at_ns: int,
        valid_until_ns: int,
        symbols: tuple[str, ...],
        dex: str = "",
    ) -> HyperliquidRules:
        if type(dex) is not str or dex != "":
            raise ValueError("only the standard Hyperliquid perp DEX is supported")
        if type(raw) is not bytes or not 0 < len(raw) <= _MAX_META_BYTES:
            raise ValueError("Hyperliquid meta exceeds the native byte contract")
        if (
            type(expected_sha256) is not str
            or sha256(raw).hexdigest() != expected_sha256
        ):
            raise ValueError("Hyperliquid metadata source digest mismatch")
        if type(symbols) is not tuple or not symbols or len(symbols) > _MAX_ROWS:
            raise ValueError("Hyperliquid requires an explicit native symbol roster")
        names = tuple(_coin(name) for name in symbols)
        if len(set(names)) != len(names):
            raise ValueError("duplicate selected Hyperliquid asset")
        try:
            meta = _object(strict_json_loads(raw.decode("utf-8")), "meta")
        except (UnicodeError, RecursionError) as error:
            raise ValueError("invalid Hyperliquid metadata JSON") from error
        # The standard DEX uses USDC. Older meta responses omit collateralToken.
        _integer(
            meta.get("collateralToken", 0), "collateral token", minimum=0, maximum=0
        )
        tables: dict[int, tuple[HyperliquidTier, ...]] = {}
        for row in _rows(meta.get("marginTables"), "margin tables"):
            if type(row) is not list or len(row) != 2:
                raise ValueError("invalid Hyperliquid margin table entry")
            ident = _integer(row[0], "margin table ID", minimum=1, maximum=2**31 - 1)
            if ident in tables:
                raise ValueError("duplicate Hyperliquid margin table")
            table = _object(row[1], "margin table")
            tiers = tuple(
                HyperliquidTier(
                    _decimal(t.get("lowerBound")),
                    _integer(
                        t.get("maxLeverage"), "tier leverage", minimum=1, maximum=50
                    ),
                )
                for t in (
                    _object(x, "tier")
                    for x in _rows(
                        table.get("marginTiers"), "margin tiers", limit=_MAX_TIERS
                    )
                )
            )
            _validate_tiers(ident, tiers)
            tables[ident] = tiers
        universe: dict[str, tuple[int, dict[str, Any]]] = {}
        for index, item in enumerate(_rows(meta.get("universe"), "universe")):
            asset = _object(item, "asset")
            name = _coin(asset.get("name"))
            if name in universe:
                raise ValueError("duplicate Hyperliquid universe asset")
            universe[name] = (index, asset)
        selected = []
        for name in names:
            if name not in universe:
                raise ValueError("selected Hyperliquid asset is absent")
            index, asset = universe[name]
            for flag in ("onlyIsolated", "isDelisted"):
                if type(asset.get(flag, False)) is not bool or asset.get(flag, False):
                    raise ValueError(
                        "unsupported isolated or delisted Hyperliquid asset"
                    )
            if (
                type(asset.get("marginMode", "normal")) is not str
                or asset.get("marginMode", "normal") != "normal"
            ):
                raise ValueError("unsupported Hyperliquid margin mode")
            decimals = _integer(
                asset.get("szDecimals"), "size decimals", minimum=0, maximum=6
            )
            maximum = _integer(
                asset.get("maxLeverage"), "asset leverage", minimum=1, maximum=50
            )
            # Do not guess a tier table from a missing reference, even for
            # older public examples that omit marginTableId.
            ident = _integer(
                asset.get("marginTableId"),
                "margin table ID",
                minimum=1,
                maximum=2**31 - 1,
            )
            if ident < 50:
                tiers = tables.get(ident, (HyperliquidTier(ZERO, ident),))
            else:
                if ident not in tables:
                    raise ValueError("unknown Hyperliquid margin table")
                tiers = tables[ident]
            if not tiers or tiers[0].max_leverage != maximum:
                raise ValueError("Hyperliquid asset leverage differs from margin table")
            selected.append(HyperliquidAssetRule(name, index, decimals, ident, tiers))
        return cls(
            network, expected_sha256, observed_at_ns, valid_until_ns, tuple(selected)
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_standard_usdc_perp_rules_v1",
            "network": self.network,
            "dex": "",
            "collateral": "USDC",
            "source_sha256": self.source_sha256,
            "observed_at_ns": self.observed_at_ns,
            "valid_until_ns": self.valid_until_ns,
            "boundary": "conservative_lower_bound_inclusive",
            "assets": [a.payload() for a in self.assets],
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    def _require_time(self, at_ns: int) -> None:
        if (
            type(at_ns) is not int
            or not self.observed_at_ns <= at_ns < self.valid_until_ns
        ):
            raise ValueError(
                "Hyperliquid rule time is outside the observed validity window"
            )

    def asset(self, name: str) -> HyperliquidAssetRule:
        _coin(name)
        for asset in self.assets:
            if asset.name == name:
                return asset
        raise ValueError("unknown selected Hyperliquid asset")

    def margin(
        self,
        name: str,
        *,
        signed_notional: Fraction,
        selected_leverage: int,
        at_ns: int,
    ) -> HyperliquidMargin:
        self._require_time(at_ns)
        amount(signed_notional, "Hyperliquid signed notional")
        return self.asset(name)._margin(abs(signed_notional), selected_leverage)

    def market_liquidation_target(
        self,
        name: str,
        *,
        signed_quantity: Fraction,
        mark_price: Fraction,
        cross_equity_usdc: Fraction,
        cross_maintenance_usdc: Fraction,
        observed_block_ms: int,
        prior_partial_block_ms: int | None,
    ) -> HyperliquidLiquidationTarget:
        """One theoretical requested amount at caller-observed account/mark state.

        The prior partial liquidation must be account-wide and from a prior
        block. Intra-block ordering, lot rounding, actual fills, normal fees,
        unsuccessful book attempts and vault transfers are outside this API.
        """
        revision(observed_block_ms)
        self._require_time(observed_block_ms * 1_000_000)
        asset = self.asset(name)
        amount(signed_quantity, "Hyperliquid position quantity")
        amount(mark_price, "Hyperliquid mark price", positive=True)
        amount(cross_equity_usdc, "Hyperliquid cross equity")
        amount(
            cross_maintenance_usdc, "Hyperliquid cross maintenance", nonnegative=True
        )
        if not signed_quantity or (signed_quantity / asset.lot_size).denominator != 1:
            raise ValueError("Hyperliquid position must be nonflat and lot aligned")
        notional = amount(
            abs(signed_quantity) * mark_price,
            "Hyperliquid liquidation notional",
            positive=True,
        )
        if cross_maintenance_usdc < asset._margin(notional, 1).maintenance_usdc:
            raise ValueError("Hyperliquid cross maintenance omits selected position")
        if (
            prior_partial_block_ms is not None
            and revision(prior_partial_block_ms) >= observed_block_ms
        ):
            raise ValueError(
                "prior partial liquidation must belong to an earlier block"
            )
        if cross_equity_usdc >= cross_maintenance_usdc:
            return HyperliquidLiquidationTarget(ZERO, False, True, False)
        threshold = 100_000 if self.network == "mainnet" else 10_000
        cooldown = (
            prior_partial_block_ms is not None
            and observed_block_ms - prior_partial_block_ms < 30_000
        )
        partial = notional > threshold and not cooldown
        target = -signed_quantity / 5 if partial else -signed_quantity
        return HyperliquidLiquidationTarget(
            target,
            partial,
            (target / asset.lot_size).denominator == 1,
            3 * cross_equity_usdc < 2 * cross_maintenance_usdc,
        )
