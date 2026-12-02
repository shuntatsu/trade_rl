"""Offline synthetic public-meta fixtures; no account or network activity."""

import json
from fractions import Fraction as F
from hashlib import sha256

import pytest


def _meta():
    return {
        "universe": [
            {"name": "BTC", "szDecimals": 5, "maxLeverage": 40, "marginTableId": 51},
            {"name": "kPEPE", "szDecimals": 0, "maxLeverage": 10, "marginTableId": 10},
            {
                "name": "ISO",
                "szDecimals": 2,
                "maxLeverage": 3,
                "marginTableId": 3,
                "marginMode": "noCross",
            },
            {
                "name": "OLD",
                "szDecimals": 2,
                "maxLeverage": 3,
                "marginTableId": 3,
                "isDelisted": True,
            },
        ],
        "marginTables": [
            [
                51,
                {
                    "description": "synthetic",
                    "marginTiers": [
                        {"lowerBound": "0.0", "maxLeverage": 40},
                        {"lowerBound": "150000000.0", "maxLeverage": 20},
                    ],
                },
            ]
        ],
        "collateralToken": 0,
    }


def _raw(meta=None):
    return json.dumps(_meta() if meta is None else meta).encode("utf-8")


def _rules(meta=None, **changes):
    from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidRules

    raw = _raw(meta)
    return HyperliquidRules.from_meta_bytes(
        raw,
        **(
            {
                "expected_sha256": sha256(raw).hexdigest(),
                "network": "mainnet",
                "observed_at_ns": 1_000_000_000,
                "valid_until_ns": 100_000_000_000,
                "symbols": ("BTC", "kPEPE"),
            }
            | changes
        ),
    )


def _margin(rules, notional, leverage, **changes):
    return rules.margin(
        "BTC",
        **(
            {
                "signed_notional": F(notional),
                "selected_leverage": leverage,
                "at_ns": 2_000_000_000,
            }
            | changes
        ),
    )


def test_metadata_identity_preserves_asset_id_case_and_lot():
    rules = _rules(symbols=("kPEPE", "BTC"))
    assert rules.asset("BTC").asset_id == 0
    assert rules.asset("BTC").lot_size == F(1, 100000)
    assert rules.asset("kPEPE").asset_id == 1
    assert rules.asset("kPEPE").lot_size == 1
    assert rules.source_sha256 == sha256(_raw()).hexdigest()
    assert rules.digest == _rules(symbols=("kPEPE", "BTC")).digest
    assert rules.digest != _rules().digest
    assert rules.digest != _rules(symbols=("kPEPE", "BTC"), network="testnet").digest
    with pytest.raises(ValueError):
        rules.asset("KPEPE")


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("notional", [149999999, 150000000, 150000001, 200000000])
def test_initial_is_uniform_selected_leverage_and_maintenance_is_exact_tiers(
    side, notional
):
    m = _margin(_rules(), side * notional, 10)
    n = F(notional)
    expected = min(n, F(150000000)) / 80 + max(n - 150000000, F(0)) / 40
    assert m.initial_usdc == n / 10
    assert m.maintenance_usdc == expected
    assert m.max_leverage == (40 if n < 150000000 else 20)
    assert m.leverage_permitted


def test_marked_exposure_above_leverage_cap_is_still_valued():
    r = _rules()
    snap = _margin(r, 200000000, 40)
    assert snap.initial_usdc == 5000000 and snap.maintenance_usdc == 3125000
    assert not snap.leverage_permitted
    assert _margin(r, 100000000, 40).leverage_permitted
    with pytest.raises(ValueError, match="leverage"):
        _margin(r, 100000000, 41)


def test_implicit_single_tier_and_max_leverage_ceiling():
    m = _rules().margin(
        "kPEPE", signed_notional=F(-100000), selected_leverage=5, at_ns=2_000_000_000
    )
    assert (
        m.initial_usdc == 20000 and m.maintenance_usdc == 5000 and m.max_leverage == 10
    )


@pytest.mark.parametrize(
    "change",
    [
        {"expected_sha256": "0" * 64},
        {"network": "wrong"},
        {"observed_at_ns": True},
        {"valid_until_ns": 1_000_000_000},
        {"symbols": ("BTC", "BTC")},
        {"symbols": ("ISO",)},
        {"symbols": ("OLD",)},
        {"symbols": ("UNKNOWN",)},
        {"dex": "xyz"},
    ],
)
def test_snapshot_refuses_unbound_or_unsupported_rules(change):
    with pytest.raises(ValueError):
        _rules(**change)


@pytest.mark.parametrize(
    "case",
    [
        "missing_id",
        "unknown_table",
        "dup_table",
        "bad_first",
        "descending_bounds",
        "increasing_leverage",
        "bool_leverage",
        "wrong_collateral",
        "unknown_mode",
        "duplicate_asset",
        "implicit_mismatch",
    ],
)
def test_malformed_meta_refuses_to_guess(case):
    m = _meta()
    asset = m["universe"][0]
    t = m["marginTables"][0][1]["marginTiers"]
    if case == "missing_id":
        del asset["marginTableId"]
    elif case == "unknown_table":
        asset["marginTableId"] = 99
    elif case == "dup_table":
        m["marginTables"].append(m["marginTables"][0])
    elif case == "bad_first":
        t[0]["lowerBound"] = "1"
    elif case == "descending_bounds":
        t[1]["lowerBound"] = "0"
    elif case == "increasing_leverage":
        t[1]["maxLeverage"] = 50
    elif case == "bool_leverage":
        asset["maxLeverage"] = True
    elif case == "wrong_collateral":
        m["collateralToken"] = 1
    elif case == "unknown_mode":
        asset["marginMode"] = "mystery"
    elif case == "duplicate_asset":
        m["universe"].append(asset.copy())
    elif case == "implicit_mismatch":
        m["universe"][1]["maxLeverage"] = 5
    with pytest.raises(ValueError):
        _rules(m)


@pytest.mark.parametrize("time", [999999999, 100000000000, True])
def test_stale_future_or_foreign_timestamp_rejected(time):
    with pytest.raises(ValueError, match="time"):
        _margin(_rules(), 1, 1, at_ns=time)


def _request(
    rules,
    *,
    quantity=F(2),
    price=F(60000),
    equity=F(1000),
    maintenance=F(3000),
    block=40000,
    previous=None,
):
    return rules.market_liquidation_target(
        "BTC",
        signed_quantity=quantity,
        mark_price=price,
        cross_equity_usdc=equity,
        cross_maintenance_usdc=maintenance,
        observed_block_ms=block,
        prior_partial_block_ms=previous,
    )


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("network,threshold", [("mainnet", 100000), ("testnet", 10000)])
def test_liquidation_request_threshold_and_direction(side, network, threshold):
    r = _rules(network=network)
    assert _request(r, quantity=F(side), price=F(threshold)).requested_quantity == -side
    large = _request(r, quantity=F(side * 2), price=F(threshold))
    assert large.requested_quantity == F(-side * 2, 5) and large.partial
    assert large.clearance_fee_usdc == 0
    assert large.backstop_threshold_crossed


def test_cooldown_is_account_wide_and_ends_at_30_seconds():
    r = _rules()
    assert _request(r, previous=10001).requested_quantity == -2
    assert _request(r, previous=10000).requested_quantity == F(-2, 5)
    with pytest.raises(ValueError, match="prior partial"):
        _request(r, previous=40000)


def test_no_trigger_at_equality_and_backstop_is_threshold_only():
    r = _rules()
    assert _request(r, equity=F(3000)).requested_quantity == 0
    assert not _request(r, equity=F(2000)).backstop_threshold_crossed
    assert _request(r, equity=F(1999)).backstop_threshold_crossed


def test_unaligned_twenty_percent_is_not_silently_rounded():
    r = _rules()
    q = F(200001, 100000)
    target = _request(r, quantity=q)
    assert target.requested_quantity == -q / 5
    assert not target.lot_aligned
    with pytest.raises(ValueError, match="lot"):
        _request(r, quantity=F(1, 1000000))


def test_pinned_metadata_bytes_reject_duplicate_members():
    from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidRules

    raw = b'{"universe":[],"universe":[],"marginTables":[]}'
    with pytest.raises(ValueError):
        HyperliquidRules.from_meta_bytes(
            raw,
            expected_sha256=sha256(raw).hexdigest(),
            network="mainnet",
            observed_at_ns=1,
            valid_until_ns=2,
            symbols=("BTC",),
        )


def test_explicit_table_50_and_exact_decimal_boundary():
    meta = _meta()
    meta["universe"][0].update(maxLeverage=50, marginTableId=50)
    meta["marginTables"] = [
        [
            50,
            {
                "marginTiers": [
                    {"lowerBound": "0.0", "maxLeverage": 50},
                    {"lowerBound": "123.45", "maxLeverage": 7},
                ]
            },
        ]
    ]
    r = _rules(meta)
    n = F(12346, 100)
    result = _margin(r, n, 50)
    assert result.initial_usdc == n / 50
    assert result.maintenance_usdc == F(12345, 100) / 100 + F(1, 100) / 14
    assert result.max_leverage == 7 and not result.leverage_permitted


def test_reject_inconsistent_aggregate_maintenance():
    with pytest.raises(ValueError, match="omits selected position"):
        _request(_rules(), maintenance=F(100))


def test_meta_requires_native_bytes_and_bounded_size():
    from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidRules

    for raw in (bytearray(_raw()), b" " * (4 * 1024 * 1024 + 1)):
        with pytest.raises(ValueError, match="byte contract"):
            HyperliquidRules.from_meta_bytes(
                raw,
                expected_sha256=sha256(raw).hexdigest(),
                network="mainnet",
                observed_at_ns=1,
                valid_until_ns=2,
                symbols=("BTC",),
            )


def test_metadata_source_bytes_not_only_parsed_content_are_bound():
    from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidRules

    r = _rules()
    raw = _raw() + b"\n"
    s = HyperliquidRules.from_meta_bytes(
        raw,
        expected_sha256=sha256(raw).hexdigest(),
        network="mainnet",
        observed_at_ns=r.observed_at_ns,
        valid_until_ns=r.valid_until_ns,
        symbols=("BTC", "kPEPE"),
    )
    assert (
        s.assets == r.assets
        and s.source_sha256 != r.source_sha256
        and s.digest != r.digest
    )
