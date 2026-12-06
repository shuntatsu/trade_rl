"""Published Dataset identity must bind the same exact offline event tape."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.simulation.test_hyperliquid_local_account import HOUR, _local_rules
from trade_rl.data import MarketDataset, publish_market_dataset_artifact
from trade_rl.evaluation.hyperliquid_dataset import (
    hyperliquid_tape_provenance,
    load_published_hyperliquid_inputs,
)
from trade_rl.simulation.product_accounts.event import (
    HyperliquidMarketEvent,
    HyperliquidMarketRow,
)
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidFundingEvent


def _rebind(tape, dataset_id):
    return HyperliquidEventTape(
        tuple(
            replace(
                e,
                dataset_id=dataset_id,
                funding=tuple(replace(f, dataset_id=dataset_id) for f in e.funding),
            )
            for e in tape.events
        )
    )


def _inputs():
    rules = _local_rules()
    stamps = tuple(HOUR // 2 * i for i in range(1, 5))
    placeholder = "a" * 64
    tape = HyperliquidEventTape(
        tuple(
            HyperliquidMarketEvent(
                dataset_id=placeholder,
                rules_digest=rules.digest,
                source_sha256="b" * 64,
                index=i,
                timestamp_ns=stamp,
                available_at_ns=stamp,
                rows=(
                    HyperliquidMarketRow(
                        "BTC",
                        F(1000 + i),
                        F(1001 + i),
                        F(999 + i),
                        F(5),
                        F(1, 1000),
                    ),
                ),
                funding=(
                    HyperliquidFundingEvent(
                        placeholder, "BTC", stamp, F(900), F(-1, 1000)
                    ),
                )
                if stamp % HOUR == 0
                else (),
            )
            for i, stamp in enumerate(stamps)
        )
    )
    marks = np.arange(1000.0, 1004.0)[:, None]
    due = np.asarray([False, True, False, True])[:, None]
    ds = MarketDataset(
        dataset_id=placeholder,
        symbols=("BTC",),
        timestamps=np.asarray(stamps, dtype="datetime64[ns]"),
        features=np.zeros((4, 1, 1)),
        global_features=np.zeros((4, 1)),
        open=marks,
        high=marks + 1,
        low=marks - 1,
        close=marks,
        volume=np.full((4, 1), 100.0),
        funding_rate=np.where(due, -0.001, 0.0),
        funding_due=due,
        funding_event_count=due.astype(np.int32),
        funding_price_rate=np.where(due, -0.9, 0.0),
        index_price=np.where(due, 900.0, marks),
        mark_price=marks,
        fee_rate=np.full((4, 1), 0.001),
        taker_fee_rate=np.full((4, 1), 0.001),
        lot_size=np.full((4, 1), float(rules.assets[0].lot_size)),
        tradable=np.ones((4, 1), dtype=bool),
        feature_available=np.ones((4, 1, 1), dtype=bool),
        feature_names=("momentum",),
        global_feature_names=("market",),
        periods_per_year=17_520,
    )
    ds = ds.with_content_identity(hyperliquid_tape_provenance(tape))
    return ds, _rebind(tape, ds.dataset_id), rules


def _load(root, artifact, tape, pinned_rules, **changes):
    return load_published_hyperliquid_inputs(
        **(
            {
                "dataset_artifact_root": root,
                "expected_dataset_artifact_digest": artifact.artifact_digest,
                "tape_payload": tape.payload(),
                "expected_tape_digest": tape.digest,
                "rules": pinned_rules,
            }
            | changes
        )
    )


def test_published_pair_roundtrip_and_non_circular_provenance(tmp_path):
    ds, tape, rules = _inputs()
    root = tmp_path / "dataset"
    artifact = publish_market_dataset_artifact(root, ds)
    binding = hyperliquid_tape_provenance(tape)
    assert binding == hyperliquid_tape_provenance(_rebind(tape, "c" * 64))
    loaded, data, verified = _load(root, artifact, tape, rules)
    assert loaded.artifact_digest == artifact.artifact_digest
    assert data.dataset_id == ds.dataset_id
    assert verified == tape


@pytest.mark.parametrize(
    "field,value",
    [
        ("buy_price", F(1003)),
        ("sell_price", F(998)),
        ("executable_quantity", F(6)),
        ("taker_fee_rate", F(1, 2000)),
    ],
)
def test_rehashed_tape_with_same_dataset_id_is_refused(tmp_path, field, value):
    ds, tape, rules = _inputs()
    root = tmp_path / "dataset"
    artifact = publish_market_dataset_artifact(root, ds)
    event = tape.events[0]
    changed = HyperliquidEventTape(
        (
            replace(event, rows=(replace(event.rows[0], **{field: value}),)),
            *tape.events[1:],
        )
    )
    assert changed.digest != tape.digest
    with pytest.raises(ValueError, match="provenance"):
        _load(root, artifact, changed, rules)


@pytest.mark.parametrize(
    "field",
    [
        "mark_price",
        "taker_fee_rate",
        "index_price",
        "funding_rate",
        "funding_price_rate",
        "funding_due",
        "funding_event_count",
        "lot_size",
        "tradable",
        "buy_allowed",
        "sell_allowed",
        "information_available",
        "available_at",
    ],
)
def test_independently_reidentified_dataset_must_agree_with_tape(tmp_path, field):
    ds, tape, rules = _inputs()
    # Rebuild an honestly hash-bound but semantically incompatible Dataset.
    values = (
        ds.resolved_array(field).copy()
        if field != "funding_rate"
        else ds.funding_rate.copy()
    )
    if values.dtype.kind == "b":
        values[1, 0] = False
    elif values.dtype.kind == "M":
        values[1, 0] += np.timedelta64(1, "ns")
    else:
        values[1, 0] = values[1, 0] * 2
    changes = {field: values, "identity_payload_json": None}
    if field == "available_at":
        available = ds.resolved_array("information_available").copy()
        available[1, 0] = False
        changes["information_available"] = available
    incompatible = replace(ds, **changes).with_content_identity(
        hyperliquid_tape_provenance(tape)
    )
    tape = _rebind(tape, incompatible.dataset_id)
    root = tmp_path / "dataset"
    artifact = publish_market_dataset_artifact(root, incompatible)
    with pytest.raises(ValueError, match="event"):
        _load(root, artifact, tape, rules)


def test_wrong_pins_and_legacy_dataset_refused(tmp_path):
    ds, tape, rules = _inputs()
    root = tmp_path / "dataset"
    artifact = publish_market_dataset_artifact(root, ds)
    for changes in (
        {"expected_dataset_artifact_digest": "f" * 64},
        {"expected_tape_digest": "f" * 64},
        {"rules": _local_rules(tier_bound="1700.0")},
    ):
        with pytest.raises(ValueError):
            _load(root, artifact, tape, rules, **changes)
    legacy = ds.with_content_identity()
    old_tape = _rebind(tape, legacy.dataset_id)
    root2 = tmp_path / "legacy"
    legacy_artifact = publish_market_dataset_artifact(root2, legacy)
    with pytest.raises(ValueError, match="provenance"):
        _load(root2, legacy_artifact, old_tape, rules)


@pytest.mark.parametrize(
    "field", ["dividend", "split_factor", "cash_rate", "borrow_rate"]
)
def test_other_product_economics_are_not_silently_discarded(tmp_path, field):
    ds, tape, rules = _inputs()
    values = ds.resolved_array(field).copy()
    values[1] = 2
    incompatible = replace(
        ds, identity_payload_json=None, **{field: values}
    ).with_content_identity(hyperliquid_tape_provenance(tape))
    root = tmp_path / "dataset"
    artifact = publish_market_dataset_artifact(root, incompatible)
    with pytest.raises(ValueError, match="non-perpetual"):
        _load(root, artifact, _rebind(tape, incompatible.dataset_id), rules)


def test_zero_rate_oracle_is_still_bound(tmp_path):
    ds, tape, rules = _inputs()
    first_hour = tape.events[1]
    funding = replace(first_hour.funding[0], hourly_rate=F(0))
    tape = HyperliquidEventTape(
        (tape.events[0], replace(first_hour, funding=(funding,)), *tape.events[2:])
    )
    rates, products = ds.funding_rate.copy(), ds.funding_price_rate.copy()
    rates[1, 0] = products[1, 0] = 0
    ds = replace(
        ds, identity_payload_json=None, funding_rate=rates, funding_price_rate=products
    ).with_content_identity(hyperliquid_tape_provenance(tape))
    root = tmp_path / "dataset"
    artifact = publish_market_dataset_artifact(root, ds)
    _load(root, artifact, _rebind(tape, ds.dataset_id), rules)
    # Zero cash impact must not hide a different observed oracle.
    prices = ds.resolved_array("index_price").copy()
    prices[1, 0] = 901
    changed = replace(
        ds, identity_payload_json=None, index_price=prices
    ).with_content_identity(hyperliquid_tape_provenance(tape))
    root2 = tmp_path / "bad"
    changed_artifact = publish_market_dataset_artifact(root2, changed)
    with pytest.raises(ValueError, match="funding"):
        _load(root2, changed_artifact, _rebind(tape, changed.dataset_id), rules)


def test_full_artifact_and_tape_are_independently_pinned(tmp_path):
    ds, tape, rules = _inputs()
    root = tmp_path / "dataset"
    artifact = publish_market_dataset_artifact(root, ds)
    changed = replace(tape.events[0], source_sha256="c" * 64)
    changed_tape = HyperliquidEventTape((changed, *tape.events[1:]))
    with pytest.raises(ValueError, match="digest"):
        _load(root, artifact, changed_tape, rules, expected_tape_digest=tape.digest)
    # Valid, rehashed tape still conflicts with the original Dataset provenance.
    with pytest.raises(ValueError, match="provenance"):
        _load(root, artifact, changed_tape, rules)
    (root / "arrays.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError):
        _load(root, artifact, tape, rules)


def test_published_isolated_session_uses_independent_tape_and_artifact_pins(tmp_path):
    from tests.simulation.test_product_accounts import _intent
    from trade_rl.evaluation.hyperliquid_dataset import (
        build_published_hyperliquid_collateral_session,
    )
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
    )

    ds, tape, rules = _inputs()
    artifact = publish_market_dataset_artifact(tmp_path / "data", ds)
    policy = HyperliquidCollateralPolicy(
        rules, ds.dataset_id, F(1000), (5,), (("BTC", F(400)),)
    )
    kwargs = dict(
        dataset_artifact_root=artifact.root,
        expected_dataset_artifact_digest=artifact.artifact_digest,
        tape_payload=tape.payload(),
        expected_tape_digest=tape.digest,
        policy=policy,
        expected_policy_digest=policy.digest,
    )
    session = build_published_hyperliquid_collateral_session(**kwargs)
    assert session.published_dataset_artifact_digest == artifact.artifact_digest
    assert session.portfolio.unallocated_quote == 600
    a = session.portfolio.scope_for_symbol("BTC")
    session = session.reserve(
        "BTC",
        _intent(a, 1, seq=a.mark_index),
        price_ceiling=F(1005),
        fee_rate_ceiling=F(1, 1000),
    )
    session, result = session.advance()
    assert result.results[0].fills[0].quantity == 1
    assert session.portfolio.unallocated_quote == 600
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        verify_collateral_terminal_settlement,
    )

    settled = session.settle_terminal(
        price_buffer_rate=F(1, 100), fee_rate_ceiling=F(1, 1000)
    )
    assert settled.after.at_end and settled.after.cash_settled
    assert settled.after.published_dataset_artifact_digest == artifact.artifact_digest
    assert settled.after.portfolio.unallocated_quote == 600
    assert settled.after.portfolio.scope_for_symbol("BTC").account.wallet_quote == (
        400 - 1 - F(2003, 1000) + F(9, 10)
    )
    assert settled.reward == -F(1001, 1000000)
    assert (
        verify_collateral_terminal_settlement(
            session, settled.payload(), expected_digest=settled.digest
        )
        == settled
    )
    for changed in (
        {"expected_dataset_artifact_digest": "f" * 64},
        {"expected_tape_digest": "f" * 64},
        {"expected_policy_digest": "f" * 64},
    ):
        with pytest.raises(ValueError):
            build_published_hyperliquid_collateral_session(**(kwargs | changed))


def test_published_partition_weight_step_retains_external_context(tmp_path):
    from trade_rl.evaluation.hyperliquid_dataset import (
        build_published_hyperliquid_collateral_session,
    )
    from trade_rl.risk.pretrade import PreTradeRiskConfig
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
    )
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        HyperliquidCollateralSession,
        HyperliquidPartitionWeightConfig,
        verify_partition_weight_step,
    )

    ds, tape, rules = _inputs()
    artifact = publish_market_dataset_artifact(tmp_path / "data", ds)
    policy = HyperliquidCollateralPolicy(
        rules, ds.dataset_id, F(1000), (5,), (("BTC", F(400)),)
    )
    s = build_published_hyperliquid_collateral_session(
        dataset_artifact_root=artifact.root,
        expected_dataset_artifact_digest=artifact.artifact_digest,
        tape_payload=tape.payload(),
        expected_tape_digest=tape.digest,
        policy=policy,
        expected_policy_digest=policy.digest,
    )
    c = HyperliquidPartitionWeightConfig(
        PreTradeRiskConfig(max_gross=1.0, max_abs_weight=1.0, max_turnover=None),
        F(1, 100),
        F(1, 1000),
    )
    r = s.step_weights((0.5,), config=c, drawdown=F(0))
    assert r.target_quantities == (F(1, 2),)
    assert r.event.results[0].fills[0].quantity == F(1, 2)
    assert r.after.portfolio.unallocated_quote == 600
    assert r.after.published_dataset_artifact_digest == artifact.artifact_digest
    assert (
        verify_partition_weight_step(s, r.payload(), config=c, expected_digest=r.digest)
        == r
    )
    restored = HyperliquidCollateralSession.from_payload(
        r.after.payload(),
        tape=tape,
        policy=policy,
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
        expected_digest=r.after.digest,
        expected_dataset_artifact_digest=artifact.artifact_digest,
    )
    assert restored == r.after
    settled = restored.settle_terminal(
        price_buffer_rate=c.price_buffer_rate, fee_rate_ceiling=c.fee_rate_ceiling
    )
    assert settled.after.cash_settled
    assert (
        r.reward + settled.reward
        == (settled.after.portfolio.equity_quote - 1000) / 1000
    )
