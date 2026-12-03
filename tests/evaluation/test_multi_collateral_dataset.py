"""Published Dataset and separately pinned exact collateral observations."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.simulation.test_multi_collateral_tape import DAY, _case
from tests.simulation.test_product_accounts import _intent
from trade_rl.data import MarketDataset, publish_market_dataset_artifact
from trade_rl.data.contracts import VolumeUnit


def _rebind(policy, tape, dataset_id):
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    collateral = replace(policy.collateral, dataset_id=dataset_id)
    p = replace(
        policy,
        collateral=collateral,
        liquidation_rules=tuple(
            replace(r, dataset_id=dataset_id) for r in policy.liquidation_rules
        ),
    )
    t = MultiCollateralEventTape(
        tuple(
            replace(
                e,
                policy_digest=p.digest,
                collateral=replace(
                    e.collateral, dataset_id=dataset_id, policy_digest=collateral.digest
                ),
            )
            for e in tape.events
        )
    )
    return p, t


def _inputs(*, affordable_ioc=False, time_shift_ns=0, **changes):
    from trade_rl.evaluation.multi_collateral_dataset import (
        multi_collateral_tape_provenance,
    )

    if affordable_ioc:
        from tests.simulation.test_multi_collateral_tape import _affordable_case

        p, t = _affordable_case(limit=16)
    else:
        p, t = _case()
    if time_shift_ns:
        from trade_rl.simulation.product_accounts.collateral_tape import (
            MultiCollateralEventTape,
        )

        t = MultiCollateralEventTape(
            tuple(
                replace(
                    e,
                    timestamp_ns=e.timestamp_ns + time_shift_ns,
                    available_at_ns=e.available_at_ns + time_shift_ns,
                )
                for e in t.events
            )
        )
    marks = np.array([[float(e.rows[0].mark_price)] for e in t.events])
    due = np.array([[e.rows[0].funding_price_quote is not None] for e in t.events])
    rates = np.array([[float(e.rows[0].funding_rate)] for e in t.events])
    oracle = np.array(
        [
            [float(e.rows[0].funding_price_quote or e.rows[0].mark_price)]
            for e in t.events
        ]
    )
    dataset = MarketDataset(
        dataset_id=p.dataset_id,
        symbols=p.symbols,
        timestamps=np.array([e.timestamp_ns for e in t.events], dtype="datetime64[ns]"),
        features=np.zeros((4, 1, 1)),
        global_features=np.zeros((4, 1)),
        open=marks,
        high=marks + 1,
        low=marks - 1,
        close=marks,
        volume=np.full((4, 1), 100.0),
        funding_rate=rates,
        funding_due=due,
        funding_event_count=due.astype(np.int32),
        funding_price_rate=rates * oracle,
        index_price=oracle,
        mark_price=marks,
        fee_rate=np.zeros((4, 1)),
        taker_fee_rate=np.zeros((4, 1)),
        lot_size=np.ones((4, 1)),
        tradable=np.ones((4, 1), dtype=bool),
        feature_available=np.ones((4, 1, 1), dtype=bool),
        feature_names=("momentum",),
        global_feature_names=("market",),
        periods_per_year=365,
        volume_units=(VolumeUnit.CONTRACTS,),
    )
    dataset = replace(dataset, **changes).with_content_identity(
        multi_collateral_tape_provenance(t, p)
    )
    p, t = _rebind(p, t, dataset.dataset_id)
    return dataset, p, t


def _publish(root, **changes):
    ds, p, t = _inputs(**changes)
    return publish_market_dataset_artifact(root, ds), p, t


def _open(a, p, t, **changes):
    from trade_rl.evaluation.multi_collateral_dataset import (
        build_published_multi_collateral_session,
    )

    return build_published_multi_collateral_session(
        **(
            dict(
                dataset_artifact_root=a.root,
                expected_dataset_artifact_digest=a.artifact_digest,
                tape_payload=t.payload(),
                expected_tape_digest=t.digest,
                policy=p,
                expected_policy_digest=p.digest,
            )
            | changes
        )
    )


def test_published_tape_provenance_and_complete_cash_settlement(tmp_path):
    from trade_rl.evaluation.multi_collateral_dataset import (
        multi_collateral_tape_provenance,
    )

    a, p, t = _publish(tmp_path / "dataset")
    other, rebuilt = _rebind(p, t, "a" * 64)
    assert multi_collateral_tape_provenance(t, p) == multi_collateral_tape_provenance(
        rebuilt, other
    )
    s = _open(a, p, t)
    assert s.published_dataset_artifact_digest == a.artifact_digest
    assert s.current_event.timestamp_ns == DAY
    s = s.reserve(_intent(s.state, 16), price_ceiling=F(100), fee_rate_ceiling=F(0))
    receipts = []
    while not s.at_end:
        s, r = s.advance()
        receipts.append(r)
    assert len(receipts) == 3 and not s.cash_settled
    s, _ = s.convert("BTC", F(-2))
    s, _ = s.convert("EUR", F(-200))
    assert s.cash_settled and s.state.account.equity_quote == F(72, 5)
    from trade_rl.simulation.stateful.multi_collateral_session import (
        MultiCollateralSession,
    )

    restore = dict(
        tape=t,
        policy=p,
        expected_tape_digest=t.digest,
        expected_policy_digest=p.digest,
        expected_digest=s.digest,
    )
    with pytest.raises(ValueError, match="Dataset artifact"):
        MultiCollateralSession.from_payload(s.payload(), **restore)
    assert (
        MultiCollateralSession.from_payload(
            s.payload(), **restore, expected_dataset_artifact_digest=a.artifact_digest
        )
        == s
    )


def test_independent_pins_reject_changed_collateral_and_policy(tmp_path):
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    a, p, t = _publish(tmp_path / "dataset")
    for changes in (
        {"expected_dataset_artifact_digest": "f" * 64},
        {"expected_tape_digest": "f" * 64},
        {"expected_policy_digest": "f" * 64},
    ):
        with pytest.raises(ValueError):
            _open(a, p, t, **changes)
    event = t.events[1]
    altered = replace(
        event,
        collateral=replace(
            event.collateral,
            prices=(
                replace(event.collateral.prices[0], executable_units=F(99)),
                event.collateral.prices[1],
            ),
        ),
    )
    forged = MultiCollateralEventTape((t.events[0], altered, *t.events[2:]))
    with pytest.raises(ValueError, match="provenance"):
        _open(a, p, forged)
    changed = replace(p, initial_quote=F(101))
    forged = MultiCollateralEventTape(
        tuple(replace(e, policy_digest=changed.digest) for e in t.events)
    )
    with pytest.raises(ValueError, match="provenance"):
        _open(a, changed, forged)


@pytest.mark.parametrize(
    "changes",
    [
        {"volume_units": (VolumeUnit.BASE_ASSET,)},
        {"contract_multipliers": np.full(1, 2.0)},
        {"cash_rate": np.full(4, 0.01)},
        {"buy_allowed": np.zeros((4, 1), dtype=bool)},
        {"lot_size": np.full((4, 1), 2.0)},
        {"fee_rate": np.full((4, 1), 0.01)},
    ],
)
def test_dataset_field_projection_and_unsupported_economics_fail_closed(
    tmp_path, changes
):
    a, p, t = _publish(tmp_path / "dataset", **changes)
    with pytest.raises(ValueError):
        _open(a, p, t)


def test_published_terminal_settlement_preserves_artifact_pin_and_replays(tmp_path):
    from trade_rl.simulation.stateful.multi_collateral_session import (
        verify_terminal_settlement,
    )

    a, p, t = _publish(tmp_path / "dataset")
    s = _open(a, p, t)
    s = s.reserve(
        _intent(s.state, 1), price_ceiling=F(100), fee_rate_ceiling=F(0)
    ).advance()[0]
    result = s.settle_terminal(price_buffer_rate=F(0))
    assert result.after.cash_settled
    assert result.after.published_dataset_artifact_digest == a.artifact_digest
    assert result.after.state.account.wallet_quote == F(4659, 10)
    assert (
        verify_terminal_settlement(s, result.payload(), expected_digest=result.digest)
        == result
    )


def test_published_affordable_ioc_binding_and_native_replay(tmp_path):
    from trade_rl.simulation.orders.model import TimeInForce
    from trade_rl.simulation.product_accounts.collateral_event import (
        verify_multi_collateral_event,
    )
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    a, p, t = _publish(tmp_path / "affordable", affordable_ioc=True)
    s = _open(a, p, t)
    assert s.published_dataset_artifact_digest == a.artifact_digest
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    after, r = s.advance()
    assert r.fills[0].quantity == 14
    assert after.state.account.positions[0].quantity == 14
    assert (
        verify_multi_collateral_event(
            s.state,
            p,
            t.events[1],
            r.payload(),
            expected_policy_digest=p.digest,
            expected_event_digest=t.event_digests[1],
            expected_digest=r.digest,
        )
        == r
    )
    old = replace(p, affordable_ioc_lot_limit=None)
    changed = MultiCollateralEventTape(
        tuple(replace(e, policy_digest=old.digest) for e in t.events)
    )
    with pytest.raises(ValueError, match="provenance"):
        _open(a, old, changed)


def test_published_weight_step_preserves_artifact_and_risk_receipt(tmp_path):
    from tests.simulation.test_multi_collateral_tape import _weight_config
    from trade_rl.simulation.stateful.multi_collateral_session import (
        MultiCollateralSession,
        verify_multi_collateral_weight_step,
    )

    a, p, t = _publish(tmp_path / "weighted", affordable_ioc=True)
    session = _open(a, p, t)
    config = _weight_config()
    r = session.step_weights((0.6,), config=config, drawdown=F(0))
    assert r.after.state.account.positions[0].quantity == 3
    assert r.after.state.account.equity_quote == 400
    assert r.after.published_dataset_artifact_digest == a.artifact_digest
    assert (
        verify_multi_collateral_weight_step(
            session, r.payload(), config=config, expected_digest=r.digest
        )
        == r
    )
    pins = dict(
        tape=t,
        policy=p,
        expected_tape_digest=t.digest,
        expected_policy_digest=p.digest,
        expected_digest=r.after.digest,
        expected_dataset_artifact_digest=a.artifact_digest,
    )
    restored = MultiCollateralSession.from_payload(r.after.payload(), **pins)
    assert restored == r.after
    hold = restored.step_weights((None,), config=config, drawdown=F(0))
    assert hold.effective_holds == (0,)
    assert hold.event.fills == ()
