"""Independent capacity-fallback policy oracles for generic owned collateral."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_futures_multi_collateral import _observation
from tests.simulation.test_multi_collateral_tape import _session, _two_contract_case
from tests.simulation.test_product_accounts import _intent
from trade_rl.evaluation.multi_collateral_dataset import (
    multi_collateral_tape_provenance,
)
from trade_rl.simulation.orders.model import TimeInForce
from trade_rl.simulation.product_accounts.collateral_event import (
    verify_multi_collateral_event,
)
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)


def _scenario(
    *, fallback, side=1, capacities=(F(0), F(7)), quantities=(9, 7), affordable=None
):
    policy, tape = _two_contract_case()
    policy = replace(
        policy,
        liquidation_capacity_fallback=fallback,
        affordable_ioc_lot_limit=affordable,
    )
    mark = F(85 if side == 1 else 113)
    events = tuple(
        replace(
            e,
            policy_digest=policy.digest,
            collateral=_observation(policy.collateral, e.index),
            rows=tuple(
                replace(
                    r,
                    mark_price=F(100) if i < 2 else mark,
                    buy_price=F(100) if i < 2 else mark,
                    sell_price=F(100) if i < 2 else mark,
                    executable_contracts=F(16) if i < 2 else capacities[j],
                    funding_price_quote=None,
                    funding_rate=F(0),
                )
                for j, r in enumerate(e.rows)
            ),
        )
        for i, e in enumerate(tape.events)
    )
    tape = MultiCollateralEventTape(events)
    cursor = _session(policy, tape)
    for i, q in enumerate(quantities):
        cursor = cursor.reserve(
            _intent(cursor.state, side * q, symbol=i, tif=TimeInForce.IOC),
            price_ceiling=F(100),
            fee_rate_ceiling=F(0),
        )
    opened, _ = cursor.advance()
    assert tuple(p.quantity for p in opened.state.account.positions) == tuple(
        side * q for q in quantities
    )
    return policy, tape, opened


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("cap_x", [F(0), F(1, 2)])
def test_executable_smaller_position_restores_maintenance(side, cap_x):
    p, t, s = _scenario(fallback=True, side=side, capacities=(cap_x, F(7)))
    before = s.digest
    after, r = s.advance()
    mark = F(85 if side == 1 else 113)
    equity = F(375) + 16 * side * (mark - 100)
    expected = min(n for n in range(1, 8) if equity > (16 - n) * mark / 10)
    assert s.digest == before
    assert r.liquidation is not None and r.liquidation.status == "restored"
    assert r.liquidation.policy_digest == p.liquidation_rules[1].digest
    assert r.liquidation.closed_quantity == -side * expected
    assert after.state.margin.maintenance_equity == equity
    assert after.state.margin.maintenance_quote == (16 - expected) * mark / 10
    assert not after.state.margin.maintenance_breached
    assert r.remaining_capacity == (cap_x, 7 - expected)
    assert r.liquidation.execution_fee_quote == r.liquidation.liquidation_fee_quote == 0
    assert (
        verify_multi_collateral_event(
            s.state,
            p,
            t.events[2],
            r.payload(),
            expected_policy_digest=p.digest,
            expected_event_digest=t.event_digests[2],
            expected_digest=r.digest,
        )
        == r
    )


@pytest.mark.parametrize("affordable", [None, 16])
def test_legacy_remains_largest_even_without_capacity(affordable):
    p, _, s = _scenario(fallback=False, affordable=affordable)
    after, r = s.advance()
    assert (
        r.liquidation is not None
        and r.liquidation.policy_digest == p.liquidation_rules[0].digest
    )
    assert (
        r.liquidation.closed_quantity == 0 and after.state.margin.maintenance_breached
    )
    assert r.remaining_capacity == (0, 7)
    assert "liquidation_capacity_fallback" not in p.payload()
    assert p.payload()["schema"] == (
        "local_multi_collateral_event_policy_v1"
        if affordable is None
        else "local_multi_collateral_event_policy_v2"
    )


@pytest.mark.parametrize("caps", [(F(0), F(0)), (F(1), F(7))])
def test_largest_retained_when_all_blocked_or_largest_executable(caps):
    p, _, s = _scenario(fallback=True, capacities=caps)
    after, r = s.advance()
    assert (
        r.liquidation is not None
        and r.liquidation.policy_digest == p.liquidation_rules[0].digest
    )
    assert r.liquidation.closed_quantity == -caps[0]
    assert after.state.margin.maintenance_breached is (caps[0] == 0)


def test_tie_break_and_identity():
    p, t, s = _scenario(
        fallback=True, capacities=(F(7), F(7)), quantities=(8, 8), affordable=16
    )
    _, r = s.advance()
    assert (
        r.liquidation is not None
        and r.liquidation.policy_digest == p.liquidation_rules[0].digest
    )
    assert p.payload()["schema"] == "local_multi_collateral_event_policy_v3"
    assert p.payload()["affordable_ioc_lot_limit"] == 16
    assert p.payload()["liquidation_capacity_fallback"] is True
    old = replace(p, liquidation_capacity_fallback=False)
    other = MultiCollateralEventTape(
        tuple(replace(e, policy_digest=old.digest) for e in t.events)
    )
    assert multi_collateral_tape_provenance(t, p) != multi_collateral_tape_provenance(
        other, old
    )
    with pytest.raises(ValueError):
        _session(old, t)
    for invalid in (1, None, "true"):
        with pytest.raises(ValueError):
            replace(p, liquidation_capacity_fallback=invalid)


def test_published_dataset_binds_new_policy_and_refuses_substitution(tmp_path):
    from tests.evaluation.test_multi_collateral_dataset import _inputs, _open, _rebind
    from trade_rl.data import publish_market_dataset_artifact

    dataset, old, tape = _inputs(affordable_ioc=True)
    new = replace(old, liquidation_capacity_fallback=True)
    tape = MultiCollateralEventTape(
        tuple(replace(e, policy_digest=new.digest) for e in tape.events)
    )
    changed = dataset.with_content_identity(multi_collateral_tape_provenance(tape, new))
    assert changed.dataset_id != dataset.dataset_id
    new, tape = _rebind(new, tape, changed.dataset_id)
    artifact = publish_market_dataset_artifact(tmp_path / "dataset", changed)
    session = _open(artifact, new, tape)
    assert session.policy.digest == new.digest
    assert session.published_dataset_artifact_digest == artifact.artifact_digest
    legacy = replace(new, liquidation_capacity_fallback=False)
    legacy_tape = MultiCollateralEventTape(
        tuple(replace(e, policy_digest=legacy.digest) for e in tape.events)
    )
    with pytest.raises(ValueError, match="provenance"):
        _open(artifact, legacy, legacy_tape)
