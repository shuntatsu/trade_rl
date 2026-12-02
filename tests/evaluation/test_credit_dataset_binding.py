"""A published Dataset cannot substitute different credit event economics."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.simulation.test_credit_event import DAY, _event, _state
from trade_rl.data import MarketDataset, publish_market_dataset_artifact
from trade_rl.evaluation.credit_dataset import (
    credit_tape_provenance,
    load_published_credit_inputs,
)
from trade_rl.simulation.product_accounts.credit_event import CreditEventPolicy
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape


def _inputs():
    s = _state()
    p = s.policy
    events = tuple(
        _event(
            s,
            index=i,
            timestamp_ns=(i + 1) * DAY,
            available_at_ns=(i + 1) * DAY,
            rates=(F(1, 10), F(i + 1, 100), F(1, 50)),
        )
        for i in range(4)
    )
    tape = CreditEventTape(events)
    mark = np.tile([100.0, 50.0], (4, 1))
    ds = MarketDataset(
        dataset_id=events[0].dataset_id,
        symbols=("AAA", "BBB"),
        timestamps=np.asarray(
            [(i + 1) * DAY for i in range(4)], dtype="datetime64[ns]"
        ),
        features=np.zeros((4, 2, 1)),
        global_features=np.zeros((4, 1)),
        open=mark,
        high=mark,
        low=mark,
        close=mark,
        volume=np.full((4, 2), 1000.0),
        funding_rate=np.zeros((4, 2)),
        funding_due=np.zeros((4, 2), dtype=bool),
        funding_event_count=np.zeros((4, 2), dtype=np.int32),
        mark_price=mark,
        lot_size=np.ones((4, 2)),
        borrow_rate=np.array(
            [[float(q) for q in e.next_annual_rates[1:]] for e in events]
        ),
        tradable=np.ones((4, 2), dtype=bool),
        feature_available=np.ones((4, 2, 1), dtype=bool),
        feature_names=("signal",),
        global_feature_names=("global",),
        periods_per_year=365,
    )
    ds = ds.with_content_identity(credit_tape_provenance(tape, p))
    tape, p = _rebind(tape, p, ds.dataset_id)
    return ds, tape, p, s.account.credit.policy


def _rebind(tape, p, dataset_id):
    policy = CreditEventPolicy(
        tuple(replace(r, dataset_id=dataset_id) for r in p.rules)
    )
    return CreditEventTape(
        tuple(
            replace(e, dataset_id=dataset_id, policy_digest=policy.digest)
            for e in tape.events
        )
    ), policy


def _load(root, artifact, tape, policy, pinned_limits, **kw):
    return load_published_credit_inputs(
        **(
            {
                "dataset_artifact_root": root,
                "expected_dataset_artifact_digest": artifact.artifact_digest,
                "tape_payload": tape.payload(),
                "expected_tape_digest": tape.digest,
                "policy": policy,
                "limits": pinned_limits,
            }
            | kw
        )
    )


def test_non_circular_provenance_and_independent_pins(tmp_path):
    ds, tape, p, limits = _inputs()
    other, other_policy = _rebind(tape, p, "f" * 64)
    assert credit_tape_provenance(tape, p) == credit_tape_provenance(
        other, other_policy
    )
    artifact = publish_market_dataset_artifact(tmp_path / "data", ds)
    loaded, data, observed = _load(artifact.root, artifact, tape, p, limits)
    assert loaded.artifact_digest == artifact.artifact_digest
    assert data.dataset_id == ds.dataset_id and observed == tape
    for kw in (
        {"expected_dataset_artifact_digest": "a" * 64},
        {"expected_tape_digest": "a" * 64},
        {"limits": replace(limits, max_debt_to_equity=F(2))},
    ):
        with pytest.raises(ValueError):
            _load(artifact.root, artifact, tape, p, limits, **kw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("executable_quantity", F(11)),
        ("buy_price", F(101)),
        ("sell_price", F(99)),
    ],
)
def test_rehashed_tape_refused(tmp_path, field, value):
    ds, tape, p, limits = _inputs()
    e = tape.events[0]
    changed = CreditEventTape(
        (
            replace(e, rows=(replace(e.rows[0], **{field: value}), e.rows[1])),
            *tape.events[1:],
        )
    )
    artifact = publish_market_dataset_artifact(tmp_path / "data", ds)
    with pytest.raises(ValueError, match="provenance"):
        _load(artifact.root, artifact, changed, p, limits)


def test_rehashed_quote_rate_and_rule_refused(tmp_path):
    ds, tape, p, limits = _inputs()
    artifact = publish_market_dataset_artifact(tmp_path / "data", ds)
    e = tape.events[0]
    changed = CreditEventTape(
        (
            replace(e, next_annual_rates=(F(1, 5), *e.next_annual_rates[1:])),
            *tape.events[1:],
        )
    )
    with pytest.raises(ValueError, match="provenance"):
        _load(artifact.root, artifact, changed, p, limits)
    p2 = CreditEventPolicy(
        tuple(replace(r, execution_fee_rate=F(1, 100)) for r in p.rules)
    )
    t2 = CreditEventTape(
        tuple(replace(e, policy_digest=p2.digest) for e in tape.events)
    )
    with pytest.raises(ValueError, match="provenance"):
        _load(artifact.root, artifact, t2, p2, limits)


@pytest.mark.parametrize(
    "field",
    [
        "borrow_rate",
        "mark_price",
        "taker_fee_rate",
        "lot_size",
        "funding_due",
        "funding_rate",
        "funding_event_count",
        "dividend",
        "split_factor",
        "cash_rate",
        "borrow_available",
        "buy_allowed",
        "sell_allowed",
        "tradable",
        "available_at",
    ],
)
def test_reidentified_dataset_must_match_credit_projection(tmp_path, field):
    ds, tape, p, limits = _inputs()
    values = (
        ds.resolved_array(field).copy()
        if field not in ("funding_rate", "tradable")
        else getattr(ds, field).copy()
    )
    if values.dtype.kind == "M":
        values[1, 0] += np.timedelta64(1, "ns")
    elif values.dtype.kind == "b":
        values.flat[2] = not values.flat[2]
    else:
        values.flat[2] += 1
    extra = {}
    if field == "available_at":
        extra["information_available"] = np.ones((4, 2), dtype=bool)
        extra["information_available"][1, 0] = False
    bad = replace(
        ds, identity_payload_json=None, **({field: values} | extra)
    ).with_content_identity(credit_tape_provenance(tape, p))
    tape, p = _rebind(tape, p, bad.dataset_id)
    artifact = publish_market_dataset_artifact(tmp_path / "bad", bad)
    with pytest.raises(ValueError, match="credit"):
        _load(artifact.root, artifact, tape, p, limits)


def test_tape_requires_contiguous_indices_clock_policy_and_roster():
    _, tape, p, _ = _inputs()
    assert (
        CreditEventTape.from_payload(tape.payload(), expected_digest=tape.digest)
        == tape
    )
    for kw in (
        {"index": 3},
        {"timestamp_ns": DAY},
        {"policy_digest": "e" * 64},
        {"dataset_id": "a" * 64},
        {"rows": tuple(reversed(tape.events[1].rows))},
    ):
        with pytest.raises(ValueError):
            CreditEventTape(
                (tape.events[0], replace(tape.events[1], **kw), *tape.events[2:])
            )
    changed = tape.payload()
    changed["event_digests"][1] = "a" * 64
    from trade_rl.artifacts.hashing import content_digest

    with pytest.raises(ValueError):
        CreditEventTape.from_payload(changed, expected_digest=content_digest(changed))


def test_published_session_requires_admission_and_binds_artifact(tmp_path):
    from tests.simulation.test_credit_target_session import _config
    from trade_rl.evaluation.credit_dataset import build_published_credit_session
    from trade_rl.simulation.stateful.credit_session import CreditTargetSession

    ds, tape, policy, limits = _inputs()
    artifact = publish_market_dataset_artifact(tmp_path / "data", ds)
    kwargs = {
        "dataset_artifact_root": artifact.root,
        "expected_dataset_artifact_digest": artifact.artifact_digest,
        "tape_payload": tape.payload(),
        "expected_tape_digest": tape.digest,
        "policy": policy,
        "limits": limits,
        "config": _config(),
    }
    session = build_published_credit_session(**kwargs)
    assert (
        session.context_payload()["published_dataset_artifact_digest"]
        == artifact.artifact_digest
    )
    raw = CreditTargetSession(
        tape,
        policy,
        limits,
        config=_config(),
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
    )
    assert session.digest != raw.digest
    a, b = session.step((F(3), None)), raw.step((F(3), None))
    assert a.after.digest == b.after.digest
    assert a.digest != b.digest
    assert a.session_digest == session.digest
    with pytest.raises(ValueError, match="artifact digest"):
        build_published_credit_session(
            **(kwargs | {"expected_dataset_artifact_digest": "f" * 64})
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("minimum_notional", 1.0),
        ("tick_size", 0.01),
        ("max_participation_rate", 0.5),
        ("delisting_recovery", 0.5),
        ("maker_fee_rate", 0.01),
        ("spread_rate", 0.01),
        ("fee_rate", 0.01),
    ],
)
def test_ignored_execution_declarations_are_refused(tmp_path, field, value):
    ds, tape, policy, limits = _inputs()
    values = ds.resolved_array(field).copy()
    values[1, 0] = value
    bad = replace(
        ds, identity_payload_json=None, **{field: values}
    ).with_content_identity(credit_tape_provenance(tape, policy))
    tape, policy = _rebind(tape, policy, bad.dataset_id)
    artifact = publish_market_dataset_artifact(tmp_path / "data", bad)
    with pytest.raises(ValueError, match="credit"):
        _load(artifact.root, artifact, tape, policy, limits)


def test_published_credit_gym_admits_exact_artifact_and_rejects_rebound_tape(tmp_path):
    from tests.strategies.rl.test_credit_gym import _grid, _risk_config
    from trade_rl.evaluation.credit_dataset import build_published_credit_gym

    ds, tape, policy, limits = _inputs()
    artifact = publish_market_dataset_artifact(tmp_path / "data", ds)
    kwargs = dict(
        dataset_artifact_root=artifact.root,
        expected_dataset_artifact_digest=artifact.artifact_digest,
        tape_payload=tape.payload(),
        expected_tape_digest=tape.digest,
        policy=policy,
        limits=limits,
        config=_risk_config(),
        exposure_grid=_grid(),
    )
    env = build_published_credit_gym(**kwargs)
    assert (
        env.context_payload()["published_dataset_artifact_digest"]
        == artifact.artifact_digest
    )
    env.reset()
    assert env.fresh().environment_digest == env.environment_digest
    with pytest.raises(ValueError):
        build_published_credit_gym(
            **(kwargs | {"expected_dataset_artifact_digest": "f" * 64})
        )
    altered = CreditEventTape(
        (
            replace(
                tape.events[0],
                next_annual_rates=(F(1), *tape.events[0].next_annual_rates[1:]),
            ),
            *tape.events[1:],
        )
    )
    with pytest.raises(ValueError, match="provenance"):
        build_published_credit_gym(
            **(
                kwargs
                | {
                    "tape_payload": altered.payload(),
                    "expected_tape_digest": altered.digest,
                }
            )
        )
