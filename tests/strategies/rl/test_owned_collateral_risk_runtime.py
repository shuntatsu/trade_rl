"""Published native PPO/Bundle with opt-in full owned-collateral risk."""

from fractions import Fraction as F

import pytest

from tests.evaluation.test_multi_collateral_dataset import _inputs, _rebind
from tests.simulation.test_multi_collateral_tape import DAY
from tests.simulation.test_owned_collateral_exposure import _bind, _limits
from tests.strategies.rl.test_multi_collateral_bundle import _fit, _load
from tests.strategies.rl.test_multi_collateral_features import _episode_config
from trade_rl.artifacts.canonical import strict_json_loads
from trade_rl.data import publish_market_dataset_artifact
from trade_rl.evaluation.multi_collateral_dataset import (
    multi_collateral_tape_provenance,
)
from trade_rl.evaluation.runs.multi_collateral_published import (
    build_published_multi_collateral_gym,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _env(root, *, shift=0, combined=F(2)):
    d, p, t = _inputs(affordable_ioc=True, time_shift_ns=shift)
    p, t = _bind(p, t, _limits(owned=F(1), asset=F(4, 5), combined=combined))
    d = d.with_content_identity(multi_collateral_tape_provenance(t, p))
    p, t = _rebind(p, t, d.dataset_id)
    a = publish_market_dataset_artifact(root, d)
    return build_published_multi_collateral_gym(
        dataset_artifact_root=a.root,
        expected_dataset_artifact_digest=a.artifact_digest,
        tape_payload=t.payload(),
        expected_tape_digest=t.digest,
        policy=p,
        expected_policy_digest=p.digest,
        config=_episode_config(),
        exposure_grid=ExposureActionGrid(("X",), ((-0.6, 0.0, 0.6),)),
    )


def test_real_owned_collateral_risk_bundle_and_published_later_replay(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.strategies.rl import multi_collateral_bundle as api

    training = _env(tmp_path / "training")
    later = _env(tmp_path / "later", shift=10 * DAY)
    assert training.semantic_payload() == later.semantic_payload()
    root = tmp_path / "bundle"
    receipt = _fit(root, training)
    result = _load(root, training, later, receipt.manifest_digest).replay()
    assert (
        result.comparable
        and result.total_reward == (result.final_equity_quote - F(500)) / 500
    )
    manifest = strict_json_loads((root / "manifest.json").read_text())
    assert any(
        x["module"] == "trade_rl.simulation.product_accounts.collateral_exposure"
        for x in manifest["source_runtime"]["sources"]
    )
    for raw in result.step_receipts:
        step = strict_json_loads(raw.decode())
        event = step["actor"]["event"]
        assert event["schema"] == "local_multi_collateral_owned_risk_event_receipt_v1"
        assert (
            event["owned_collateral_exposure"]["state_digest"] == event["after_digest"]
        )
        assert F(event["owned_collateral_exposure"]["combined_gross_quote"]) == F(
            event["owned_collateral_exposure"]["owned_gross_quote"]
        ) + F(event["owned_collateral_exposure"]["derivative_gross_quote"])
    changed = _env(tmp_path / "changed", shift=10 * DAY, combined=F(3))
    monkeypatch.setattr(
        api,
        "_load_policy",
        lambda *a: pytest.fail("changed exposure limits deserialized"),
    )
    with pytest.raises(ValueError, match="semantics"):
        _load(root, training, changed, receipt.manifest_digest)
