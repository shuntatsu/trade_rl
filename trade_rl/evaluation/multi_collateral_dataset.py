"""Bind verified derivative Dataset bytes to explicit owned-collateral events.

The Dataset roster is the derivative contract roster; non-quote collateral
observations are a separately pinned exact sidecar committed in its identity.
Never derive collateral conversion prices/capacity from OHLC or volume.
"""

from __future__ import annotations

from pathlib import Path

from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.artifacts.publication import (
    PublishedDatasetArtifact,
    load_published_market_dataset_artifact,
)
from trade_rl.data.contracts import MarketCalendarKind, VolumeUnit
from trade_rl.data.identity import parse_identity_json
from trade_rl.data.market import MarketDataset
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.collateral_event import (
    MultiCollateralEventPolicy,
)
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.simulation.stateful.multi_collateral_session import MultiCollateralSession

_BINDING = "multi_collateral_event_binding"


def multi_collateral_tape_provenance(
    tape: MultiCollateralEventTape, policy: MultiCollateralEventPolicy
) -> dict[str, object]:
    """Commit complete exact preimages apart from recursively bound Dataset IDs.

    A producer creates these inputs with one placeholder Dataset identity,
    computes the published Dataset identity, then rebinds only that identity
    and the affected derived policy/observation digests.
    """
    if (
        type(tape) is not MultiCollateralEventTape
        or type(policy) is not MultiCollateralEventPolicy
    ):
        raise ValueError("native multi-collateral tape and policy required")
    tape.require_policy(
        policy, expected_policy_digest=policy.digest, expected_tape_digest=tape.digest
    )
    normalized = policy.payload()
    collateral_policy = policy.collateral.payload()
    del collateral_policy["dataset_id"]
    normalized["collateral_policy"] = collateral_policy
    rules = []
    for rule in policy.liquidation_rules:
        item = rule.payload()
        del item["dataset_id"]
        rules.append(item)
    normalized["liquidation_rules"] = rules
    events = []
    for event in tape.events:
        item = event.payload()
        del item["policy_digest"]
        del item["collateral_digest"]
        observation = event.collateral.payload()
        del observation["dataset_id"]
        del observation["policy_digest"]
        item["collateral"] = observation
        events.append(item)
    return {
        _BINDING: {
            "schema": "local_multi_collateral_dataset_binding_v1",
            "normalized_policy_digest": content_digest(normalized),
            "events_digest": content_digest(events),
            "volume_semantics": "derivative_contract_units_explicit_owned_collateral_sidecar",
        }
    }


def _verify(
    dataset: MarketDataset,
    tape: MultiCollateralEventTape,
    policy: MultiCollateralEventPolicy,
) -> None:
    first, last = tape.events[0], tape.events[-1]
    if (
        not dataset.identity_verified
        or dataset.dataset_id != policy.dataset_id
        or dataset.symbols != policy.symbols
        or last.index >= dataset.n_bars
        or dataset.calendar_kind != MarketCalendarKind.CONTINUOUS
        or any(unit != VolumeUnit.CONTRACTS for unit in dataset.volume_units)
        or dataset.funding_price_rate is None
        or not (
            dataset.resolved_array("contract_multipliers")
            == tuple(float(c.multiplier) for c in policy.contracts)
        ).all()
    ):
        raise ValueError(
            "multi-collateral Dataset identity, roster, clock, units or window differs"
        )
    assert dataset.identity_payload_json is not None
    if (
        parse_identity_json(dataset.identity_payload_json).get(_BINDING)
        != multi_collateral_tape_provenance(tape, policy)[_BINDING]
    ):
        raise ValueError(
            "multi-collateral Dataset provenance differs from exact tape and policy"
        )
    window = slice(first.index, last.index + 1)
    if not dataset.tradable[window].all() or not all(
        dataset.resolved_array(name)[window].all()
        for name in (
            "symbol_active",
            "information_available",
            "buy_allowed",
            "sell_allowed",
            "borrow_available",
        )
    ):
        raise ValueError(
            "multi-collateral Dataset has unsupported inactive or unavailable symbols"
        )
    if any(
        (dataset.resolved_array(name)[window] != 0).any()
        for name in (
            "dividend",
            "cash_rate",
            "borrow_rate",
            "tick_size",
            "minimum_notional",
            "maker_fee_rate",
            "spread_rate",
        )
    ) or any(
        (dataset.resolved_array(name)[window] != 1).any()
        for name in (
            "split_factor",
            "delisting_recovery",
            "max_participation_rate",
        )
    ):
        raise ValueError(
            "multi-collateral Dataset has unsupported economics or execution constraints"
        )
    marks = dataset.resolved_array("mark_price")
    fees = dataset.resolved_array("taker_fee_rate")
    legacy_fees = dataset.resolved_array("fee_rate")
    lots = dataset.resolved_array("lot_size")
    due = dataset.resolved_array("funding_due")
    counts = dataset.resolved_array("funding_event_count")
    oracle = dataset.resolved_array("index_price")
    timestamps = dataset.timestamps.astype("int64")
    available = dataset.resolved_array("available_at").astype("int64")
    for event in tape.events:
        i = event.index
        if (
            int(timestamps[i]) != event.timestamp_ns
            or event.available_at_ns != event.timestamp_ns
            or not (available[i] == event.timestamp_ns).all()
        ):
            raise ValueError(
                "multi-collateral Dataset timestamp or availability differs"
            )
        for j, (row, rule) in enumerate(
            zip(event.rows, policy.liquidation_rules, strict=True)
        ):
            funded = row.funding_price_quote is not None
            if (
                marks[i, j] != float(row.mark_price)
                or fees[i, j] != float(rule.execution_fee_rate)
                or legacy_fees[i, j] != float(rule.execution_fee_rate)
                or lots[i, j] != float(rule.lot_size)
                or bool(due[i, j]) != funded
                or int(counts[i, j]) != int(funded)
                or dataset.funding_rate[i, j] != float(row.funding_rate)
                or dataset.funding_price_rate[i, j]
                != (
                    0.0
                    if row.funding_price_quote is None
                    else float(row.funding_price_quote * row.funding_rate)
                )
                or (
                    row.funding_price_quote is not None
                    and oracle[i, j] != float(row.funding_price_quote)
                )
            ):
                raise ValueError(
                    "multi-collateral Dataset mark, fee, lot or funding evidence differs"
                )


def load_published_multi_collateral_inputs(
    *,
    dataset_artifact_root: str | Path,
    expected_dataset_artifact_digest: str,
    tape_payload: object,
    expected_tape_digest: str,
    policy: MultiCollateralEventPolicy,
    expected_policy_digest: str,
) -> tuple[PublishedDatasetArtifact, MarketDataset, MultiCollateralEventTape]:
    _pin(expected_dataset_artifact_digest, "published Dataset artifact")
    _pin(expected_policy_digest, "multi-collateral event policy")
    if (
        type(policy) is not MultiCollateralEventPolicy
        or policy.digest != expected_policy_digest
    ):
        raise ValueError("multi-collateral event policy digest differs")
    tape = MultiCollateralEventTape.from_payload(
        tape_payload, expected_digest=expected_tape_digest
    )
    tape.require_policy(
        policy,
        expected_policy_digest=expected_policy_digest,
        expected_tape_digest=expected_tape_digest,
    )
    artifact, dataset = load_published_market_dataset_artifact(dataset_artifact_root)
    if artifact.artifact_digest != expected_dataset_artifact_digest:
        raise ValueError("published Dataset artifact digest differs")
    _verify(dataset, tape, policy)
    return artifact, dataset, tape


def build_published_multi_collateral_session(
    *,
    dataset_artifact_root: str | Path,
    expected_dataset_artifact_digest: str,
    tape_payload: object,
    expected_tape_digest: str,
    policy: MultiCollateralEventPolicy,
    expected_policy_digest: str,
) -> MultiCollateralSession:
    """Open only the verified tape and Dataset pair; no new ledger."""
    artifact, _, tape = load_published_multi_collateral_inputs(
        dataset_artifact_root=dataset_artifact_root,
        expected_dataset_artifact_digest=expected_dataset_artifact_digest,
        tape_payload=tape_payload,
        expected_tape_digest=expected_tape_digest,
        policy=policy,
        expected_policy_digest=expected_policy_digest,
    )
    return MultiCollateralSession.open(
        tape,
        policy,
        expected_tape_digest=expected_tape_digest,
        expected_policy_digest=expected_policy_digest,
        published_dataset_artifact_digest=artifact.artifact_digest,
    )
