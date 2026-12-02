"""Bind a published feature Dataset to an independently pinned exact event tape.

No tape is reconstructed from OHLC bars. The explicit Dataset provenance binds
all exact event inputs before the Dataset ID is assigned, avoiding a digest
cycle. Hashes establish content correspondence, not real venue authentication.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.artifacts.publication import (
    PublishedDatasetArtifact,
    load_published_market_dataset_artifact,
)
from trade_rl.data.contracts import MarketCalendarKind, VolumeUnit
from trade_rl.data.identity import parse_identity_json
from trade_rl.data.market import MarketDataset
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidRules

if TYPE_CHECKING:
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
    )
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        HyperliquidCollateralSession,
    )

_BINDING_KEY = "hyperliquid_event_binding"
_BINDING_SCHEMA = "hyperliquid_event_dataset_binding_v1"


def hyperliquid_tape_provenance(tape: HyperliquidEventTape) -> dict[str, object]:
    """Provide Dataset identity provenance before binding the final Dataset ID.

    A producer may use a placeholder Dataset ID for this step only. All fields
    except the recursively embedded Dataset ID are committed; the final tape
    must replace that placeholder in both market and hourly funding events.
    """
    if type(tape) is not HyperliquidEventTape:
        raise ValueError("expected a native Hyperliquid event tape")
    events = []
    for event in tape.events:
        payload = event.payload()
        del payload["dataset_id"]
        funding = []
        for row in event.funding:
            data = row.payload()
            del data["dataset_id"]
            funding.append(data)
        payload["funding"] = funding
        events.append(payload)
    return {
        _BINDING_KEY: {
            "schema": _BINDING_SCHEMA,
            "events_digest": content_digest(events),
        },
    }


def _verify_correspondence(
    dataset: MarketDataset, tape: HyperliquidEventTape, rules: HyperliquidRules
) -> None:
    first, last = tape.events[0], tape.events[-1]
    if (
        not dataset.identity_verified
        or first.dataset_id != dataset.dataset_id
        or first.rules_digest != rules.digest
        or dataset.symbols != tuple(row.symbol for row in first.rows)
        or dataset.symbols != tuple(asset.name for asset in rules.assets)
    ):
        raise ValueError("event tape dataset identity or rule roster mismatch")
    assert dataset.identity_payload_json is not None
    provenance = hyperliquid_tape_provenance(tape)
    if (
        parse_identity_json(dataset.identity_payload_json).get(_BINDING_KEY)
        != provenance[_BINDING_KEY]
    ):
        raise ValueError("published Dataset event provenance differs from exact tape")
    if (
        dataset.calendar_kind != MarketCalendarKind.CONTINUOUS
        or last.index >= dataset.n_bars
        or dataset.funding_price_rate is None
        or any(unit != VolumeUnit.BASE_ASSET for unit in dataset.volume_units)
        or not (dataset.resolved_array("contract_multipliers") == 1).all()
    ):
        raise ValueError("unsupported event Dataset clock, units, funding or window")
    rules._require_time(first.timestamp_ns)
    rules._require_time(last.timestamp_ns)
    marks = dataset.resolved_array("mark_price")
    oracle = dataset.resolved_array("index_price")
    fees = dataset.resolved_array("taker_fee_rate")
    lots = dataset.resolved_array("lot_size")
    due = dataset.resolved_array("funding_due")
    counts = dataset.resolved_array("funding_event_count")
    availability = dataset.resolved_array("available_at").astype("int64")
    timestamps = dataset.timestamps.astype("int64")
    masks = (
        dataset.tradable,
        *(
            dataset.resolved_array(name)
            for name in (
                "symbol_active",
                "information_available",
                "buy_allowed",
                "sell_allowed",
            )
        ),
    )
    dividends = dataset.resolved_array("dividend")
    splits = dataset.resolved_array("split_factor")
    cash_rates = dataset.resolved_array("cash_rate")
    borrow_rates = dataset.resolved_array("borrow_rate")
    for event in tape.events:
        i = event.index
        if (
            (dividends[i] != 0).any()
            or (splits[i] != 1).any()
            or cash_rates[i] != 0
            or (borrow_rates[i] != 0).any()
        ):
            raise ValueError(
                "event Dataset contains unsupported non-perpetual economics"
            )
        if (
            int(timestamps[i]) != event.timestamp_ns
            or event.available_at_ns != event.timestamp_ns
            or not (availability[i] == event.timestamp_ns).all()
            or not all(mask[i].all() for mask in masks)
        ):
            raise ValueError("event timestamp, availability or tradability mismatch")
        hourly = bool(event.funding)
        for j, row in enumerate(event.rows):
            f = event.funding[j] if hourly else None
            # Dataset fields are binary64 projections of the independently
            # committed exact event values, not another accounting authority.
            if (
                marks[i, j] != float(row.mark_price)
                or fees[i, j] != float(row.taker_fee_rate)
                or lots[i, j] != float(rules.assets[j].lot_size)
                or bool(due[i, j]) != hourly
                or int(counts[i, j]) != int(hourly)
                or dataset.funding_rate[i, j]
                != (0.0 if f is None else float(f.hourly_rate))
                or dataset.funding_price_rate[i, j]
                != (0.0 if f is None else float(f.oracle_price * f.hourly_rate))
                or (f is not None and oracle[i, j] != float(f.oracle_price))
            ):
                raise ValueError(
                    "event mark, fee, lot or hourly funding evidence mismatch"
                )


def load_published_hyperliquid_inputs(
    *,
    dataset_artifact_root: str | Path,
    expected_dataset_artifact_digest: str,
    tape_payload: object,
    expected_tape_digest: str,
    rules: HyperliquidRules,
) -> tuple[PublishedDatasetArtifact, MarketDataset, HyperliquidEventTape]:
    """Load one verified Dataset and exact tape, with independently pinned IDs.

    Only the returned Dataset/tape pair is admitted. No path is reopened for a
    second identity check, and no later artifact mutation is ruled out.
    """
    for field, digest in (
        ("Dataset artifact", expected_dataset_artifact_digest),
        ("event tape", expected_tape_digest),
    ):
        if type(digest) is not str or digest == "0" * 64:
            raise ValueError(f"{field} requires a native non-null digest")
        require_sha256(digest, field=field)
    if type(rules) is not HyperliquidRules:
        raise ValueError("expected native pinned Hyperliquid rules")
    tape = HyperliquidEventTape.from_payload(
        tape_payload, expected_digest=expected_tape_digest
    )
    artifact, dataset = load_published_market_dataset_artifact(dataset_artifact_root)
    if artifact.artifact_digest != expected_dataset_artifact_digest:
        raise ValueError("published Dataset artifact digest mismatch")
    _verify_correspondence(dataset, tape, rules)
    return artifact, dataset, tape


def build_published_hyperliquid_collateral_session(
    *,
    dataset_artifact_root: str | Path,
    expected_dataset_artifact_digest: str,
    tape_payload: object,
    expected_tape_digest: str,
    policy: HyperliquidCollateralPolicy,
    expected_policy_digest: str,
) -> HyperliquidCollateralSession:
    """Admit both independent publications before constructing scoped state."""
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
    )
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        HyperliquidCollateralSession,
    )

    if (
        type(policy) is not HyperliquidCollateralPolicy
        or policy.digest != expected_policy_digest
    ):
        raise ValueError("published collateral policy digest differs")
    artifact, _, tape = load_published_hyperliquid_inputs(
        dataset_artifact_root=dataset_artifact_root,
        expected_dataset_artifact_digest=expected_dataset_artifact_digest,
        tape_payload=tape_payload,
        expected_tape_digest=expected_tape_digest,
        rules=policy.rules,
    )
    return HyperliquidCollateralSession.open(
        tape,
        policy,
        expected_tape_digest=expected_tape_digest,
        expected_policy_digest=expected_policy_digest,
        published_dataset_artifact_digest=artifact.artifact_digest,
    )
