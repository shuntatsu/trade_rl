"""Admit a published Dataset with separately supplied exact credit events.

Dataset fields are projections, not a second ledger. Quote borrowing rates,
executable prices and capacities are explicit event inputs, never inferred
from the Dataset's cash yield, OHLC or bar volume.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.artifacts.publication import (
    PublishedDatasetArtifact,
    load_published_market_dataset_artifact,
)
from trade_rl.data.contracts import MarketCalendarKind, VolumeUnit
from trade_rl.data.identity import parse_identity_json
from trade_rl.data.market import MarketDataset
from trade_rl.simulation.product_accounts.credit_event import CreditEventPolicy, _pin
from trade_rl.simulation.product_accounts.credit_margin import CreditLimitPolicy
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.simulation.stateful.credit_session import (
    CreditTargetSession,
    CreditTargetSessionConfig,
)

if TYPE_CHECKING:
    from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
    from trade_rl.strategies.rl.credit_env import CreditPortfolioGymEnv
    from trade_rl.strategies.rl.credit_features import CreditFeatureTransform

_BINDING = "credit_event_binding"


def credit_tape_provenance(
    tape: CreditEventTape, policy: CreditEventPolicy
) -> dict[str, object]:
    """Commit the exact events and rule fields, excluding recursive Dataset IDs.

    Rule identity depends on Dataset identity; event identity in turn depends
    on the rule digest. Include the complete policy preimage with only each
    rule's embedded Dataset ID removed, rather than omit policy semantics.
    """
    if type(tape) is not CreditEventTape:
        raise ValueError("expected native credit tape")
    tape.require_policy(policy)
    if policy.binance_hourly_interest and not policy.binance_order_execution:
        raise ValueError(
            "published credit Dataset requires ACT/365F or Binance hourly order execution"
        )
    policy_payload = policy.payload()
    rules = []
    for rule in policy.rules:
        p = rule.payload()
        del p["dataset_id"]
        rules.append(p)
    policy_payload["rules"] = rules
    events = []
    for event in tape.events:
        p = event.payload()
        del p["dataset_id"]
        del p["policy_digest"]
        events.append(p)
    return {
        _BINDING: {
            "schema": "local_credit_binance_hourly_dataset_binding_v1"
            if policy.binance_order_execution
            else "local_credit_dataset_binding_v1",
            "normalized_policy_digest": content_digest(policy_payload),
            "events_digest": content_digest(events),
            "rate_semantics": (
                "exact_quote_first_hourly_tape_only_annual_dataset_borrow_rate_zero"
                if policy.binance_order_execution
                else "observed_annual_base_borrow_and_separate_quote_borrow_act365f"
            ),
        }
    }


def _verify(
    dataset: MarketDataset,
    tape: CreditEventTape,
    policy: CreditEventPolicy,
    limits: CreditLimitPolicy,
) -> None:
    first, last = tape.events[0], tape.events[-1]
    # The same flat account construction checks limit/policy roster and the
    # reservation policy digest. It is only validation, not a training run.
    tape.open_flat(
        policy=policy,
        limits=limits,
        initial_quote=Fraction(1),
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
    )
    if (
        not dataset.identity_verified
        or first.dataset_id != dataset.dataset_id
        or dataset.symbols != tuple(row.asset for row in first.rows)
        or dataset.calendar_kind != MarketCalendarKind.CONTINUOUS
        or last.index >= dataset.n_bars
        or any(unit != VolumeUnit.BASE_ASSET for unit in dataset.volume_units)
        or not (dataset.resolved_array("contract_multipliers") == 1).all()
    ):
        raise ValueError("credit Dataset identity, units, roster or window differs")
    assert dataset.identity_payload_json is not None
    if (
        parse_identity_json(dataset.identity_payload_json).get(_BINDING)
        != credit_tape_provenance(tape, policy)[_BINDING]
    ):
        raise ValueError("credit Dataset provenance differs from exact tape and policy")
    window = slice(first.index, last.index + 1)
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
    if not all(mask[window].all() for mask in masks):
        raise ValueError(
            "credit Dataset has unsupported unavailable, inactive or borrowing mask"
        )
    # The Dataset base-borrow mask projects the observed sell-side new-loan
    # flag, not a trade ban or a promise of executable borrowing. Quote-side
    # permissions and exact debt ceilings are supplied only by the pinned tape.
    borrow_mask = dataset.resolved_array("borrow_available")
    if first.borrowing is None and not borrow_mask[window].all():
        raise ValueError("static credit Dataset has unsupported borrowing mask")
    # Corporate actions, futures funding, cash yield and venue tick/minimum-
    # notional/participation constraints remain unsupported. Do not ignore them.
    zero_fields = (
        "funding_due",
        "funding_event_count",
        "dividend",
        "cash_rate",
        "tick_size",
        "minimum_notional",
        "maker_fee_rate",
        "spread_rate",
    )
    unit_fields = ("split_factor", "delisting_recovery", "max_participation_rate")
    if (
        any((dataset.resolved_array(name)[window] != 0).any() for name in zero_fields)
        or any(
            (dataset.resolved_array(name)[window] != 1).any() for name in unit_fields
        )
        or (dataset.funding_rate[window] != 0).any()
        or (
            dataset.funding_price_rate is not None
            and (dataset.funding_price_rate[window] != 0).any()
        )
    ):
        raise ValueError(
            "credit Dataset contains unsupported product economics or execution constraints"
        )
    timestamps = dataset.timestamps.astype("int64")
    availability = dataset.resolved_array("available_at").astype("int64")
    marks = dataset.resolved_array("mark_price")
    fees = dataset.resolved_array("taker_fee_rate")
    legacy_fees = dataset.resolved_array("fee_rate")
    lots = dataset.resolved_array("lot_size")
    rates = dataset.resolved_array("borrow_rate")
    if policy.binance_order_execution and (rates[window] != 0).any():
        raise ValueError(
            "Binance hourly credit Dataset requires zero annual borrow_rate"
        )
    for event in tape.events:
        i = event.index
        if (
            int(timestamps[i]) != event.timestamp_ns
            or event.available_at_ns != event.timestamp_ns
            or not (availability[i] == event.timestamp_ns).all()
        ):
            raise ValueError("credit Dataset event timestamp or availability differs")
        if (
            event.borrowing is not None
            and tuple(bool(v) for v in borrow_mask[i])
            != event.borrowing.sell_borrow_allowed
        ):
            raise ValueError(
                "credit Dataset borrowing direction mask differs from tape"
            )
        for j, row in enumerate(event.rows):
            if (
                marks[i, j] != float(row.mark_price)
                or fees[i, j] != float(row.taker_fee_rate)
                or legacy_fees[i, j] not in (0.0, float(row.taker_fee_rate))
                or lots[i, j] != float(policy.rules[j].lot_size)
                or rates[i, j] != float(event.next_annual_rates[j + 1])
            ):
                raise ValueError(
                    "credit Dataset mark, fee, lot or borrowing-rate projection differs"
                )


def load_published_credit_inputs(
    *,
    dataset_artifact_root: str | Path,
    expected_dataset_artifact_digest: str,
    tape_payload: object,
    expected_tape_digest: str,
    policy: CreditEventPolicy,
    limits: CreditLimitPolicy,
) -> tuple[PublishedDatasetArtifact, MarketDataset, CreditEventTape]:
    """Load one independently pinned Dataset and exact credit tape in one pass."""
    _pin(expected_dataset_artifact_digest, "Dataset artifact")
    tape = CreditEventTape.from_payload(
        tape_payload, expected_digest=expected_tape_digest
    )
    artifact, dataset = load_published_market_dataset_artifact(dataset_artifact_root)
    if artifact.artifact_digest != expected_dataset_artifact_digest:
        raise ValueError("published credit Dataset artifact digest mismatch")
    _verify(dataset, tape, policy, limits)
    return artifact, dataset, tape


def build_published_credit_session(
    *,
    dataset_artifact_root: str | Path,
    expected_dataset_artifact_digest: str,
    tape_payload: object,
    expected_tape_digest: str,
    policy: CreditEventPolicy,
    limits: CreditLimitPolicy,
    config: CreditTargetSessionConfig,
) -> CreditTargetSession:
    """Admit both pinned publications before constructing a fresh target session."""
    artifact, _, tape = load_published_credit_inputs(
        dataset_artifact_root=dataset_artifact_root,
        expected_dataset_artifact_digest=expected_dataset_artifact_digest,
        tape_payload=tape_payload,
        expected_tape_digest=expected_tape_digest,
        policy=policy,
        limits=limits,
    )
    return CreditTargetSession(
        tape,
        policy,
        limits,
        config=config,
        expected_tape_digest=expected_tape_digest,
        expected_policy_digest=policy.digest,
        published_dataset_artifact_digest=artifact.artifact_digest,
    )


def build_published_credit_gym(
    *,
    dataset_artifact_root: str | Path,
    expected_dataset_artifact_digest: str,
    tape_payload: object,
    expected_tape_digest: str,
    policy: CreditEventPolicy,
    limits: CreditLimitPolicy,
    config: CreditTargetSessionConfig,
    exposure_grid: ExposureActionGrid,
    fit_features: bool = False,
    feature_transform: CreditFeatureTransform | None = None,
) -> CreditPortfolioGymEnv:
    """Verify both publications before allocating the credit Gym context."""
    if type(fit_features) is not bool or (
        fit_features and feature_transform is not None
    ):
        raise ValueError("credit feature fit and frozen transform modes are exclusive")
    artifact, dataset, tape = load_published_credit_inputs(
        dataset_artifact_root=dataset_artifact_root,
        expected_dataset_artifact_digest=expected_dataset_artifact_digest,
        tape_payload=tape_payload,
        expected_tape_digest=expected_tape_digest,
        policy=policy,
        limits=limits,
    )
    from trade_rl.strategies.rl.credit_env import CreditPortfolioGymEnv
    from trade_rl.strategies.rl.credit_features import (
        CreditFeatureView,
        fit_credit_feature_transform,
    )

    if fit_features:
        feature_transform = fit_credit_feature_transform(
            dataset,
            tape,
            dataset_artifact_digest=artifact.artifact_digest,
            config=config,
        )
    view = (
        None
        if feature_transform is None
        else CreditFeatureView(
            dataset,
            tape,
            artifact.artifact_digest,
            feature_transform,
            config,
        )
    )
    return CreditPortfolioGymEnv(
        tape,
        policy,
        limits,
        config=config,
        exposure_grid=exposure_grid,
        expected_tape_digest=expected_tape_digest,
        expected_policy_digest=policy.digest,
        published_dataset_artifact_digest=artifact.artifact_digest,
        feature_view=view,
    )
