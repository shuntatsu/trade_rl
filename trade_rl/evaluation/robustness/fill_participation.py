"""Ex-post gross order-fill participation across shared-cash replay accounts."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction

from trade_rl.data.contracts import VolumeUnit
from trade_rl.data.market import MarketDataset
from trade_rl.evaluation.replay import SharedCashReplayLedgerEvidence
from trade_rl.simulation.orders.model import OrderEvent


@dataclass(frozen=True, slots=True)
class FillParticipationRow:
    processing_index: int
    timestamp_ns: int
    symbol: str
    volume_unit: VolumeUnit
    fill_count: int
    gross_filled_notional: float
    gross_filled_volume: float
    market_volume: float | None
    participation: float | None
    exceeds_limit: bool | None


@dataclass(frozen=True, slots=True)
class FillParticipationAudit:
    account_count: int
    limit: float
    rows: tuple[FillParticipationRow, ...]

    @property
    def all_observed_within_limit(self) -> bool:
        """False for an exceedance or unknown denominator; empty rows are vacuous."""
        return all(row.exceeds_limit is False for row in self.rows)


def _positive_float(value: Fraction, field: str) -> float:
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} cannot be represented as float") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{field} cannot be represented as positive finite float")
    return result


def _timestamp_ns(dataset: MarketDataset, index: int) -> int:
    return int(dataset.timestamps[index].astype("datetime64[ns]").astype("int64"))


def _fills(
    dataset: MarketDataset, ledger: SharedCashReplayLedgerEvidence
) -> Iterator[OrderEvent]:
    if ledger.dataset_id != dataset.dataset_id:
        raise ValueError("ledger dataset identity mismatch")
    if ledger.schema_version not in {
        "shared_cash_replay_ledger_v1",
        "shared_cash_replay_ledger_v2",
    }:
        raise ValueError("unsupported ledger schema")
    if ledger.termination_reason is not None:
        raise ValueError("terminated ledger may contain non-order liquidation fills")
    if (
        not (0 <= ledger.start_index < ledger.stop_index < len(dataset.timestamps))
        or not ledger.intervals
    ):
        raise ValueError("invalid or empty ledger window")
    cursor = ledger.start_index
    for interval in ledger.intervals:
        if (
            interval.start_index != cursor
            or not cursor < interval.next_index <= ledger.stop_index
            or interval.termination_reason is not None
        ):
            raise ValueError("incomplete or terminated ledger interval")
        for sequence, event in enumerate(interval.order_events):
            if (
                event.sequence != sequence
                or event.dataset_id != ledger.dataset_id
                or event.execution_policy_digest != ledger.execution_policy_digest
                or not 0 <= event.symbol_index < len(dataset.symbols)
                or not cursor <= event.processing_index <= interval.next_index
                or event.timestamp_ns != _timestamp_ns(dataset, event.processing_index)
            ):
                raise ValueError("inconsistent ledger order event")
            if event.event_type in {"filled", "partial_fill"}:
                if (
                    event.processing_index <= cursor
                    or event.filled_quantity == 0
                    or event.filled_notional <= 0
                    or event.execution_price is None
                ):
                    raise ValueError("invalid order fill evidence")
                yield event
            elif event.filled_quantity != 0 or event.filled_notional != 0:
                raise ValueError("non-fill event carries filled volume")
        cursor = interval.next_index
    if cursor != ledger.stop_index:
        raise ValueError("incomplete ledger window")


def _validated_limit(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= 1
    ):
        raise ValueError("limit must be in (0, 1]")
    return float(value)


def audit_fill_participation(
    dataset: MarketDataset,
    ledgers: Mapping[str, SharedCashReplayLedgerEvidence],
    *,
    limit: float,
) -> FillParticipationAudit:
    """Compare gross simulated fills with final processing-bar market volume.

    Caller supplies distinct accounts over the same dataset and window. This
    is an ex-post diagnostic, not the causal execution capacity or proof of
    live liquidity. No target weights, netting across accounts, or minimum
    flow filters are used. Terminated ledgers are unsupported because forced
    liquidation is not recorded as an ordinary order fill.
    """
    limit = _validated_limit(limit)
    threshold = Fraction(str(limit))
    if not ledgers:
        raise ValueError("at least one account ledger is required")
    seen: set[int] = set()
    window: tuple[int, int] | None = None
    totals: dict[tuple[int, int], tuple[Fraction, Fraction, int]] = {}
    multipliers = dataset.resolved_array("contract_multipliers")
    available = dataset.resolved_array("information_available")
    for account, ledger in ledgers.items():
        if not isinstance(account, str) or not account.strip():
            raise ValueError("account identifier must be non-empty")
        if id(ledger) in seen:
            raise ValueError("same ledger object supplied for multiple accounts")
        seen.add(id(ledger))
        current_window = (ledger.start_index, ledger.stop_index)
        if window is not None and window != current_window:
            raise ValueError("account ledger windows must match")
        window = current_window
        for event in _fills(dataset, ledger):
            symbol = event.symbol_index
            key = (event.processing_index, symbol)
            notional = Fraction(str(event.filled_notional))
            quantity = abs(Fraction(str(event.filled_quantity)))
            unit = dataset.volume_units[symbol]
            if unit is VolumeUnit.QUOTE_NOTIONAL:
                volume = notional
            elif unit is VolumeUnit.BASE_ASSET:
                volume = quantity * Fraction(str(float(multipliers[symbol])))
            else:
                volume = quantity
            prev_notional, prev_volume, count = totals.get(
                key, (Fraction(0), Fraction(0), 0)
            )
            totals[key] = (prev_notional + notional, prev_volume + volume, count + 1)

    rows = []
    for (index, symbol), (notional, volume, count) in sorted(totals.items()):
        market_volume = (
            float(dataset.volume[index, symbol]) if available[index, symbol] else None
        )
        ratio = (
            volume / Fraction(str(market_volume))
            if market_volume is not None and market_volume > 0
            else None
        )
        rows.append(
            FillParticipationRow(
                processing_index=index,
                timestamp_ns=_timestamp_ns(dataset, index),
                symbol=dataset.symbols[symbol],
                volume_unit=dataset.volume_units[symbol],
                fill_count=count,
                gross_filled_notional=_positive_float(
                    notional, "gross filled notional"
                ),
                gross_filled_volume=_positive_float(volume, "gross filled volume"),
                market_volume=market_volume,
                participation=None
                if ratio is None
                else _positive_float(ratio, "participation"),
                exceeds_limit=None if ratio is None else ratio > threshold,
            )
        )
    return FillParticipationAudit(len(ledgers), limit, tuple(rows))
