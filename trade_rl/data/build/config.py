"""Strict JSON configuration for maintained market dataset builds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import ClassVar

from trade_rl.artifacts.canonical import strict_json_loads
from trade_rl.data.build.economics import ExecutionEconomicsProfile
from trade_rl.data.contracts import (
    FeatureAlignment,
    FeatureKind,
    FeatureSpec,
    IchimokuPeriods,
    InstrumentContract,
    MACDPeriods,
    MarketBuildConfig,
    NormalizationMode,
    VolumeUnit,
)


@dataclass(frozen=True, slots=True)
class MarketDatasetBuildRequest:
    JSON_FIELDS: ClassVar[tuple[str, ...]] = (
        "source_root",
        *MarketBuildConfig.JSON_FIELDS,
        "instruments",
        "execution_economics",
    )

    source_root: Path
    config: MarketBuildConfig
    instruments: tuple[InstrumentContract, ...]
    execution_economics: ExecutionEconomicsProfile | None = None


def _mapping(value: object, *, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _list(value: object, *, field: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    return value


def _string(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _integer(value: object, *, field: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _number(value: object, *, field: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    try:
        return float(value)
    except OverflowError as error:
        raise ValueError(f"{field} must be finite") from error


def _optional_string(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    return _string(value, field=field)


def _aware_datetime(value: object, *, field: str) -> datetime:
    raw = _string(value, field=field)
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 datetime") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed


def _reject_unknown(
    value: Mapping[str, object],
    *,
    allowed: set[str],
    field: str,
) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{field} contains unknown fields: {unknown}")


def _ichimoku_periods(value: object, *, field: str) -> IchimokuPeriods:
    item = _mapping(value, field=field)
    names = ("tenkan_period", "kijun_period", "span_b_period", "displacement")
    if (
        set(item) != {"schema_version", *names}
        or item.get("schema_version") != "ichimoku_periods_v1"
    ):
        raise ValueError(f"{field} requires the complete ichimoku_periods_v1 profile")

    def integer(name: str) -> int:
        number = item[name]
        if type(number) is not int:
            raise ValueError(f"{field}.{name} must be a native integer")
        return number

    return IchimokuPeriods(*(integer(name) for name in names))


def _macd_periods(value: object, *, field: str) -> MACDPeriods:
    item = _mapping(value, field=field)
    names = ("fast_period", "slow_period", "signal_period")
    if (
        set(item) != {"schema_version", *names}
        or item.get("schema_version") != "macd_periods_v1"
    ):
        raise ValueError(f"{field} requires the complete macd_periods_v1 profile")

    def integer(name: str) -> int:
        number = item[name]
        if type(number) is not int:
            raise ValueError(f"{field}.{name} must be a native integer")
        return number

    return MACDPeriods(*(integer(name) for name in names))


def _explicit_smoothing_period(value: object, *, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be a native integer")
    return value


def _feature(value: object, *, index: int) -> FeatureSpec:
    field = f"features[{index}]"
    item = _mapping(value, field=field)
    _reject_unknown(
        item,
        allowed={
            "name",
            "kind",
            "lookback",
            "normalization",
            "normalization_window",
            "min_periods",
            "max_staleness_hours",
            "timeframe",
            "alignment",
            "ichimoku_periods",
            "macd_periods",
            "stochastic_smoothing_period",
        },
        field=field,
    )
    try:
        kind = FeatureKind(_string(item.get("kind"), field=f"{field}.kind"))
        normalization = NormalizationMode(
            _optional_string(
                item.get("normalization"),
                field=f"{field}.normalization",
            )
            or NormalizationMode.NONE.value
        )
        raw_alignment = _optional_string(
            item.get("alignment"), field=f"{field}.alignment"
        )
        alignment = None if raw_alignment is None else FeatureAlignment(raw_alignment)
    except ValueError as exc:
        raise ValueError(f"{field} contains an unsupported enum value") from exc
    return FeatureSpec(
        name=_string(item.get("name"), field=f"{field}.name"),
        kind=kind,
        lookback=_integer(item.get("lookback"), field=f"{field}.lookback", default=1),
        normalization=normalization,
        normalization_window=_integer(
            item.get("normalization_window"),
            field=f"{field}.normalization_window",
            default=1,
        ),
        min_periods=_integer(
            item.get("min_periods"),
            field=f"{field}.min_periods",
            default=1,
        ),
        max_staleness_hours=_number(
            item.get("max_staleness_hours"),
            field=f"{field}.max_staleness_hours",
            default=24.0,
        ),
        timeframe=_optional_string(item.get("timeframe"), field=f"{field}.timeframe"),
        alignment=alignment,
        ichimoku_periods=(
            _ichimoku_periods(
                item["ichimoku_periods"], field=f"{field}.ichimoku_periods"
            )
            if "ichimoku_periods" in item
            else None
        ),
        macd_periods=(
            _macd_periods(item["macd_periods"], field=f"{field}.macd_periods")
            if "macd_periods" in item
            else None
        ),
        stochastic_smoothing_period=(
            _explicit_smoothing_period(
                item["stochastic_smoothing_period"],
                field=f"{field}.stochastic_smoothing_period",
            )
            if "stochastic_smoothing_period" in item
            else None
        ),
    )


def _instrument(value: object, *, index: int) -> InstrumentContract:
    field = f"instruments[{index}]"
    item = _mapping(value, field=field)
    _reject_unknown(
        item,
        allowed={
            "symbol",
            "listed_at",
            "delisted_at",
            "volume_unit",
            "contract_multiplier",
        },
        field=field,
    )
    listed_at = _aware_datetime(item.get("listed_at"), field=f"{field}.listed_at")
    raw_delisted = item.get("delisted_at")
    delisted_at = (
        None
        if raw_delisted is None
        else _aware_datetime(raw_delisted, field=f"{field}.delisted_at")
    )
    try:
        volume_unit = VolumeUnit(
            _optional_string(item.get("volume_unit"), field=f"{field}.volume_unit")
            or VolumeUnit.BASE_ASSET.value
        )
    except ValueError as exc:
        raise ValueError(f"{field}.volume_unit is unsupported") from exc
    return InstrumentContract(
        symbol=_string(item.get("symbol"), field=f"{field}.symbol"),
        listed_at=listed_at,
        delisted_at=delisted_at,
        volume_unit=volume_unit,
        contract_multiplier=_number(
            item.get("contract_multiplier"),
            field=f"{field}.contract_multiplier",
            default=1.0,
        ),
    )


def load_market_build_request(path: str | Path) -> MarketDatasetBuildRequest:
    """Load and validate one JSON build request without permissive coercions."""

    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    try:
        payload = strict_json_loads(text)
    except RecursionError as error:
        raise ValueError("market build config exceeds JSON recursion limit") from error
    root = _mapping(payload, field="market build config")
    _reject_unknown(
        root,
        allowed=set(MarketDatasetBuildRequest.JSON_FIELDS),
        field="market build config",
    )
    features = tuple(
        _feature(value, index=index)
        for index, value in enumerate(_list(root.get("features"), field="features"))
    )
    instruments = tuple(
        _instrument(value, index=index)
        for index, value in enumerate(
            _list(root.get("instruments"), field="instruments")
        )
    )
    raw_execution_economics = root.get("execution_economics")
    execution_economics = (
        None
        if raw_execution_economics is None
        else ExecutionEconomicsProfile.from_payload(
            raw_execution_economics,
            field="execution_economics",
        )
    )
    source_root = Path(
        _string(root.get("source_root"), field="source_root")
    ).expanduser()
    if not source_root.is_absolute():
        source_root = config_path.parent / source_root
    return MarketDatasetBuildRequest(
        source_root=source_root.resolve(),
        config=MarketBuildConfig(
            base_timeframe=_string(
                root.get("base_timeframe"),
                field="base_timeframe",
            ),
            features=features,
            calendar_kind=(
                _optional_string(root.get("calendar_kind"), field="calendar_kind")
                or "continuous_24_7"
            ),
            session_periods_per_year=(
                None
                if root.get("session_periods_per_year") is None
                else _integer(
                    root.get("session_periods_per_year"),
                    field="session_periods_per_year",
                    default=0,
                )
            ),
            cross_asset_reference_symbol=_optional_string(
                root.get("cross_asset_reference_symbol"),
                field="cross_asset_reference_symbol",
            ),
        ),
        instruments=instruments,
        execution_economics=execution_economics,
    )
