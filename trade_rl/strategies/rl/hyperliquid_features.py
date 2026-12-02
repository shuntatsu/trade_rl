"""Frozen, actor-window-only Dataset features for offline product-wallet PPO.

The published-input consumer verifies artifact and event economics before
constructing a view. This module owns feature layout and fitting, not execution
or source authentication. No evaluation-row statistics are fitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.market import MarketDataset
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.stateful.hyperliquid_session import HyperliquidSessionConfig
from trade_rl.strategies.rl.ppo_normalization import (
    PPOFeatureNormalizer,
    fit_ppo_feature_normalizer,
)

_SCHEMA = "hyperliquid_product_feature_transform_v1"
FEATURE_LAYOUT = (
    "symbol_major_local_standardized",
    "symbol_major_local_available",
    "symbol_major_local_staleness",
    "global_standardized",
    "global_available",
    "global_staleness_hours",
)


def _pin(value: str, field: str) -> None:
    if type(value) is not str or value == "0" * 64:
        raise ValueError(f"{field} requires a native non-null digest")
    require_sha256(value, field=field)


def _actor_window(
    dataset: MarketDataset,
    tape: HyperliquidEventTape,
    config: HyperliquidSessionConfig,
) -> tuple[int, int]:
    """Check the immutable feature source and exclude terminal reserve rows."""
    if (
        type(dataset) is not MarketDataset
        or type(tape) is not HyperliquidEventTape
        or type(config) is not HyperliquidSessionConfig
        or not dataset.identity_verified
    ):
        raise ValueError("product feature view requires a verified native Dataset")
    first, last = tape.events[0], tape.events[-1]
    if (
        first.dataset_id != dataset.dataset_id
        or tuple(row.symbol for row in first.rows) != dataset.symbols
        or last.index >= dataset.n_bars
    ):
        raise ValueError("product feature Dataset/tape identity or roster differs")
    stop = last.index - config.terminal_reserve_events
    if not first.index < stop < last.index:
        raise ValueError("product feature actor fit scope is empty or invalid")
    indices = slice(first.index, last.index + 1)
    timestamps = dataset.timestamps[indices].astype(np.int64)
    if (
        not np.array_equal(
            timestamps, tuple(event.timestamp_ns for event in tape.events)
        )
        or not np.all(
            dataset.resolved_array("available_at")[indices]
            == dataset.timestamps[indices, None]
        )
        or not dataset.resolved_array("information_available")[indices].all()
    ):
        raise ValueError("product feature Dataset clock/availability differs from tape")
    if any(name.startswith("xa_") for name in dataset.global_feature_names):
        raise ValueError("retrospective cross-asset globals are not supported")
    return first.index, stop


@dataclass(frozen=True, slots=True)
class HyperliquidFeatureTransform:
    training_artifact_digest: str
    training_tape_digest: str
    training_terminal_ns: int
    symbols: tuple[str, ...]
    feature_config_digest: str
    local: PPOFeatureNormalizer
    global_names: tuple[str, ...]
    global_mean: tuple[float, ...]
    global_scale: tuple[float, ...]
    global_counts: tuple[int, ...]

    def __post_init__(self) -> None:
        _pin(self.training_artifact_digest, "training artifact")
        _pin(self.training_tape_digest, "training tape")
        if type(self.feature_config_digest) is not str:
            raise ValueError("feature config digest must be native")
        require_sha256(self.feature_config_digest, field="feature config digest")
        if (
            type(self.training_terminal_ns) is not int
            or not 0 <= self.training_terminal_ns < 2**63
            or type(self.local) is not PPOFeatureNormalizer
            or type(self.symbols) is not tuple
            or not self.symbols
            or any(type(name) is not str or not name for name in self.symbols)
            or len(set(self.symbols)) != len(self.symbols)
            or self.local.fit_symbol_indices != tuple(range(len(self.symbols)))
            or type(self.global_names) is not tuple
            or any(
                type(name) is not str or not name or name.startswith("xa_")
                for name in self.global_names
            )
            or len(set(self.global_names)) != len(self.global_names)
        ):
            raise ValueError("invalid product feature transform identity or roster")
        count = len(self.global_names)
        if (
            any(
                type(row) is not tuple or len(row) != count
                for row in (self.global_mean, self.global_scale, self.global_counts)
            )
            or any(
                type(v) is not float or not math.isfinite(v)
                for v in self.global_mean + self.global_scale
            )
            or any(v <= 0 for v in self.global_scale)
            or any(
                type(v) is not int
                or not 0 < v <= self.local.stop_index - self.local.start_index
                for v in self.global_counts
            )
        ):
            raise ValueError("invalid product global feature statistics")

    @property
    def width(self) -> int:
        return 3 * (
            len(self.symbols) * len(self.local.feature_indices) + len(self.global_names)
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "training_artifact_digest": self.training_artifact_digest,
            "training_tape_digest": self.training_tape_digest,
            "training_terminal_ns": self.training_terminal_ns,
            "symbols": list(self.symbols),
            "feature_config_digest": self.feature_config_digest,
            "local": self.local.to_payload(),
            "global_names": list(self.global_names),
            "global_mean": list(self.global_mean),
            "global_scale": list(self.global_scale),
            "global_counts": list(self.global_counts),
            "layout": list(FEATURE_LAYOUT),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def fit_hyperliquid_feature_transform(
    dataset: MarketDataset,
    tape: HyperliquidEventTape,
    *,
    dataset_artifact_digest: str,
    config: HyperliquidSessionConfig,
) -> HyperliquidFeatureTransform:
    """Fit on all ordered local/global features of the declared actor window."""
    _pin(dataset_artifact_digest, "Dataset artifact")
    start, stop = _actor_window(dataset, tape, config)
    local = fit_ppo_feature_normalizer(
        dataset,
        feature_indices=tuple(range(dataset.n_features)),
        fit_symbol_indices=tuple(range(dataset.n_symbols)),
        start_index=start,
        stop_index=stop,
    )
    global_values = dataset.global_features[start:stop].astype(np.float64)
    global_mask = dataset.resolved_array("global_feature_available")[start:stop]
    means: list[float] = []
    scales: list[float] = []
    counts: list[int] = []
    for i in range(global_values.shape[1]):
        usable = global_values[:, i][global_mask[:, i]]
        if not usable.size:
            raise ValueError("every global feature requires usable actor fit values")
        mean = float(np.mean(usable, dtype=np.float64))
        scale = float(np.std(usable, dtype=np.float64))
        means.append(mean)
        scales.append(scale if scale > 1e-12 else 1.0)
        counts.append(int(usable.size))
    return HyperliquidFeatureTransform(
        dataset_artifact_digest,
        tape.digest,
        tape.events[-1].timestamp_ns,
        dataset.symbols,
        dataset.feature_config_digest,
        local,
        dataset.global_feature_names,
        tuple(means),
        tuple(scales),
        tuple(counts),
    )


@dataclass(frozen=True, slots=True)
class HyperliquidFeatureView:
    """A verified Dataset's current-row observation under one fitted transform."""

    dataset: MarketDataset
    tape: HyperliquidEventTape
    dataset_artifact_digest: str
    transform: HyperliquidFeatureTransform
    config: HyperliquidSessionConfig

    def __post_init__(self) -> None:
        _pin(self.dataset_artifact_digest, "Dataset artifact")
        start, stop = _actor_window(self.dataset, self.tape, self.config)
        t = self.transform
        d = self.dataset
        if (
            type(t) is not HyperliquidFeatureTransform
            or d.symbols != t.symbols
            or d.feature_names != t.local.feature_names
            or tuple(range(d.n_features)) != t.local.feature_indices
            or d.global_feature_names != t.global_names
            or d.feature_config_digest != t.feature_config_digest
        ):
            raise ValueError("product feature schema differs from fitted transform")
        if self.tape.digest == t.training_tape_digest:
            if (
                self.dataset_artifact_digest != t.training_artifact_digest
                or self.tape.events[-1].timestamp_ns != t.training_terminal_ns
            ):
                raise ValueError("training feature artifact/terminal pin differs")
            t.local.validate_training_scope(d, tuple(range(d.n_symbols)), start, stop)
        elif (
            self.dataset_artifact_digest == t.training_artifact_digest
            or d.dataset_id == t.local.source_dataset_id
            or self.tape.events[0].timestamp_ns <= t.training_terminal_ns
        ):
            raise ValueError(
                "evaluation features require a strictly later separate tape"
            )

    def require_training_fit(self) -> None:
        """Recompute only the original actor fit before training or model load."""
        if self.tape.digest != self.transform.training_tape_digest:
            raise ValueError("product training requires its own fitted feature scope")
        fitted = fit_hyperliquid_feature_transform(
            self.dataset,
            self.tape,
            dataset_artifact_digest=self.dataset_artifact_digest,
            config=self.config,
        )
        if fitted.digest != self.transform.digest:
            raise ValueError("product fitted feature statistics differ from actor rows")

    @property
    def width(self) -> int:
        return self.transform.width

    def semantic_payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_fitted_feature_observation_v1",
            "transform": self.transform.payload(),
            "transform_digest": self.transform.digest,
        }

    def context_payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_feature_view_v1",
            "dataset_id": self.dataset.dataset_id,
            "dataset_artifact_digest": self.dataset_artifact_digest,
            "tape_digest": self.tape.digest,
            "config_digest": self.config.digest,
            "semantics": self.semantic_payload(),
        }

    def observe(self, index: int, *, terminated: bool) -> np.ndarray:
        if (
            type(index) is not int
            or type(terminated) is not bool
            or not self.tape.events[0].index <= index <= self.tape.events[-1].index
        ):
            raise ValueError("product feature row is outside the admitted tape")
        if terminated:
            return np.zeros(self.width, dtype=np.float32)
        if index >= self.tape.events[-1].index - self.config.terminal_reserve_events:
            raise ValueError("nonterminal feature observation outside actor window")
        d, t = self.dataset, self.transform
        local_mask = d.feature_available[index]
        local = np.asarray(
            [
                t.local.transform(d.features[index, i], local_mask[i])
                for i in range(d.n_symbols)
            ],
            dtype=np.float64,
        )
        global_mask = d.resolved_array("global_feature_available")[index]
        globals_ = np.zeros(len(t.global_names), dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            globals_[global_mask] = (
                d.global_features[index, global_mask]
                - np.asarray(t.global_mean)[global_mask]
            ) / np.asarray(t.global_scale)[global_mask]
            values = np.concatenate(
                (
                    local.ravel(),
                    local_mask.ravel(),
                    d.resolved_array("feature_staleness")[index].ravel(),
                    globals_,
                    global_mask,
                    d.resolved_array("global_feature_staleness_hours")[index],
                )
            ).astype(np.float32)
        if values.shape != (self.width,) or not np.isfinite(values).all():
            raise ValueError("product features are not representable as float32")
        return values
