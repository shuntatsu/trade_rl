"""Actor-window-only fitted features for the offline partition Gym.

Dataset bytes and exact partition event economics are admitted by evaluation.
This view owns only a frozen feature projection, not financial state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.market import MarketDataset
from trade_rl.simulation.product_accounts._values import record, require_payload
from trade_rl.simulation.product_accounts.event import _digest as _pin
from trade_rl.simulation.product_accounts.event_tape import (
    HyperliquidEventTape,
)
from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
    HyperliquidPartitionEpisodeConfig,
)
from trade_rl.strategies.rl.ppo_normalization import (
    PPOFeatureNormalizer,
    fit_ppo_feature_normalizer,
)

FEATURE_LAYOUT = (
    "symbol_major_local_standardized",
    "symbol_major_local_available",
    "symbol_major_local_staleness",
    "global_standardized",
    "global_available",
    "global_staleness_hours",
)


def _actor_window(
    dataset: MarketDataset,
    tape: HyperliquidEventTape,
    config: HyperliquidPartitionEpisodeConfig,
) -> tuple[int, int]:
    if (
        type(dataset) is not MarketDataset
        or not dataset.identity_verified
        or type(tape) is not HyperliquidEventTape
        or type(config) is not HyperliquidPartitionEpisodeConfig
    ):
        raise ValueError(
            "partition features require verified Dataset, tape and weight config"
        )
    if dataset.normalization_digest != "0" * 64:
        raise ValueError(
            "partition feature fitting requires raw, unnormalized Dataset features"
        )
    first, last = tape.events[0], tape.events[-1]
    stop = last.index - config.terminal_reserve_events
    if (
        first.dataset_id != dataset.dataset_id
        or tuple(row.symbol for row in first.rows) != dataset.symbols
        or last.index >= dataset.n_bars
        or not first.index < stop < last.index
    ):
        raise ValueError("partition feature identity, roster or actor window differs")
    indices = slice(first.index, last.index + 1)
    if (
        not np.array_equal(
            dataset.timestamps[indices].astype(np.int64),
            tuple(e.timestamp_ns for e in tape.events),
        )
        or not np.all(
            dataset.resolved_array("available_at")[indices]
            == dataset.timestamps[indices, None]
        )
        or not dataset.resolved_array("information_available")[indices].all()
        or any(e.available_at_ns != e.timestamp_ns for e in tape.events)
    ):
        raise ValueError("partition feature clock/availability differs")
    if any(name.startswith("xa_") for name in dataset.global_feature_names):
        raise ValueError("retrospective cross-asset globals are not supported")
    return first.index, stop


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionFeatureTransform:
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
            or any(type(v) is not str or not v for v in self.symbols)
            or len(set(self.symbols)) != len(self.symbols)
            or self.local.fit_symbol_indices != tuple(range(len(self.symbols)))
            or type(self.global_names) is not tuple
            or any(
                type(v) is not str or not v or v.startswith("xa_")
                for v in self.global_names
            )
            or len(set(self.global_names)) != len(self.global_names)
        ):
            raise ValueError("invalid partition feature transform roster")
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
            raise ValueError("invalid partition global statistics")

    @property
    def width(self) -> int:
        return 3 * (
            len(self.symbols) * len(self.local.feature_indices) + len(self.global_names)
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_feature_transform_v1",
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

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> HyperliquidPartitionFeatureTransform:
        _pin(expected_digest, "partition feature transform")
        p = record(
            value,
            {
                "schema",
                "training_artifact_digest",
                "training_tape_digest",
                "training_terminal_ns",
                "symbols",
                "feature_config_digest",
                "local",
                "global_names",
                "global_mean",
                "global_scale",
                "global_counts",
                "layout",
            },
            field="partition feature transform",
        )
        for key in (
            "symbols",
            "global_names",
            "global_mean",
            "global_scale",
            "global_counts",
        ):
            if type(p[key]) is not list:
                raise ValueError("feature transform requires native JSON arrays")
        try:
            local = PPOFeatureNormalizer.from_payload(p["local"])
        except (TypeError, KeyError, OverflowError, RecursionError) as error:
            raise ValueError("invalid partition local feature transform") from error
        result = cls(
            p["training_artifact_digest"],
            p["training_tape_digest"],
            p["training_terminal_ns"],
            tuple(p["symbols"]),
            p["feature_config_digest"],
            local,
            tuple(p["global_names"]),
            tuple(p["global_mean"]),
            tuple(p["global_scale"]),
            tuple(p["global_counts"]),
        )
        require_payload(result.payload(), value, expected_digest)
        return result


def fit_hyperliquid_partition_feature_transform(
    dataset: MarketDataset,
    tape: HyperliquidEventTape,
    *,
    dataset_artifact_digest: str,
    config: HyperliquidPartitionEpisodeConfig,
) -> HyperliquidPartitionFeatureTransform:
    _pin(dataset_artifact_digest, "Dataset artifact")
    start, stop = _actor_window(dataset, tape, config)
    local = fit_ppo_feature_normalizer(
        dataset,
        feature_indices=tuple(range(dataset.n_features)),
        fit_symbol_indices=tuple(range(dataset.n_symbols)),
        start_index=start,
        stop_index=stop,
    )
    values = dataset.global_features[start:stop].astype(np.float64)
    mask = dataset.resolved_array("global_feature_available")[start:stop]
    means, scales, counts = [], [], []
    for i in range(values.shape[1]):
        usable = values[:, i][mask[:, i]]
        if not usable.size:
            raise ValueError("every global feature requires usable actor fit values")
        mean = float(np.mean(usable, dtype=np.float64))
        scale = float(np.std(usable, dtype=np.float64))
        means.append(mean)
        scales.append(scale if scale > 1e-12 else 1.0)
        counts.append(int(usable.size))
    return HyperliquidPartitionFeatureTransform(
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
class HyperliquidPartitionFeatureView:
    dataset: MarketDataset
    tape: HyperliquidEventTape
    dataset_artifact_digest: str
    transform: HyperliquidPartitionFeatureTransform
    config: HyperliquidPartitionEpisodeConfig

    def __post_init__(self) -> None:
        _pin(self.dataset_artifact_digest, "Dataset artifact")
        start, stop = _actor_window(self.dataset, self.tape, self.config)
        d, t = self.dataset, self.transform
        if (
            type(t) is not HyperliquidPartitionFeatureTransform
            or d.symbols != t.symbols
            or d.feature_names != t.local.feature_names
            or tuple(range(d.n_features)) != t.local.feature_indices
            or d.global_feature_names != t.global_names
            or d.feature_config_digest != t.feature_config_digest
        ):
            raise ValueError("partition feature schema differs from fitted transform")
        if self.tape.digest == t.training_tape_digest:
            if (
                self.dataset_artifact_digest != t.training_artifact_digest
                or self.tape.events[-1].timestamp_ns != t.training_terminal_ns
            ):
                raise ValueError(
                    "partition training feature artifact/terminal pin differs"
                )
            t.local.validate_training_scope(d, tuple(range(d.n_symbols)), start, stop)
        elif (
            self.dataset_artifact_digest == t.training_artifact_digest
            or d.dataset_id == t.local.source_dataset_id
            or self.tape.events[0].timestamp_ns <= t.training_terminal_ns
        ):
            raise ValueError(
                "partition evaluation features require strictly later separate Dataset"
            )

    def require_training_fit(self) -> None:
        if self.tape.digest != self.transform.training_tape_digest:
            raise ValueError("partition training requires its own fitted feature scope")
        actual = fit_hyperliquid_partition_feature_transform(
            self.dataset,
            self.tape,
            dataset_artifact_digest=self.dataset_artifact_digest,
            config=self.config,
        )
        if actual.digest != self.transform.digest:
            raise ValueError(
                "partition fitted feature statistics differ from actor rows"
            )

    @property
    def width(self) -> int:
        return self.transform.width

    def semantic_payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_fitted_feature_observation_v1",
            "transform": self.transform.payload(),
            "transform_digest": self.transform.digest,
        }

    def context_payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_feature_view_v1",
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
            raise ValueError("partition feature row outside tape")
        if terminated:
            return np.zeros(self.width, dtype=np.float32)
        if index >= self.tape.events[-1].index - self.config.terminal_reserve_events:
            raise ValueError("partition nonterminal features outside actor window")
        d, t = self.dataset, self.transform
        local_mask = d.feature_available[index]
        local = np.asarray(
            [
                t.local.transform(d.features[index, i], local_mask[i])
                for i in range(d.n_symbols)
            ],
            dtype=np.float64,
        )
        mask = d.resolved_array("global_feature_available")[index]
        globals_ = np.zeros(len(t.global_names), dtype=np.float64)
        with np.errstate(
            over="ignore", invalid="ignore", divide="ignore", under="ignore"
        ):
            globals_[mask] = (
                d.global_features[index, mask] - np.asarray(t.global_mean)[mask]
            ) / np.asarray(t.global_scale)[mask]
            values = np.concatenate(
                (
                    local.ravel(),
                    local_mask.ravel(),
                    d.resolved_array("feature_staleness")[index].ravel(),
                    globals_,
                    mask,
                    d.resolved_array("global_feature_staleness_hours")[index],
                )
            )
            encoded = values.astype(np.float32)
        if (
            encoded.shape != (self.width,)
            or not np.isfinite(encoded).all()
            or np.any((values != 0) & (encoded == 0))
        ):
            raise ValueError("partition features are not representable as float32")
        return encoded
