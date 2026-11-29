"""Point-in-time causality of the shared-portfolio observation transform.

Every transformed observation at decision row ``t`` may depend only on
information available at ``t``. Fitted normalizer scales and means over the
actor fit rows are frozen parameters; a per-observation centring that encodes
the price path after ``t`` is a look-ahead leak.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import pytest

from tests.strategies.rl.test_portfolio_env import _bound_clock, _dataset, _env
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.market import MarketDataset
from trade_rl.strategies.portfolio import PortfolioDecisionSnapshot
from trade_rl.strategies.rl.portfolio_env import SharedPortfolioGymEnv
from trade_rl.strategies.rl.portfolio_transform import (
    PORTFOLIO_OBSERVATION_TRANSFORM_SCHEMA,
    PORTFOLIO_TRANSFORMED_OBSERVATION_SCHEMA,
    PortfolioGymObservationWrapper,
    PortfolioObservationRuntimeBinding,
    PortfolioObservationTransform,
    fit_portfolio_observation_transform,
)

_SYMBOLS = ("AAA", "BBB")
_N_BARS = 14
_STOP = 10
_LEGACY_TRANSFORM_SCHEMAS = (
    "shared_portfolio_observation_transform_v1",
    "shared_portfolio_calendar_month_observation_transform_v1",
    "shared_portfolio_fixed_linear_carry_observation_transform_v1",
    "shared_portfolio_calendar_month_linear_carry_observation_transform_v1",
    "shared_portfolio_session_observation_transform_v1",
    "shared_portfolio_session_linear_carry_observation_transform_v1",
)


def _dataset_id(*parts: object) -> str:
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def _market(rng: np.random.Generator) -> dict[str, np.ndarray]:
    steps = rng.normal(0.0, 0.03, size=(_N_BARS, len(_SYMBOLS)))
    close = 100.0 * np.exp(np.cumsum(steps, axis=0))
    return {
        "close": close,
        "mark_price": close * np.exp(rng.normal(0.0, 0.002, size=close.shape)),
        "features": rng.normal(size=(_N_BARS, len(_SYMBOLS), 1)).astype(np.float32),
        "feature_available": rng.random((_N_BARS, len(_SYMBOLS), 1)) > 0.2,
        "global_features": rng.normal(size=(_N_BARS, 1)).astype(np.float32),
        "global_feature_available": rng.random((_N_BARS, 1)) > 0.2,
    }


def _ensure_fit_usable(arrays: dict[str, np.ndarray]) -> None:
    # Every fitted statistic needs at least one usable actor fit row.
    arrays["feature_available"][0] = True
    arrays["global_feature_available"][0] = True


def _build(arrays: dict[str, np.ndarray], dataset_id: str) -> MarketDataset:
    return _dataset(
        dataset_id=dataset_id,
        symbols=_SYMBOLS,
        close=arrays["close"],
        mark_price=arrays["mark_price"],
        features=arrays["features"],
        feature_available=arrays["feature_available"],
        global_features=arrays["global_features"],
        global_feature_available=arrays["global_feature_available"],
    )


def _training_env(dataset: MarketDataset) -> SharedPortfolioGymEnv:
    return _env(dataset, start_index=0, stop_index=_STOP)


def _actions(rng: np.random.Generator, count: int) -> list[np.ndarray]:
    return [
        rng.integers(0, 4, size=len(_SYMBOLS)).astype(np.int64) for _ in range(count)
    ]


def _transformed_path(
    env: SharedPortfolioGymEnv,
    transform: PortfolioObservationTransform,
    actions: list[np.ndarray],
) -> list[dict[str, np.ndarray]]:
    wrapped = PortfolioGymObservationWrapper(env, transform)
    observation, _ = wrapped.reset(seed=3)
    path = [observation]
    for action in actions:
        observation, _, terminated, truncated, _ = wrapped.step(action)
        path.append(observation)
        if terminated or truncated:
            break
    return path


def _raw_path(
    env: SharedPortfolioGymEnv, actions: list[np.ndarray]
) -> list[dict[str, np.ndarray]]:
    observation, _ = env.reset(seed=3)
    path = [observation]
    for action in actions:
        observation, _, terminated, truncated, _ = env.step(action)
        path.append(observation)
        if terminated or truncated:
            break
    return path


def _assert_bit_identical(
    left: dict[str, np.ndarray], right: dict[str, np.ndarray], *, context: str
) -> None:
    assert tuple(left) == tuple(right), context
    for key in left:
        assert left[key].dtype == right[key].dtype, f"{context}: {key} dtype"
        assert left[key].shape == right[key].shape, f"{context}: {key} shape"
        assert left[key].tobytes() == right[key].tobytes(), f"{context}: {key}"


def test_reset_observation_ignores_future_price_level() -> None:
    """Witness: rows 2.. moving 100 -> 200 must not change the index-0 view."""

    observations = []
    for level in (100.0, 200.0):
        close = np.full((8, 2), 100.0)
        close[2:, :] = level
        dataset = _dataset(
            dataset_id=_dataset_id("witness", level),
            symbols=_SYMBOLS,
            close=close,
            mark_price=close.copy(),
        )
        env = _env(dataset, start_index=0, stop_index=6)
        transform = fit_portfolio_observation_transform(env)
        observation, _ = PortfolioGymObservationWrapper(env, transform).reset()
        observations.append(observation)

    _assert_bit_identical(*observations, context="reset observation")
    assert observations[0]["account"][:, 2].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("seed", range(24))
def test_refit_transform_is_invariant_to_future_price_mutations(seed: int) -> None:
    rng = np.random.default_rng(seed)
    base = _market(rng)
    _ensure_fit_usable(base)
    agent_stop = _STOP - 1
    decision = int(rng.integers(0, agent_stop))
    mutated = {key: value.copy() for key, value in base.items()}
    tail = slice(decision + 1, None)
    factors = np.exp(rng.uniform(-0.7, 0.7, size=mutated["close"][tail].shape))
    mutated["close"][tail] *= factors
    mutated["mark_price"][tail] *= factors * np.exp(
        rng.normal(0.0, 0.01, size=factors.shape)
    )
    actions = _actions(rng, decision)

    base_env = _training_env(_build(base, _dataset_id("base", seed)))
    mutated_env = _training_env(_build(mutated, _dataset_id("mutated", seed)))
    base_transform = fit_portfolio_observation_transform(base_env)
    mutated_transform = fit_portfolio_observation_transform(mutated_env)
    # Price-only mutations leave fitted feature statistics untouched, so any
    # observation difference must come from a price-path dependence.
    assert base_transform.local_normalizer.mean == (
        mutated_transform.local_normalizer.mean
    )
    assert base_transform.global_mean == mutated_transform.global_mean

    base_path = _transformed_path(base_env, base_transform, actions)
    mutated_path = _transformed_path(mutated_env, mutated_transform, actions)

    assert len(base_path) == len(mutated_path)
    for offset, (left, right) in enumerate(zip(base_path, mutated_path, strict=True)):
        _assert_bit_identical(left, right, context=f"seed {seed} index {offset}")


@pytest.mark.parametrize("seed", range(24))
def test_frozen_transform_is_invariant_to_all_future_market_mutations(
    seed: int,
) -> None:
    """With fitted statistics frozen, every channel at t is point-in-time."""

    rng = np.random.default_rng(1_000 + seed)
    base = _market(rng)
    _ensure_fit_usable(base)
    decision = int(rng.integers(0, _STOP - 1))
    mutated = _market(rng)
    for key, value in mutated.items():
        value[: decision + 1] = base[key][: decision + 1]
    actions = _actions(rng, decision)

    base_env = _training_env(_build(base, _dataset_id("frozen-base", seed)))
    mutated_env = _training_env(_build(mutated, _dataset_id("frozen-mut", seed)))
    transform = fit_portfolio_observation_transform(base_env)

    base_path = _raw_path(base_env, actions)
    mutated_path = _raw_path(mutated_env, actions)

    assert len(base_path) == len(mutated_path)
    for offset, (left, right) in enumerate(zip(base_path, mutated_path, strict=True)):
        _assert_bit_identical(
            transform.transform_observation(left),
            transform.transform_observation(right),
            context=f"seed {seed} index {offset}",
        )


def test_account_mark_channel_is_relative_to_the_fit_start_mark() -> None:
    mark = np.asarray(
        [[50.0, 10.0], [100.0, 20.0], [200.0, 40.0], [25.0, 5.0], [80.0, 7.0]]
        + [[90.0, 9.0]] * 9
    )
    dataset = _dataset(
        dataset_id=_dataset_id("anchor"),
        symbols=_SYMBOLS,
        close=mark.copy(),
        mark_price=mark,
    )
    env = _training_env(dataset)
    transform = fit_portfolio_observation_transform(env)

    assert transform.reference_log_mark == (math.log(50.0), math.log(10.0))
    path = _raw_path(env, _actions(np.random.default_rng(0), 3))
    for raw in path:
        current = raw["account"][:, 2]
        expected = np.asarray(
            [
                math.log(float(current[0])) - math.log(50.0),
                math.log(float(current[1])) - math.log(10.0),
            ],
            dtype=np.float32,
        )
        assert (
            transform.transform_observation(raw)["account"][:, 2].tobytes()
            == expected.tobytes()
        )


class _RecordingPolicy:
    def __init__(self) -> None:
        self.observations: list[dict[str, np.ndarray]] = []

    def predict(self, observation: Any, deterministic: bool) -> tuple[Any, None]:
        assert deterministic
        self.observations.append(observation)
        return np.zeros(len(_SYMBOLS), dtype=np.int64), None


def test_forward_inference_matches_the_training_wrapper_and_fit_anchor() -> None:
    from trade_rl.strategies.rl.portfolio_inference_bundle import (
        PortfolioInferencePolicy,
    )

    rng = np.random.default_rng(77)
    arrays = _market(rng)
    _ensure_fit_usable(arrays)
    dataset = _build(arrays, _dataset_id("forward"))
    training_env = _env(dataset, start_index=0, stop_index=5)
    transform = fit_portfolio_observation_transform(training_env)
    runtime_env = _env(
        dataset,
        start_index=5,
        stop_index=_STOP,
        bound=_bound_clock(start_index=5, stop_index=_STOP),
    )
    binding = PortfolioObservationRuntimeBinding.create(
        transform, training_env.bound, runtime_env
    )
    wrapped = PortfolioGymObservationWrapper(
        runtime_env,
        transform,
        runtime_binding=binding,
        training_bound=training_env.bound,
    )
    recorder = _RecordingPolicy()
    policy = PortfolioInferencePolicy(
        _policy=recorder,
        _transform=transform,
        _action_space=runtime_env.action_space,
        runtime_binding=binding,
        _target_abs_weights=runtime_env.target_abs_weights,
    )

    observation, _ = wrapped.reset(seed=3)
    for action in _actions(rng, 3):
        snapshot = runtime_env._snapshot()
        assert isinstance(snapshot, PortfolioDecisionSnapshot)
        policy.decide_portfolio(snapshot)
        _assert_bit_identical(
            recorder.observations[-1], observation, context="inference vs wrapper"
        )
        marks = np.asarray(snapshot.account.mark_prices, dtype=np.float64)
        expected = np.asarray(
            [
                math.log(float(marks[index])) - transform.reference_log_mark[index]
                for index in range(len(_SYMBOLS))
            ],
            dtype=np.float32,
        )
        assert observation["account"][:, 2].tobytes() == expected.tobytes()
        observation, *_ = wrapped.step(action)


def _legacy_payload(
    transform: PortfolioObservationTransform, schema: str
) -> dict[str, object]:
    payload = transform.to_payload()
    reference = payload.pop("reference_log_mark")
    assert isinstance(reference, list)
    payload["schema"] = schema
    payload["output_schema"] = "shared_portfolio_dict_transform_v1"
    payload["reference_log_price_mean"] = reference
    payload["reference_price_counts"] = [transform.agent_stop_index] * len(reference)
    layout = payload["output_layout"]
    assert isinstance(layout, dict)
    layout["account"] = [
        "signed_marked_notional_over_initial_capital",
        "weight",
        "log_mark_relative_to_fit_geometric_mean",
        "log_contract_multiplier",
    ]
    if "session" in schema:
        payload["session_boundaries_ns"] = [0, 1]
    return payload


@pytest.mark.parametrize("schema", _LEGACY_TRANSFORM_SCHEMAS)
def test_legacy_full_window_mean_transforms_fail_closed(schema: str) -> None:
    env = _training_env(
        _build(_market(np.random.default_rng(5)), _dataset_id("legacy"))
    )
    transform = fit_portfolio_observation_transform(env)
    payload = _legacy_payload(transform, schema)

    with pytest.raises(ValueError, match="legacy observation transform"):
        PortfolioObservationTransform.from_payload(
            payload, expected_digest=content_digest(payload)
        )


def test_current_transform_schemas_are_versioned_for_the_causal_anchor() -> None:
    env = _training_env(
        _build(_market(np.random.default_rng(6)), _dataset_id("current"))
    )
    transform = fit_portfolio_observation_transform(env)
    payload = transform.to_payload()

    assert PORTFOLIO_OBSERVATION_TRANSFORM_SCHEMA not in _LEGACY_TRANSFORM_SCHEMAS
    assert payload["schema"] == PORTFOLIO_OBSERVATION_TRANSFORM_SCHEMA
    assert payload["output_schema"] == PORTFOLIO_TRANSFORMED_OBSERVATION_SCHEMA
    assert PORTFOLIO_TRANSFORMED_OBSERVATION_SCHEMA != (
        "shared_portfolio_dict_transform_v1"
    )
    assert "reference_log_price_mean" not in payload
    assert "reference_price_counts" not in payload
    restored = PortfolioObservationTransform.from_payload(
        payload, expected_digest=transform.digest
    )
    assert restored == transform

    # A re-pinned payload with a different anchor parses, but cannot be bound
    # to the Dataset whose fit-start mark it misstates.
    tampered = dict(payload)
    tampered["reference_log_mark"] = [0.0, 0.0]
    forged = PortfolioObservationTransform.from_payload(
        tampered, expected_digest=content_digest(tampered)
    )
    with pytest.raises(ValueError, match="reference log mark"):
        PortfolioGymObservationWrapper(env, forged)
    runtime_env = _env(
        env.dataset,
        start_index=_STOP,
        stop_index=_N_BARS - 1,
        bound=_bound_clock(start_index=_STOP, stop_index=_N_BARS - 1),
    )
    with pytest.raises(ValueError, match="reference log mark"):
        PortfolioObservationRuntimeBinding.create(forged, env.bound, runtime_env)


@pytest.mark.parametrize("schema", [[], {}, ["legacy"], {"name": "legacy"}])
def test_malformed_json_transform_schema_fails_closed(schema: object) -> None:
    env = _training_env(
        _build(_market(np.random.default_rng(6)), _dataset_id("malformed-schema"))
    )
    payload = fit_portfolio_observation_transform(env).to_payload()
    payload["schema"] = schema

    with pytest.raises(ValueError, match="schema"):
        PortfolioObservationTransform.from_payload(
            payload, expected_digest=content_digest(payload)
        )
