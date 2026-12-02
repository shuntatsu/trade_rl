"""CPU-portable scalar numerics for identity-bound market features."""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Sequence
from itertools import starmap

import numpy as np

from trade_rl.data.contracts import PORTABLE_FEATURE_NUMERICS_SCHEMA

# Bound Python object materialization independently of the input history size.
_SCALAR_VALIDATION_LIMIT = 256
_SCALAR_LIST_LIMIT = 4096


def _float_values(array: np.ndarray) -> Iterable[float]:
    """Read an already normalized 1-D array in order as native Python floats."""

    if array.size <= _SCALAR_LIST_LIMIT:
        return array.tolist()
    return map(float, array)


def _sample(values: np.ndarray | Sequence[float], *, field: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{field} must be one-dimensional")
    finite = (
        all(map(math.isfinite, array.tolist()))
        if array.size <= _SCALAR_VALIDATION_LIMIT
        else np.isfinite(array).all()
    )
    if not finite:
        raise ValueError(f"{field} must contain only finite values")
    return array


def _non_empty(values: np.ndarray | Sequence[float], *, field: str) -> np.ndarray:
    array = _sample(values, field=field)
    if array.size == 0:
        raise ValueError(f"{field} must not be empty")
    return array


def portable_log_scalar(value: float) -> float:
    """Return one natural logarithm using the scalar platform libm path."""

    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError("portable log input must be finite")
    if resolved <= 0.0:
        raise ValueError("portable log input must be positive")
    return math.log(resolved)


def portable_log(values: np.ndarray) -> np.ndarray:
    """Return natural logarithms in deterministic C-order scalar evaluation."""

    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("portable log input must contain only finite values")
    if np.any(array <= 0.0):
        raise ValueError("portable log input must contain only positive values")
    flattened = array.reshape(-1, order="C")
    logged = np.fromiter(
        map(math.log, _float_values(flattened)),
        dtype=np.float64,
        count=flattened.size,
    )
    return logged.reshape(array.shape, order="C")


def _short_native_items(
    values: np.ndarray | Sequence[float], *, field: str, nonempty: bool
) -> list[float] | None:
    """Admit one bounded list from an unchanged exact native sample.

    Do not dispatch foreign array conversion or bypass the original shape,
    finite-value and empty checks. Callers keep input storage stable during
    this synchronous reduction; the list belongs to this invocation only.
    """
    if (
        type(values) is not np.ndarray
        or values.size > _SCALAR_VALIDATION_LIMIT
        or values.ndim != 1
        or values.dtype != np.dtype(np.float64)
    ):
        return None
    items = values.tolist()
    if not all(map(math.isfinite, items)):
        raise ValueError(f"{field} must contain only finite values")
    if nonempty and not items:
        raise ValueError(f"{field} must not be empty")
    return items


def portable_sum(values: np.ndarray | Sequence[float]) -> float:
    """Sum one finite one-dimensional sequence in fixed order using ``math.fsum``."""

    items = _short_native_items(values, field="portable sum input", nonempty=False)
    if items is not None:
        return math.fsum(items)
    array = _sample(values, field="portable sum input")
    return math.fsum(_float_values(array))


def _sum_owned_float_history(values: list[float]) -> float:
    """Sum a private history already materialized as native Python floats."""

    if len(values) > _SCALAR_VALIDATION_LIMIT:
        return portable_sum(values)
    if not all(map(math.isfinite, values)):
        raise ValueError("portable sum input must contain only finite values")
    return math.fsum(values)


def portable_mean(values: np.ndarray | Sequence[float]) -> float:
    """Return the population mean of one finite non-empty sequence."""

    items = _short_native_items(values, field="portable mean input", nonempty=True)
    if items is not None:
        return math.fsum(items) / float(len(items))
    array = _non_empty(values, field="portable mean input")
    return math.fsum(_float_values(array)) / float(array.size)


def portable_variance(values: np.ndarray | Sequence[float]) -> float:
    """Return population variance using one fixed mean and summation order."""

    items = _short_native_items(values, field="portable variance input", nonempty=True)
    if items is not None:
        center = math.fsum(items) / float(len(items))
        return _variance_from_mean(items, center, len(items))
    array = _non_empty(values, field="portable variance input")
    center = portable_mean(array)
    return _variance_from_mean(_float_values(array), center, array.size)


def _variance_from_mean(values: Iterable[float], center: float, size: int) -> float:
    return math.fsum((value - center) ** 2 for value in values) / float(size)


def _mean_and_variance(values: np.ndarray, *, mean_first: bool) -> tuple[float, float]:
    """Use the same admitted stable native sample for both scalar moments."""
    field = "portable mean input" if mean_first else "portable variance input"
    short = _short_native_items(values, field=field, nonempty=True)
    if short is not None:
        mean = math.fsum(short) / float(len(short))
        return mean, _variance_from_mean(short, mean, len(short))
    array = _non_empty(values, field=field)
    items = _float_values(array)
    mean = math.fsum(items) / float(array.size)
    residuals = items if isinstance(items, list) else _float_values(array)
    return mean, _variance_from_mean(residuals, mean, array.size)


def _mean_and_std(values: np.ndarray, *, mean_first: bool) -> tuple[float, float]:
    mean, variance = _mean_and_variance(values, mean_first=mean_first)
    return mean, math.sqrt(variance)


def portable_std(values: np.ndarray | Sequence[float]) -> float:
    """Return population standard deviation under portable variance semantics."""

    return math.sqrt(portable_variance(values))


def _paired_samples(
    left: np.ndarray | Sequence[float],
    right: np.ndarray | Sequence[float],
    *,
    field: str,
) -> tuple[np.ndarray, np.ndarray]:
    left_array = _non_empty(left, field=f"{field} left input")
    right_array = _non_empty(right, field=f"{field} right input")
    if left_array.shape != right_array.shape:
        raise ValueError(f"{field} inputs must have identical shape")
    return left_array, right_array


def _short_paired_items(
    left: np.ndarray | Sequence[float],
    right: np.ndarray | Sequence[float],
    *,
    field: str,
) -> tuple[list[float], list[float]] | None:
    """Admit stable native samples in the original validation order.

    Both types must be native before metadata reads. Foreign conversion
    may change the other input; retain ordinary pair admission for it.
    Check left then right finite/nonempty, then check the paired shape.
    """
    if (
        type(left) is not np.ndarray
        or type(right) is not np.ndarray
        or left.size > _SCALAR_VALIDATION_LIMIT
        or right.size > _SCALAR_VALIDATION_LIMIT
        or left.ndim != 1
        or right.ndim != 1
        or left.dtype != np.dtype(np.float64)
        or right.dtype != np.dtype(np.float64)
    ):
        return None
    left_items = left.tolist()
    if not all(map(math.isfinite, left_items)):
        raise ValueError(f"{field} left input must contain only finite values")
    if not left_items:
        raise ValueError(f"{field} left input must not be empty")
    right_items = right.tolist()
    if not all(map(math.isfinite, right_items)):
        raise ValueError(f"{field} right input must contain only finite values")
    if not right_items:
        raise ValueError(f"{field} right input must not be empty")
    if len(left_items) != len(right_items):
        raise ValueError(f"{field} inputs must have identical shape")
    return left_items, right_items


def portable_dot(
    left: np.ndarray | Sequence[float], right: np.ndarray | Sequence[float]
) -> float:
    """Return a fixed-order dot product for equal non-empty finite sequences."""

    short = _short_paired_items(left, right, field="portable dot")
    if short is not None:
        return math.fsum(starmap(operator.mul, zip(*short, strict=True)))
    left_array, right_array = _paired_samples(left, right, field="portable dot")
    return math.fsum(
        starmap(
            operator.mul,
            zip(_float_values(left_array), _float_values(right_array), strict=True),
        )
    )


def portable_covariance(
    left: np.ndarray | Sequence[float], right: np.ndarray | Sequence[float]
) -> float:
    """Return population covariance using fixed-order portable reductions."""

    short = _short_paired_items(left, right, field="portable covariance")
    if short is not None:
        left_items, right_items = short
        size = len(left_items)
        left_mean = math.fsum(left_items) / float(size)
        right_mean = math.fsum(right_items) / float(size)
        return _covariance_sum_from_items(
            left_items, right_items, left_mean, right_mean
        ) / float(size)
    left_array, right_array = _paired_samples(left, right, field="portable covariance")
    left_mean = portable_mean(left_array)
    right_mean = portable_mean(right_array)
    return _covariance_from_means(left_array, right_array, left_mean, right_mean)


def _covariance_from_means(
    left_array: np.ndarray, right_array: np.ndarray, left_mean: float, right_mean: float
) -> float:
    """Reduce two admitted stable samples using their current-window means."""
    return _covariance_sum_from_items(
        _float_values(left_array),
        _float_values(right_array),
        left_mean,
        right_mean,
    ) / float(left_array.size)


def _covariance_sum_from_items(
    left: Iterable[float],
    right: Iterable[float],
    left_mean: float,
    right_mean: float,
) -> float:
    """Canonical ordered scalar product sum for admitted, stable samples."""
    return math.fsum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right, strict=True)
    )


def _covariance_with_reference_mean(
    left: np.ndarray, right: np.ndarray, right_mean: float
) -> float:
    """Reuse the reference mean and short admitted items of an owned pair."""
    if (
        type(left) is np.ndarray
        and type(right) is np.ndarray
        and left.dtype == right.dtype == np.dtype(np.float64)
        and left.ndim == right.ndim == 1
        and left.shape == right.shape
        and 0 < left.size <= _SCALAR_VALIDATION_LIMIT
        and type(right_mean) is float
    ):
        # The owned samples cannot change between admission and reduction.
        # Preserve left-before-right validation, then the original mean and
        # product order. Never admit unequal or empty samples via this path.
        left_items = left.tolist()
        if not all(map(math.isfinite, left_items)):
            raise ValueError(
                "portable covariance left input must contain only finite values"
            )
        right_items = right.tolist()
        if not all(map(math.isfinite, right_items)):
            raise ValueError(
                "portable covariance right input must contain only finite values"
            )
        left_mean = math.fsum(left_items) / float(left.size)
        return _covariance_sum_from_items(
            left_items, right_items, left_mean, right_mean
        ) / float(left.size)
    left_array, right_array = _paired_samples(left, right, field="portable covariance")
    return _covariance_from_means(
        left_array, right_array, portable_mean(left_array), right_mean
    )


def portable_correlation(
    left: np.ndarray | Sequence[float], right: np.ndarray | Sequence[float]
) -> float:
    """Return population correlation for two non-degenerate finite sequences."""

    short = _short_paired_items(left, right, field="portable correlation")
    if short is not None:
        left_items, right_items = short
        size = len(left_items)
        left_mean = math.fsum(left_items) / float(size)
        left_variance = _variance_from_mean(left_items, left_mean, size)
        right_mean = math.fsum(right_items) / float(size)
        right_variance = _variance_from_mean(right_items, right_mean, size)
        denominator = math.sqrt(left_variance * right_variance)
        if denominator == 0.0:
            raise ValueError("portable correlation requires non-zero variance")
        covariance = _covariance_sum_from_items(
            left_items, right_items, left_mean, right_mean
        ) / float(size)
        return covariance / denominator
    left_array, right_array = _paired_samples(left, right, field="portable correlation")
    left_variance = portable_variance(left_array)
    right_variance = portable_variance(right_array)
    return _correlation_from_variances(
        left_array, right_array, left_variance, right_variance
    )


def _correlation_from_variances(
    left: np.ndarray,
    right: np.ndarray,
    left_variance: float,
    right_variance: float,
    *,
    means: tuple[float, float] | None = None,
) -> float:
    """Finish correlation from variances just computed on stable finite windows.

    Internal callers already admitted each nonempty one-dimensional sample.
    Check the paired shape, retain the original product-before-sqrt rounding,
    and use the canonical covariance reduction. Do not accept cached moments
    across windows or recompute variance from a rounded standard deviation.
    Only callers holding unchanged owned pair samples may supply the means
    from variance computations on the exact same ordered samples.
    """
    if left.shape != right.shape:
        raise ValueError("portable correlation inputs must have identical shape")
    denominator = math.sqrt(left_variance * right_variance)
    if denominator == 0.0:
        raise ValueError("portable correlation requires non-zero variance")
    covariance = (
        portable_covariance(left, right)
        if means is None
        else _covariance_from_means(left, right, *means)
    )
    return covariance / denominator


__all__ = [
    "PORTABLE_FEATURE_NUMERICS_SCHEMA",
    "portable_correlation",
    "portable_covariance",
    "portable_dot",
    "portable_log",
    "portable_log_scalar",
    "portable_mean",
    "portable_std",
    "portable_sum",
    "portable_variance",
]
