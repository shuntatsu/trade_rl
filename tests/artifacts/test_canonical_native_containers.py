"""Keep exact container dispatch compatible with the recursive JSON contract."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import UserDict, UserList
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from trade_rl.artifacts import canonical


@pytest.mark.parametrize("value", ({}, [], {"b": [0.25], "a": -0.0}, [[], {}]))
def test_exact_native_container_skips_dataclass_dispatch(
    monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    def checked_is_dataclass(obj: object) -> bool:
        if type(obj) is dict or type(obj) is list:
            pytest.fail("native container entered generic dataclass dispatch")
        return is_dataclass(obj)

    monkeypatch.setattr(canonical, "is_dataclass", checked_is_dataclass)
    assert canonical.to_json_value(value) == value


class _MappingSubclass(dict):
    def items(self):
        return [("override", [2, 3])]


class _SequenceSubclass(list):
    def __iter__(self):
        return iter([4, 5])


class _BrokenMapping(dict):
    def items(self):
        raise RuntimeError("items hook")


class _BrokenSequence(list):
    def __iter__(self):
        raise RuntimeError("iteration hook")


class _Key(str):
    pass


@dataclass
class _Payload:
    value: object


class _Enum(Enum):
    VALUE = (2, 3)


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        ({}, b"{}"),
        ([], b"[]"),
        ({"b": [0.25, -0.0], "a": "日"}, '{"a":"日","b":[0.25,-0.0]}'.encode()),
        ([{"x": (1, 2)}, True, None], b'[{"x":[1,2]},true,null]'),
        ({_Key("x"): 1}, b'{"x":1}'),
        (_MappingSubclass(x=1), b'{"override":[2,3]}'),
        (_SequenceSubclass([1]), b"[4,5]"),
        (UserDict({"a": [1]}), b'{"a":[1]}'),
        (UserList([{"a": 1}]), b'[{"a":1}]'),
        (MappingProxyType({"a": [1]}), b'{"a":[1]}'),
        (_Payload((1, 2)), b'{"value":[1,2]}'),
        (_Enum.VALUE, b"[2,3]"),
        (datetime(2026, 1, 1, tzinfo=UTC), b'"2026-01-01T00:00:00Z"'),
        (Path("a/b"), b'"a/b"'),
    ),
)
def test_native_and_foreign_container_bytes(value: object, expected: bytes) -> None:
    assert canonical.canonical_json_bytes(value) == expected


@pytest.mark.parametrize(
    ("value", "error", "message"),
    (
        ({1: float("nan")}, TypeError, "canonical JSON mapping keys must be strings"),
        ([float("nan"), b"bytes"], ValueError, "canonical JSON floats must be finite"),
        ({"x": [b"bytes"]}, TypeError, "unsupported canonical JSON value: bytes"),
        ([_BrokenMapping(x=1)], RuntimeError, "items hook"),
        ({"x": _BrokenSequence([1])}, RuntimeError, "iteration hook"),
    ),
)
def test_container_failure_order_is_preserved(
    value: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=f"^{message}$"):
        canonical.canonical_json_bytes(value)


def test_conversion_and_freeze_detach_nested_native_containers() -> None:
    shared = [1, {"v": [-0.0]}]
    source = {"a": shared, "b": shared}
    converted = canonical.to_json_value(source)
    frozen = canonical.freeze_json_value(source)
    assert isinstance(converted, dict)
    assert converted["a"] is not converted["b"]
    shared[1]["v"].append(3)
    assert (
        canonical.canonical_json_bytes(converted)
        == b'{"a":[1,{"v":[-0.0]}],"b":[1,{"v":[-0.0]}]}'
    )
    assert canonical.canonical_json_bytes(frozen) == canonical.canonical_json_bytes(
        converted
    )


def _legacy_mapping(value: Mapping[object, object]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("canonical JSON mapping keys must be strings")
        result[key] = _legacy_convert(item)
    return result


def _legacy_dataclass(value: Any) -> dict[str, Any]:
    return {
        field.name: _legacy_convert(getattr(value, field.name))
        for field in fields(value)
    }


def _legacy_convert(value: Any) -> Any:
    # Test-only oracle: preserve the old dispatch and recursive call structure,
    # rather than baking in a particular interpreter's depth threshold.
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("canonical JSON floats must be finite")
        return value
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical JSON floats must be finite")
        return value
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime values must be timezone-aware")
        return value.astimezone(UTC).isoformat().removesuffix("+00:00") + "Z"
    if isinstance(value, Enum):
        return _legacy_convert(value.value)
    if isinstance(value, Path):
        return value.as_posix()
    if is_dataclass(value) and not isinstance(value, type):
        return _legacy_dataclass(value)
    if isinstance(value, Mapping):
        return _legacy_mapping(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_legacy_convert(item) for item in value]
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


def _legacy_bytes(value: object) -> bytes:
    normalized = _legacy_convert(value)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _chain(depth: int, kind: str) -> object:
    value: object = 1
    for i in range(depth):
        if kind == "dict":
            value = {"a": value}
        elif kind == "tuple":
            value = (value,)
        elif kind == "list":
            value = [value]
        else:
            value = {"a": [value]} if i % 2 == 0 else (value,)
    return value


def _outcome(convert, value: object) -> tuple:
    try:
        result = convert(value)
    except Exception as exc:
        return (type(exc).__name__, str(exc))
    # Comparing two deeply nested Python trees can itself exceed recursion
    # limits. Check acceptance and output root type; bytes remain exact.
    return ("ok", result if type(result) is bytes else type(result).__name__)


def _check_recursion_boundaries() -> None:
    initial_limit = sys.getrecursionlimit()
    try:
        for limit in (100, 250, 1000):
            sys.setrecursionlimit(limit)
            for kind in ("dict", "list", "tuple", "mixed"):
                for before, after in (
                    (_legacy_convert, canonical.to_json_value),
                    (_legacy_bytes, canonical.canonical_json_bytes),
                ):
                    lo, hi = 0, limit + 10
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if _outcome(before, _chain(mid, kind))[0] == "ok":
                            lo = mid
                        else:
                            hi = mid
                    assert _outcome(before, _chain(lo, kind))[0] == "ok"
                    assert _outcome(before, _chain(hi, kind))[0] == "RecursionError"
                    for depth in range(max(0, lo - 3), hi + 4):
                        expected = _outcome(before, _chain(depth, kind))
                        observed = _outcome(after, _chain(depth, kind))
                        assert observed == expected, (
                            limit,
                            kind,
                            depth,
                            expected,
                            observed,
                        )
    finally:
        sys.setrecursionlimit(initial_limit)


def _check_virtual_mapping_precedence() -> None:
    # This global registration must never leak into the pytest process.
    Mapping.register(list)
    for value in ([], [1], {"x": [1]}):
        expected = _outcome(_legacy_bytes, value)
        assert expected[0] == "AttributeError"
        assert _outcome(canonical.canonical_json_bytes, value) == expected


@pytest.mark.parametrize(
    "function", ("_check_recursion_boundaries", "_check_virtual_mapping_precedence")
)
def test_process_local_contract_boundaries(function: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"from tests.artifacts.test_canonical_native_containers import {function}; {function}()",
        ],
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("kind", ("list", "dict"))
def test_cyclic_container_still_raises_recursion_error(kind: str) -> None:
    if kind == "list":
        value = []
        value.append(value)
    else:
        value = {}
        value["cycle"] = value
    with pytest.raises(RecursionError):
        canonical.canonical_json_bytes(value)
