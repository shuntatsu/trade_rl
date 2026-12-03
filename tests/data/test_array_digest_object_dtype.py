"""Synthetic content-identity admission; no persisted market data is loaded."""

import hashlib
import json

import numpy as np
import pytest

from trade_rl.data.identity import content_and_arrays_digest


@pytest.mark.parametrize(
    "array",
    [
        np.array([{"value": 1}], dtype=object),
        np.array([(1, {"value": 2})], dtype=[("id", "i8"), ("payload", "O")]),
        np.empty(0, dtype=object),
    ],
    ids=["object", "structured-object", "empty-object"],
)
def test_object_references_cannot_be_hashed_as_content(array):
    with pytest.raises(ValueError, match="object"):
        content_and_arrays_digest({"source": "synthetic"}, [("values", array)])


def test_native_numeric_digest_preserves_framing():
    # Independent byte framing and explicit little-endian integer values.
    descriptor = b'{"dtype":"<i8","name":"values","shape":[2]}'
    payload = b"\x01\x00\x00\x00\x00\x00\x00\x00" + b"\xff" * 8
    metadata = json.dumps({"source": "synthetic"}, separators=(",", ":")).encode()
    expected = hashlib.sha256(
        metadata
        + len(descriptor).to_bytes(8, "big")
        + descriptor
        + len(payload).to_bytes(8, "big")
        + payload
    ).hexdigest()
    for dtype in ("<i8", ">i8", "i4"):
        assert (
            content_and_arrays_digest(
                {"source": "synthetic"}, [("values", np.array([1, -1], dtype=dtype))]
            )
            == expected
        )


@pytest.mark.parametrize("dtype", ["<u8", ">u8"])
@pytest.mark.parametrize("value", [2**63, 2**64 - 1])
def test_unsigned_overflow_cannot_alias_signed_identity(dtype, value):
    array = np.array([value], dtype=dtype)
    with pytest.raises(ValueError, match="signed 64-bit"):
        content_and_arrays_digest({}, [("values", array)])


@pytest.mark.parametrize("dtype", ["<u8", ">u8"])
def test_representable_unsigned_values_keep_existing_identity(dtype):
    array = np.array([0, 2**63 - 1], dtype=dtype)
    signed = np.array([0, 2**63 - 1], dtype="<i8")
    assert content_and_arrays_digest({}, [("values", array)]) == (
        content_and_arrays_digest({}, [("values", signed)])
    )
    assert content_and_arrays_digest({}, [("values", array[:0])]) == (
        content_and_arrays_digest({}, [("values", signed[:0])])
    )
