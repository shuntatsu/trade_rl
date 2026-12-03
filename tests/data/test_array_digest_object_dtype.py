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
