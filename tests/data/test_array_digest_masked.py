"""Synthetic array identity must not silently discard observable missingness."""

import hashlib

import numpy as np
import pytest

from trade_rl.data.identity import content_and_arrays_digest


@pytest.mark.parametrize("mode", ["direct", "buffer", "buffer-slice"])
def test_content_identity_rejects_observable_mask(mode: str) -> None:
    masked = np.ma.array([1, 2, 3, 4], mask=[False, True, False, True])
    value = masked if mode == "direct" else np.asarray(memoryview(masked))
    if mode == "buffer-slice":
        value = value[1::2]
    with pytest.raises(ValueError, match="masked array"):
        content_and_arrays_digest({}, [("values", value)])


def test_content_identity_preserves_native_view_and_owned_buffer() -> None:
    descriptor = b'{"dtype":"<i8","name":"values","shape":[2]}'
    payload = b"\x01\x00\x00\x00\x00\x00\x00\x00" + b"\xff" * 8
    expected = hashlib.sha256(
        b"{}"
        + len(descriptor).to_bytes(8, "big")
        + descriptor
        + len(payload).to_bytes(8, "big")
        + payload
    ).hexdigest()
    for value in (
        np.array([1, 0, -1, 0], dtype=np.int64)[::2],
        np.frombuffer(payload, dtype="<i8"),
    ):
        assert content_and_arrays_digest({}, [("values", value)]) == expected


@pytest.mark.parametrize(
    "mode",
    [
        "direct-buffer",
        "readonly-buffer",
        "strided-buffer",
        "empty-buffer",
        "nomask-buffer",
    ],
)
def test_content_identity_rejects_direct_masked_buffer(mode: str) -> None:
    masked = np.ma.array([1, 2, 3, 4], mask=[False, True, False, True])
    if mode == "nomask-buffer":
        masked = np.ma.array([1, 2, 3, 4], mask=np.ma.nomask)
    value = memoryview(masked)
    if mode == "readonly-buffer":
        value = value.toreadonly()
    elif mode == "strided-buffer":
        value = value[::-2]
    elif mode == "empty-buffer":
        value = value[:0]
    with pytest.raises(ValueError, match="masked array"):
        content_and_arrays_digest({}, [("values", value)])


def test_content_identity_preserves_direct_native_buffer_bytes() -> None:
    values = np.array([1, 0, -1, 0], dtype="<i8")
    owned = np.array([1, -1], dtype="<i8")
    expected = content_and_arrays_digest({}, [("values", owned)])
    for value in (
        memoryview(owned),
        memoryview(values)[::2],
        np.asarray(memoryview(values)[::2]),
        np.frombuffer(bytearray(owned.tobytes()), dtype="<i8"),
    ):
        assert content_and_arrays_digest({}, [("values", value)]) == expected
