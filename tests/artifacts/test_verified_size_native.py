"""Actual synthetic-file checks for caller-supplied size bounds."""

from contextlib import contextmanager
from hashlib import sha256

import pytest

from trade_rl.artifacts import verified_file


class MisleadingSize(int):
    def __sub__(self, other):
        return -2  # Make the downstream read size negative (unbounded).

    def __ne__(self, other):
        return False  # Bypass the final equality check.

    def __lt__(self, other):
        return False

    def __int__(self):
        return 123456  # Ordinary int(value) is not a trusted normalization.


@pytest.mark.parametrize("operation", ["read", "copy"])
@pytest.mark.parametrize("scenario", ["oversize", "short", "negative", "exact"])
def test_verified_size_uses_underlying_integer(
    tmp_path, monkeypatch, operation, scenario
):
    payload = b"synthetic" * 1024
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    declared = {
        "oversize": 1,
        "short": len(payload) + 1,
        "negative": -1,
        "exact": len(payload),
    }[scenario]
    size = MisleadingSize(declared)
    digest = sha256(payload).hexdigest()
    original = verified_file.open_regular_binary
    reads = []
    opened = []

    class ObservedRead:
        def __init__(self, handle):
            self.handle = handle

        def read(self, count):
            chunk = self.handle.read(count)
            reads.append((count, len(chunk)))
            return chunk

    @contextmanager
    def observed_open(path, *, field, **options):
        opened.append(path)
        with original(path, field=field, **options) as handle:
            yield ObservedRead(handle)

    monkeypatch.setattr(verified_file, "open_regular_binary", observed_open)

    def invoke():
        if operation == "read":
            return verified_file.read_verified_bytes(
                source,
                expected_digest=digest,
                expected_size_bytes=size,
                field="snapshot",
            )
        with verified_file.verified_private_copy(
            source,
            expected_digest=digest,
            expected_size_bytes=size,
            field="snapshot",
            filename="copy.bin",
        ) as copy:
            return copy.read_bytes()

    if scenario == "negative":
        with pytest.raises(ValueError, match="expected size must be non-negative"):
            invoke()
        assert not opened
    elif scenario in ("oversize", "short"):
        with pytest.raises(ValueError, match="size"):
            invoke()
        assert opened == [source]
        assert all(count > 0 for count, _ in reads)
        assert sum(length for _, length in reads) <= declared + 1
    else:
        assert invoke() == payload
        assert opened == [source]
        assert all(count > 0 for count, _ in reads)
        assert sum(length for _, length in reads) == len(payload)


@pytest.mark.parametrize("operation", ["read", "copy"])
@pytest.mark.parametrize("payload", [b"", b"ordinary bytes"])
def test_native_size_preserves_exact_bytes(tmp_path, operation, payload):
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    if operation == "read":
        assert (
            verified_file.read_verified_bytes(
                source,
                expected_digest=digest,
                expected_size_bytes=len(payload),
                field="snapshot",
            )
            == payload
        )
    else:
        with verified_file.verified_private_copy(
            source,
            expected_digest=digest,
            expected_size_bytes=len(payload),
            field="snapshot",
            filename="copy.bin",
        ) as copy:
            assert copy.read_bytes() == payload


def test_optional_copy_size_remains_optional(tmp_path):
    source = tmp_path / "source.bin"
    payload = b"ordinary bytes"
    source.write_bytes(payload)
    with verified_file.verified_private_copy(
        source,
        expected_digest=sha256(payload).hexdigest(),
        field="snapshot",
        filename="copy.bin",
    ) as copy:
        assert copy.read_bytes() == payload
