"""M2 snapshot readers classify decoder recursion as malformed evidence."""

from pathlib import Path

import pytest

from trade_rl.evaluation.experiments.bootstrap._json_reader import _read_json_object
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.evidence import _read_manifest
from trade_rl.evaluation.experiments.store import StudyStore


@pytest.mark.parametrize("reader", ["study", "bootstrap", "evidence"])
@pytest.mark.parametrize("container", ["array", "object"])
def test_deep_json_is_classified_as_invalid(
    tmp_path: Path, reader: str, container: str
) -> None:
    store = StudyStore(tmp_path / "study")
    path = store.publish_json_once("manifest.json", {"value": 1})
    depth = 10000
    left, right = (b"[", b"]") if container == "array" else (b'{"v":', b"}")
    payload = b'{"value":' + left * depth + b"0" + right * depth + b"}"
    path.write_bytes(payload)

    def read() -> dict[str, object]:
        if reader == "study":
            return store.read_json("manifest.json")
        if reader == "bootstrap":
            return _read_json_object(path, label="bootstrap config")
        return _read_manifest(store.root)

    error = ValueError if reader == "bootstrap" else ArtifactIntegrityError
    with pytest.raises(error, match="invalid JSON|malformed") as caught:
        read()
    assert isinstance(caught.value.__cause__, RecursionError)
    assert path.read_bytes() == payload
    # The same reader can recover on ordinary native JSON without rewriting it.
    clean = b'{"value":[{"v":0}]}'
    path.write_bytes(clean)
    assert read() == {"value": [{"v": 0}]}
    assert path.read_bytes() == clean
