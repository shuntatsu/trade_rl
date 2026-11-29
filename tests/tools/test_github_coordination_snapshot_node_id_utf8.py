"""Reject non-scalar repository node IDs at both snapshot input boundaries."""

from __future__ import annotations

import pytest

from tools.github_coordination_registry_snapshot import (
    _repository_state,
    observe_registry_snapshot,
)

REPOSITORY = "shuntatsu/trade-rl-coordination-disposable"
REF = "refs/heads/coordination/task-registry"
PATH = "coordination/registry.json"


class RepositoryGet:
    def __init__(self, node_id: str = "R_123") -> None:
        self.node_id = node_id
        self.calls: list[str] = []

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> object:
        assert method == "GET"
        self.calls.append(suffix)
        assert suffix == "", "unexpected registry/ref object read"
        return {"full_name": REPOSITORY, "node_id": self.node_id, "id": 123}


@pytest.mark.parametrize("node_id", ["R_\ud800", "R_\udfff", "R_\ud800\udc00"])
def test_snapshot_rejects_non_scalar_observed_repository_id(node_id: str) -> None:
    api = RepositoryGet(node_id)
    with pytest.raises(ValueError, match="node_id"):
        _repository_state(api, REPOSITORY)
    assert api.calls == [""]


@pytest.mark.parametrize("node_id", ["R_\ud800", "R_\udfff", "R_\ud800\udc00"])
def test_snapshot_rejects_non_scalar_pin_before_get(node_id: str) -> None:
    api = RepositoryGet()
    with pytest.raises(ValueError, match="native ID"):
        observe_registry_snapshot(
            api,
            expected_repository=REPOSITORY,
            ref_name=REF,
            registry_path=PATH,
            expected_repository_identity=(123, node_id),
        )
    assert api.calls == []


@pytest.mark.parametrize("node_id", ["R_\ud800", "R_\udfff", "R_\ud800\udc00"])
def test_snapshot_rejects_non_scalar_repository_before_ref_get(node_id: str) -> None:
    api = RepositoryGet(node_id)
    with pytest.raises(ValueError, match="node_id"):
        observe_registry_snapshot(
            api, expected_repository=REPOSITORY, ref_name=REF, registry_path=PATH
        )
    assert api.calls == [""]


@pytest.mark.parametrize("node_id", ["R_123", "R_日本", "R_\U00010000"])
def test_snapshot_preserves_scalar_observed_repository_id(node_id: str) -> None:
    api = RepositoryGet(node_id)
    assert _repository_state(api, REPOSITORY) == (123, node_id)
    assert api.calls == [""]


@pytest.mark.parametrize("node_id", ["R_other", "R_日本", "R_\U00010000"])
def test_snapshot_scalar_pin_retains_existing_identity_mismatch(node_id: str) -> None:
    api = RepositoryGet()
    with pytest.raises(ValueError, match="identity changed"):
        observe_registry_snapshot(
            api,
            expected_repository=REPOSITORY,
            ref_name=REF,
            registry_path=PATH,
            expected_repository_identity=(123, node_id),
        )
    assert api.calls == [""]
