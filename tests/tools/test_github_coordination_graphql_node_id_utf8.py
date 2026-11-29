from __future__ import annotations

import pytest

from tools.github_coordination_ref_cas import _read_snapshot, _text


class _ReadOnlyGraphQL:
    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self.calls = 0

    def execute(
        self, document: str, variables: dict[str, object]
    ) -> dict[str, object]:
        assert document.startswith("query CoordinationRefState(")
        assert variables == {
            "owner": "owner",
            "name": "example-coordination-disposable",
            "ref": "refs/heads/coordination/task-registry",
        }
        self.calls += 1
        return {
            "data": {
                "viewer": {"login": "coordinator-bot"},
                "repository": {
                    "id": self.node_id,
                    "ref": {"target": {"oid": "a" * 40}},
                },
            }
        }


@pytest.mark.parametrize("node_id", ["R_\ud800", "R_\udfff", "R_\ud83d\ude00"])
def test_graphql_snapshot_rejects_non_scalar_node_id(node_id: str) -> None:
    api = _ReadOnlyGraphQL(node_id)
    with pytest.raises(ValueError, match="repository node id"):
        _read_snapshot(
            api,
            repository="owner/example-coordination-disposable",
            ref_name="refs/heads/coordination/task-registry",
        )
    assert api.calls == 1


@pytest.mark.parametrize("node_id", ["R_\ud800", "R_\udfff", "R_\ud83d\ude00"])
def test_graphql_expected_node_id_validator_rejects_non_scalar(node_id: str) -> None:
    with pytest.raises(ValueError, match="expected repository node id"):
        _text(node_id, "expected repository node id")


@pytest.mark.parametrize("node_id", ["R_repo", "R_日本語", "R_\U0001f600"])
def test_graphql_scalar_node_id_preserved(node_id: str) -> None:
    api = _ReadOnlyGraphQL(node_id)
    snapshot = _read_snapshot(
        api,
        repository="owner/example-coordination-disposable",
        ref_name="refs/heads/coordination/task-registry",
    )
    assert snapshot.repository_id == node_id
    assert snapshot.oid == "a" * 40
    assert api.calls == 1
    assert _text(node_id, "expected repository node id") == node_id
