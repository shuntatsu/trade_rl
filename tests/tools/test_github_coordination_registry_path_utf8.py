"""Reject unrepresentable GitHub tree paths before registry blob reads."""

from __future__ import annotations

import pytest

from tools.github_coordination_registry_reader import GitHubRegistryObjectReader

REPOSITORY = "shuntatsu/trade-rl-coordination-disposable"
PATH = "coordination/registry.json"
COMMIT = "a" * 40
TREE = "b" * 40
BLOB = "c" * 40


class _BlobStage(RuntimeError):
    """Sentinel: path validation completed, no registry data was parsed."""


class _TreeApi:
    def __init__(self, path: str, other: str | None = None) -> None:
        self.entries = [
            {
                "path": path,
                "type": "blob",
                "mode": "100644",
                "sha": BLOB,
                "size": 1,
            }
        ]
        if other is not None:
            self.entries.append({"path": other})
        self.calls: list[str] = []

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> object:
        assert method == "GET"
        self.calls.append(suffix)
        if suffix == f"git/commits/{COMMIT}":
            assert query is None
            return {"sha": COMMIT, "tree": {"sha": TREE}}
        if suffix == f"git/trees/{TREE}":
            assert query == {"recursive": "1"}
            return {"sha": TREE, "truncated": False, "tree": self.entries}
        if suffix == f"git/blobs/{BLOB}":
            raise _BlobStage
        raise AssertionError("unexpected GET")


@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff", "\ud83d\ude00"])
def test_unencodable_expected_path_rejected_before_io(surrogate: str) -> None:
    path = f"coordination/{surrogate}.json"
    api = _TreeApi(path)
    with pytest.raises(ValueError, match="registry path"):
        GitHubRegistryObjectReader(
            api, expected_repository=REPOSITORY, registry_path=path
        )
    assert api.calls == []


@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff", "\ud83d\ude00"])
def test_unencodable_tree_entry_rejected_before_blob(surrogate: str) -> None:
    api = _TreeApi(PATH, other=f"unrelated/{surrogate}.txt")
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=PATH
    )
    with pytest.raises(ValueError, match="tree entry path"):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls == [f"git/commits/{COMMIT}", f"git/trees/{TREE}"]


@pytest.mark.parametrize(
    "path,other",
    [
        (PATH, "unrelated file.txt"),
        ("coordination/日本語.json", "unrelated/😀.txt"),
        ("coordination/😀.json", "unrelated/日本語.txt"),
    ],
)
def test_encodable_paths_preserve_blob_stage(path: str, other: str) -> None:
    api = _TreeApi(path, other=other)
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=path
    )
    with pytest.raises(_BlobStage):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls == [
        f"git/commits/{COMMIT}",
        f"git/trees/{TREE}",
        f"git/blobs/{BLOB}",
    ]


@pytest.mark.parametrize(
    "other",
    ["/unrelated.txt", "unrelated/", "a//b", "a/./b", "a/../b", ".", ".."],
)
def test_noncanonical_tree_entry_rejected_before_blob(other: str) -> None:
    api = _TreeApi(PATH, other=other)
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=PATH
    )
    with pytest.raises(ValueError, match="tree entry path"):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls == [f"git/commits/{COMMIT}", f"git/trees/{TREE}"]


@pytest.mark.parametrize(
    "other", [".hidden", "a/.../b", "a/space name", "a/back\\slash"]
)
def test_ordinary_tree_components_preserve_blob_stage(other: str) -> None:
    test_encodable_paths_preserve_blob_stage(PATH, other)


@pytest.mark.parametrize("path", ["unrelated.txt", "a/日本語.txt", "a/😀.txt"])
@pytest.mark.parametrize("same_oid", [True, False])
def test_duplicate_unrelated_tree_paths_rejected_before_blob(
    path: str, same_oid: bool
) -> None:
    api = _TreeApi(PATH)
    api.entries.extend(
        [
            {"path": path, "type": "blob", "mode": "100644", "sha": BLOB, "size": 1},
            {
                "path": path,
                "type": "blob",
                "mode": "100644",
                "sha": BLOB if same_oid else "d" * 40,
                "size": 1,
            },
        ]
    )
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=PATH
    )
    with pytest.raises(ValueError, match="tree entry path"):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls == [f"git/commits/{COMMIT}", f"git/trees/{TREE}"]


def test_duplicate_registry_path_keeps_existing_error_boundary() -> None:
    api = _TreeApi(PATH)
    api.entries.append(api.entries[0].copy())
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=PATH
    )
    with pytest.raises(ValueError, match="registry path"):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls == [f"git/commits/{COMMIT}", f"git/trees/{TREE}"]


def test_distinct_tree_paths_may_share_content_or_casefold() -> None:
    api = _TreeApi(PATH)
    for path in ("a/child", "a/CHILD", "b/child", "b/ſample", "b/sample"):
        api.entries.append(
            {"path": path, "type": "blob", "mode": "100644", "sha": BLOB, "size": 1}
        )
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=PATH
    )
    with pytest.raises(_BlobStage):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls == [
        f"git/commits/{COMMIT}",
        f"git/trees/{TREE}",
        f"git/blobs/{BLOB}",
    ]


@pytest.mark.parametrize(
    "kind,mode",
    [("blob", "100644"), ("blob", "120000"), ("commit", "160000"), ("tree", "100644")],
)
@pytest.mark.parametrize("parent_first", [True, False])
def test_observed_non_tree_ancestor_rejected_before_blob(
    kind: str, mode: str, parent_first: bool
) -> None:
    api = _TreeApi(PATH)
    pair = [
        {"path": "unrelated", "type": kind, "mode": mode, "sha": BLOB},
        {"path": "unrelated/deep/child", "type": "blob", "mode": "100644", "sha": BLOB},
    ]
    api.entries.extend(pair if parent_first else reversed(pair))
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=PATH
    )
    with pytest.raises(ValueError, match="tree entry ancestor"):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls == [f"git/commits/{COMMIT}", f"git/trees/{TREE}"]


def test_registry_parent_cannot_be_a_blob() -> None:
    api = _TreeApi(PATH)
    api.entries.append(
        {"path": "coordination", "type": "blob", "mode": "100644", "sha": BLOB}
    )
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=PATH
    )
    with pytest.raises(ValueError, match="tree entry ancestor"):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls == [f"git/commits/{COMMIT}", f"git/trees/{TREE}"]


@pytest.mark.parametrize("parent_first", [True, False])
def test_observed_tree_ancestor_and_sibling_prefix_remain_legal(
    parent_first: bool,
) -> None:
    api = _TreeApi(PATH)
    pair = [
        {"path": "a", "type": "tree", "mode": "040000", "sha": TREE},
        {"path": "a/child", "type": "blob", "mode": "100644", "sha": BLOB},
        {"path": "ab", "type": "blob", "mode": "100644", "sha": BLOB},
        {"path": "abc/child", "type": "blob", "mode": "100644", "sha": BLOB},
    ]
    api.entries.extend(pair if parent_first else reversed(pair))
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=PATH
    )
    with pytest.raises(_BlobStage):
        reader.read_registry_bytes(REPOSITORY, COMMIT)
    assert api.calls[-1] == f"git/blobs/{BLOB}"
