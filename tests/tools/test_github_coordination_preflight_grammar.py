"""Shared grammar oracle across the four public enrollment/CAS entrypoints."""

from __future__ import annotations

import pytest

from tests.tools import test_github_coordination_enrollment_audit as audit_tests
from tests.tools import (
    test_github_coordination_enrollment_transaction as transaction_tests,
)
from tests.tools import test_github_coordination_ref_cas as cas_tests
from tests.tools import test_github_coordination_registry_cas_payload as payload_tests


class _TextAlias(str):
    pass


class _TextTrap(str):
    def strip(self, *args, **kwargs):
        raise AssertionError("foreign text inspected")

    def split(self, *args, **kwargs):
        raise AssertionError("foreign text inspected")

    def __eq__(self, other):
        raise AssertionError("foreign text compared")

    def __ne__(self, other):
        raise AssertionError("foreign text compared")

    def __hash__(self):
        raise AssertionError("foreign text hashed")


_REF_PREFIX = "refs/heads/coordination/"
_INVALID_REFS = (
    None,
    7,
    False,
    pytest.param(_TextAlias(_REF_PREFIX + "registry"), id="ref-alias"),
    pytest.param(_TextTrap(_REF_PREFIX + "registry"), id="ref-trap"),
    "refs/heads/main",
    "refs/heads/coordination",
    _REF_PREFIX,
    *(
        _REF_PREFIX + suffix
        for suffix in (
            "a..b",
            ".hidden",
            ".hidden/registry",
            "registry.lock",
            "a.lock/b",
            "registry.",
            "a/",
            "a//b",
            "/a",
            "a/./b",
            "a/../b",
            "a b",
            "a\tb",
            "a\nb",
            "a\rb",
            "a@{b",
            "a\\b",
            "a\x00b",
            "a\x01b",
            "a?b",
            "a*b",
            "a:b",
            "a[b",
            "a~b",
            "a^b",
            "a\ud800b",
            "a\x7fb",
            "日本語",
        )
    ),
)
_INVALID_PATHS = (
    None,
    7,
    False,
    pytest.param(_TextAlias(audit_tests.PATH), id="path-alias"),
    pytest.param(_TextTrap(audit_tests.PATH), id="path-trap"),
    "",
    "/registry.json",
    "coordination/../registry.json",
    "coordination//registry.json",
    "coordination/registry json",
    "coordination/\ud800.json",
    "coordination/\x00.json",
    ".",
    "./registry.json",
    "coordination/./registry.json",
    "coordination/registry.json/",
    "coordination\\registry.json",
    " registry.json",
    "registry.json ",
    "coordination/\tregistry.json",
    "coordination/\nregistry.json",
    "coordination/\rregistry.json",
    "coordination/\u3000registry.json",
)
_VALID_REFS = (
    _REF_PREFIX + "task-registry",
    _REF_PREFIX + "nested/registry-v2.1_a",
    _REF_PREFIX + "a./b",
)


@pytest.mark.parametrize("ref", _INVALID_REFS)
@pytest.mark.parametrize("endpoint", ("audit", "transaction", "ref_cas", "plan_cas"))
def test_invalid_coordination_ref_stops_before_any_transport(endpoint, ref):
    if endpoint == "audit":
        api = audit_tests.FakeGitHub()
        with pytest.raises(ValueError, match="safe coordination branch ref"):
            audit_tests.audit(api, registry_ref=ref)
        assert not api.calls
    elif endpoint == "transaction":
        graphql, rest, objects = transaction_tests.fixture()
        with pytest.raises(ValueError, match="safe coordination branch ref"):
            transaction_tests.run(graphql, rest, objects, ref_name=ref)
        assert not graphql.calls and not rest.calls and not objects.calls
        assert graphql.mutations == 0 and graphql.oid == transaction_tests.BEFORE
    elif endpoint == "ref_cas":
        api = cas_tests.FakeGraphQL()
        with pytest.raises(ValueError, match="safe coordination branch ref"):
            cas_tests._cas(api, ref_name=ref)
        assert not api.calls and api.oid == cas_tests.A
    else:
        plan, api, objects = payload_tests._fixture()
        with pytest.raises(ValueError, match="safe coordination branch ref"):
            payload_tests._cas(plan, api, objects, ref_name=ref)
        assert not api.calls and not objects.calls and api.oid == payload_tests.A


@pytest.mark.parametrize("path", _INVALID_PATHS)
@pytest.mark.parametrize("endpoint", ("audit", "transaction"))
def test_invalid_registry_path_stops_before_any_transport(endpoint, path):
    if endpoint == "audit":
        api = audit_tests.FakeGitHub()
        with pytest.raises(
            ValueError, match="registry path must be a safe relative Git tree path"
        ):
            audit_tests.audit(api, registry_path=path)
        assert not api.calls
    else:
        graphql, rest, objects = transaction_tests.fixture()
        with pytest.raises(
            ValueError, match="registry path must be a safe relative Git tree path"
        ):
            transaction_tests.run(graphql, rest, objects, registry_path=path)
        assert not graphql.calls and not rest.calls and not objects.calls
        assert graphql.mutations == 0 and graphql.oid == transaction_tests.BEFORE


def _assert_no_authority(result):
    for key in (
        "authoritative_registry_established",
        "task_registry_complete",
        "cleanup_authorized",
    ):
        assert result[key] is False


@pytest.mark.parametrize("ref", _VALID_REFS)
@pytest.mark.parametrize("endpoint", ("audit", "transaction", "ref_cas", "plan_cas"))
def test_valid_nested_coordination_ref_survives_fake_readback(
    endpoint, ref, monkeypatch
):
    # These are the real entrypoints with existing fake transports, not
    # production GitHub operations. Preserve the exact caller ref spelling.
    suffix = "git/ref/" + ref.removeprefix("refs/")
    if endpoint == "audit":
        monkeypatch.setattr(audit_tests, "REF", ref)
        api = audit_tests.FakeGitHub()
        observation = audit_tests.audit(api)
        assert observation.registry_oid == audit_tests.COMMIT
        assert observation.stable_readback_verified is True
        assert ("GET", suffix) in api.calls
        assert all(method == "GET" for method, _ in api.calls)
        assert observation.authoritative_registry_established is False
        assert observation.task_registry_complete is False
        assert observation.cleanup_authorized is False
    elif endpoint == "transaction":
        monkeypatch.setattr(transaction_tests, "REGISTRY_REF", ref)
        graphql, rest, objects = transaction_tests.fixture()
        result = transaction_tests.run(graphql, rest, objects)
        assert result["ref_name"] == ref
        assert result["registry_snapshot_verified"] is True
        assert ("GET", suffix) in rest.calls
        assert graphql.mutations == 1 and graphql.oid == transaction_tests.AFTER
        assert result["enrollment_persisted"] is False
        assert result["lease_reassignment_authorized"] is False
        _assert_no_authority(result)
    elif endpoint == "ref_cas":
        api = cas_tests.FakeGraphQL()
        result = cas_tests._cas(api, ref_name=ref)
        assert result["ref_name"] == ref and result["readback_verified"] is True
        assert api.oid == cas_tests.B
        assert api.calls[0][1]["ref"] == ref
        assert api.calls[1][1]["input"]["refUpdates"][0]["name"] == ref
        assert api.calls[-1][1]["ref"] == ref
        _assert_no_authority(result)
    else:
        plan, api, objects = payload_tests._fixture()
        result = payload_tests._cas(plan, api, objects, ref_name=ref)
        assert result["ref_name"] == ref and result["payload_readback_verified"] is True
        assert api.oid == payload_tests.B
        _assert_no_authority(result)


@pytest.mark.parametrize(
    "path", ("coordination/nested/registry-v2.json", "coordination/日本語.json")
)
@pytest.mark.parametrize("endpoint", ("audit", "transaction"))
def test_valid_registry_path_survives_fake_object_readback(endpoint, path, monkeypatch):
    if endpoint == "audit":
        monkeypatch.setattr(audit_tests, "PATH", path)
        api = audit_tests.FakeGitHub()
        result = audit_tests.audit(api, registry_path=path)
        assert result.registry_digest == api.registry.digest()
        assert result.registry_oid == audit_tests.COMMIT
        assert result.stable_readback_verified is True
        assert ("GET", "git/blobs/" + api.blob) in api.calls
        assert all(method == "GET" for method, _ in api.calls)
        for key in (
            "enrollment_persisted",
            "authoritative_registry_established",
            "task_registry_complete",
            "lease_reassignment_authorized",
            "cleanup_authorized",
        ):
            assert getattr(result, key) is False
    else:
        monkeypatch.setattr(transaction_tests, "PATH", path)
        graphql, rest, objects = transaction_tests.fixture()
        result = transaction_tests.run(graphql, rest, objects, registry_path=path)
        assert result["registry_snapshot_verified"] is True
        assert result["source_readback_verified"] is True
        assert result["payload_readback_verified"] is True
        assert graphql.mutations == 1 and graphql.oid == transaction_tests.AFTER
        assert result["enrollment_persisted"] is False
        assert result["lease_reassignment_authorized"] is False
        _assert_no_authority(result)


@pytest.mark.parametrize(
    ("stored", "requested"),
    [
        ("coordination/registry.json", "coordination/registry.json.bak"),
        ("coordination/registry.json", "Coordination/registry.json"),
        ("coordination/registry.json", "prefix/coordination/registry.json"),
        ("coordination/é.json", "coordination/é.json"),
    ],
)
@pytest.mark.parametrize("endpoint", ("audit", "transaction"))
def test_registry_path_must_match_exact_tree_entry_before_blob_or_cas(
    endpoint, stored, requested, monkeypatch
):
    if endpoint == "audit":
        monkeypatch.setattr(audit_tests, "PATH", stored)
        api = audit_tests.FakeGitHub()
        with pytest.raises(
            ValueError, match="registry path must exist exactly once in Git tree"
        ):
            audit_tests.audit(api, registry_path=requested)
        assert any(s.startswith("git/trees/") for _, s in api.calls)
        assert all(method == "GET" for method, _ in api.calls)
        assert not any(s.startswith("git/blobs/") for _, s in api.calls)
    else:
        monkeypatch.setattr(transaction_tests, "PATH", stored)
        graphql, rest, objects = transaction_tests.fixture()
        with pytest.raises(
            ValueError, match="registry path must exist exactly once in Git tree"
        ):
            transaction_tests.run(graphql, rest, objects, registry_path=requested)
        assert any(s.startswith("git/trees/") for _, s in rest.calls)
        assert all(method == "GET" for method, _ in rest.calls)
        assert not any(s.startswith("git/blobs/") for _, s in rest.calls)
        assert graphql.mutations == 0 and graphql.oid == transaction_tests.BEFORE
        assert not objects.calls


@pytest.mark.parametrize(
    ("kind", "mode", "duplicate", "message"),
    [
        (
            "blob",
            "100644",
            True,
            "duplicate tree entry path prevents registry path uniqueness",
        ),
        ("tree", "040000", False, r"registry path must be an ordinary blob \(100644\)"),
        (
            "commit",
            "160000",
            False,
            r"registry path must be an ordinary blob \(100644\)",
        ),
        ("blob", "120000", False, r"registry path must be an ordinary blob \(100644\)"),
        ("blob", "100755", False, r"registry path must be an ordinary blob \(100644\)"),
    ],
)
@pytest.mark.parametrize("endpoint", ("audit", "transaction"))
def test_registry_tree_entry_must_be_unique_ordinary_blob_before_read_or_cas(
    endpoint, kind, mode, duplicate, message
):
    path = audit_tests.PATH if endpoint == "audit" else transaction_tests.PATH
    entry = {"path": path, "type": kind, "mode": mode, "sha": "e" * 40, "size": 1}
    entries = [entry, dict(entry)] if duplicate else [entry]
    if endpoint == "audit":
        api = audit_tests.FakeGitHub()
        api.drifts[f"git/trees/{audit_tests.TREE}"] = (1, {"tree": entries})
        with pytest.raises(ValueError, match=f"^{message}$"):
            audit_tests.audit(api, registry_path=path)
        assert any(s.startswith("git/trees/") for _, s in api.calls)
        assert all(method == "GET" for method, _ in api.calls)
        assert not any(s.startswith("git/blobs/") for _, s in api.calls)
    else:
        graphql, rest, objects = transaction_tests.fixture()
        rest.drift[f"git/trees/{transaction_tests.BEFORE_TREE}"] = (
            1,
            {"tree": entries},
        )
        with pytest.raises(ValueError, match=f"^{message}$"):
            transaction_tests.run(graphql, rest, objects, registry_path=path)
        assert any(s.startswith("git/trees/") for _, s in rest.calls)
        assert all(method == "GET" for method, _ in rest.calls)
        assert not any(s.startswith("git/blobs/") for _, s in rest.calls)
        assert graphql.mutations == 0 and graphql.oid == transaction_tests.BEFORE
        assert not objects.calls


@pytest.mark.parametrize(
    "fault",
    ("distinct-blob", "blob-tree", "tree-blob", "truncated-true", "truncated-null"),
)
@pytest.mark.parametrize("endpoint", ("audit", "transaction"))
def test_ambiguous_or_incomplete_tree_stops_before_blob_read_or_cas(endpoint, fault):
    """Same path is ambiguous regardless of entry identity, type, or ordering."""
    path = audit_tests.PATH if endpoint == "audit" else transaction_tests.PATH
    blob = {"path": path, "type": "blob", "mode": "100644", "sha": "e" * 40, "size": 1}
    tree = {"path": path, "type": "tree", "mode": "040000", "sha": "f" * 40}
    if fault.startswith("truncated"):
        patch = {
            "tree": [blob],
            "truncated": True if fault == "truncated-true" else None,
        }
        message = "tree truncated state is missing or true"
    else:
        entries = {
            "distinct-blob": [blob, {**blob, "sha": "f" * 40}],
            "blob-tree": [blob, tree],
            "tree-blob": [tree, blob],
        }[fault]
        patch = {"tree": entries}
        message = "duplicate tree entry path prevents registry path uniqueness"
    if endpoint == "audit":
        api = audit_tests.FakeGitHub()
        api.drifts[f"git/trees/{audit_tests.TREE}"] = (1, patch)
        with pytest.raises(ValueError, match=f"^{message}$"):
            audit_tests.audit(api, registry_path=path)
        assert any(s.startswith("git/trees/") for _, s in api.calls)
        assert all(method == "GET" for method, _ in api.calls)
        assert not any(s.startswith("git/blobs/") for _, s in api.calls)
    else:
        graphql, rest, objects = transaction_tests.fixture()
        rest.drift[f"git/trees/{transaction_tests.BEFORE_TREE}"] = (1, patch)
        with pytest.raises(ValueError, match=f"^{message}$"):
            transaction_tests.run(graphql, rest, objects, registry_path=path)
        assert any(s.startswith("git/trees/") for _, s in rest.calls)
        assert all(method == "GET" for method, _ in rest.calls)
        assert not any(s.startswith("git/blobs/") for _, s in rest.calls)
        assert graphql.mutations == 0 and graphql.oid == transaction_tests.BEFORE
        assert not objects.calls
