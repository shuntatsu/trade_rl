"""Independent negative oracles for the protected registry writer contract."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from tools.github_coordination_writer_policy import (
    REGISTRY_REF,
    WriterPolicy,
    observe_writer_policy,
    render_rulesets,
)


def policy() -> WriterPolicy:
    return WriterPolicy(
        repository="owner/repo",
        repository_id=21,
        repository_node_id="R_repo",
        owner_user_id=31,
        coordinator_user_id=41,
        coordinator_login="coordinator",
        coordinator_node_id="U_coord",
        writer_ruleset_id=51,
        retention_ruleset_id=52,
    )


# Independent expected GitHub wire contract. Do not derive the fake server
# fixtures from the implementation's renderer.
def fixtures() -> tuple[dict, dict]:
    common = {
        "full_name": "owner/repo",
        "id": 21,
        "node_id": "R_repo",
        "default_branch": "main",
        "owner": {"id": 31, "type": "User"},
    }
    admin = {
        "user": {"id": 31, "login": "owner", "node_id": "U_owner", "type": "User"},
        "repos/owner/repo": {
            **common,
            "permissions": {
                "admin": True,
                "maintain": True,
                "push": True,
                "pull": True,
            },
        },
    }
    writer = {
        "user": {
            "id": 41,
            "login": "coordinator",
            "node_id": "U_coord",
            "type": "User",
        },
        "repos/owner/repo": {
            **common,
            "permissions": {
                "admin": False,
                "maintain": False,
                "push": True,
                "pull": True,
            },
        },
    }
    for identifier, name, bypass, rules in (
        (
            51,
            "coordination-registry-single-writer",
            [{"actor_type": "User", "actor_id": 41, "bypass_mode": "always"}],
            [
                {"type": "creation"},
                {
                    "type": "update",
                    "parameters": {"update_allows_fetch_and_merge": False},
                },
            ],
        ),
        (
            52,
            "coordination-registry-no-delete-or-rewrite",
            [],
            [{"type": "deletion"}, {"type": "non_fast_forward"}],
        ),
    ):
        admin[f"repos/owner/repo/rulesets/{identifier}"] = {
            "id": identifier,
            "name": name,
            "target": "branch",
            "source_type": "Repository",
            "source": "owner/repo",
            "enforcement": "active",
            "bypass_actors": bypass,
            "conditions": {
                "ref_name": {
                    "include": ["refs/heads/coordination/task-registry"],
                    "exclude": [],
                }
            },
            "rules": rules,
            "node_id": f"RRS_{identifier}",
            "updated_at": "2026-12-01T10:00:00Z",
        }
    effective = [
        {
            **rule,
            "ruleset_id": rid,
            "ruleset_source_type": "Repository",
            "ruleset_source": "owner/repo",
        }
        for rid in (51, 52)
        for rule in admin[f"repos/owner/repo/rulesets/{rid}"]["rules"]
    ]
    writer["repos/owner/repo/rules/branches/coordination%2Ftask-registry"] = effective
    return admin, writer


class FakeApi:
    def __init__(self, data: dict) -> None:
        self.data = data
        self.calls: list[tuple[str, dict[str, str] | None]] = []

    def get(self, path: str, *, query: dict[str, str] | None = None) -> Any:
        self.calls.append((path, query))
        return deepcopy(self.data[path])


def test_render_two_rulesets_never_gives_writer_delete_or_force_bypass():
    result = render_rulesets(41)
    assert len(result) == 2
    admin, _ = fixtures()
    for index, rid in enumerate((51, 52)):
        fixture = admin[f"repos/owner/repo/rulesets/{rid}"]
        assert result[index] == {
            key: fixture[key]
            for key in (
                "name",
                "target",
                "enforcement",
                "bypass_actors",
                "conditions",
                "rules",
            )
        }
    assert REGISTRY_REF == "refs/heads/coordination/task-registry"


def test_policy_readback_is_stable_observation_not_authority():
    a, w = fixtures()
    admin, writer = FakeApi(a), FakeApi(w)
    result = observe_writer_policy(admin, writer, policy=policy())
    assert result.policy == policy()
    assert len(result.digest) == 64
    assert result.policy_readback_verified is True
    assert result.authoritative_registry_established is False
    assert result.task_registry_complete is False
    assert result.lease_reassignment_authorized is False
    assert result.cleanup_authorized is False
    assert len(admin.calls) == 8
    assert len(writer.calls) == 6
    assert admin.calls[:4] == admin.calls[4:]
    assert writer.calls[:3] == writer.calls[3:]
    assert writer.calls[2] == (
        "repos/owner/repo/rules/branches/coordination%2Ftask-registry",
        {"per_page": "100", "page": "1"},
    )


@pytest.mark.parametrize(
    ("part", "key", "value"),
    [
        ("writer_user", "id", 31),
        ("writer_user", "node_id", "U_other"),
        ("writer_user", "login", "owner"),
        ("writer_user", "type", "Bot"),
        ("writer_repo", "id", 22),
        ("writer_repo", "node_id", "R_other"),
        ("writer_repo", "default_branch", "other"),
        (
            "writer_repo",
            "permissions",
            {"admin": True, "maintain": False, "push": True, "pull": True},
        ),
        (
            "writer_repo",
            "permissions",
            {"admin": False, "maintain": True, "push": True, "pull": True},
        ),
        (
            "writer_repo",
            "permissions",
            {"admin": False, "maintain": False, "push": False, "pull": True},
        ),
        ("admin_repo", "permissions", {"admin": False, "push": True}),
        ("writer_rule", "enforcement", "evaluate"),
        ("writer_rule", "id", True),
        ("writer_rule", "target", "tag"),
        ("writer_rule", "source", "owner/other"),
        ("writer_rule", "source_type", "Organization"),
        ("writer_rule", "bypass_actors", []),
        (
            "writer_rule",
            "bypass_actors",
            [
                {
                    "actor_type": "RepositoryRole",
                    "actor_id": 5,
                    "bypass_mode": "always",
                },
                {"actor_type": "User", "actor_id": 41, "bypass_mode": "always"},
            ],
        ),
        (
            "writer_rule",
            "conditions",
            {"ref_name": {"include": ["~ALL"], "exclude": []}},
        ),
        (
            "writer_rule",
            "conditions",
            {
                "ref_name": {
                    "include": ["refs/heads/coordination/task-registry"],
                    "exclude": ["refs/heads/coordination/task-registry"],
                }
            },
        ),
        (
            "writer_rule",
            "rules",
            [
                {"type": "creation"},
                {
                    "type": "update",
                    "parameters": {"update_allows_fetch_and_merge": True},
                },
            ],
        ),
        (
            "writer_rule",
            "rules",
            [
                {"type": "creation"},
                {
                    "type": "update",
                    "parameters": {"update_allows_fetch_and_merge": False},
                },
                {"type": "deletion"},
            ],
        ),
        (
            "retention_rule",
            "bypass_actors",
            [{"actor_type": "User", "actor_id": 41, "bypass_mode": "always"}],
        ),
        ("retention_rule", "rules", [{"type": "deletion"}]),
    ],
)
def test_policy_rejects_wrong_actor_role_target_or_rule(part, key, value):
    a, w = fixtures()
    targets = {
        "writer_user": w["user"],
        "writer_repo": w["repos/owner/repo"],
        "admin_repo": a["repos/owner/repo"],
        "writer_rule": a["repos/owner/repo/rulesets/51"],
        "retention_rule": a["repos/owner/repo/rulesets/52"],
    }
    targets[part][key] = value
    with pytest.raises((ValueError, RuntimeError)):
        observe_writer_policy(FakeApi(a), FakeApi(w), policy=policy())


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "wrong_id", "wrong_source", "extra"]
)
def test_effective_branch_rules_must_match_exactly(change):
    a, w = fixtures()
    rows = w["repos/owner/repo/rules/branches/coordination%2Ftask-registry"]
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(deepcopy(rows[0]))
    elif change == "wrong_id":
        rows[0]["ruleset_id"] = 52
    elif change == "wrong_source":
        rows[0]["ruleset_source_type"] = "Organization"
    else:
        rows.append(
            {
                "type": "pull_request",
                "ruleset_id": 53,
                "ruleset_source_type": "Repository",
                "ruleset_source": "owner/repo",
            }
        )
    with pytest.raises((ValueError, RuntimeError)):
        observe_writer_policy(FakeApi(a), FakeApi(w), policy=policy())


def test_bypass_hidden_from_non_admin_read_is_not_empty_bypass():
    a, w = fixtures()
    del a["repos/owner/repo/rulesets/52"]["bypass_actors"]
    with pytest.raises((ValueError, RuntimeError)):
        observe_writer_policy(FakeApi(a), FakeApi(w), policy=policy())


def test_policy_edit_after_first_read_rejected_even_if_rules_unchanged():
    a, w = fixtures()

    class Changing(FakeApi):
        def get(self, path, *, query=None):
            result = super().get(path, query=query)
            if path.endswith("/51") and self.calls.count((path, query)) == 2:
                result["updated_at"] = "2026-12-01T10:01:00Z"
            return result

    with pytest.raises(ValueError, match="changed"):
        observe_writer_policy(Changing(a), FakeApi(w), policy=policy())


def test_policy_rejects_same_owner_and_coordinator_before_transport():
    from dataclasses import replace

    with pytest.raises(ValueError):
        replace(policy(), coordinator_user_id=31)
    with pytest.raises(ValueError):
        replace(policy(), writer_ruleset_id=52)


def test_policy_transport_binds_https_get_role_path_and_query(monkeypatch):
    import urllib.request

    from tools.github_coordination_writer_policy import GitHubPolicyReadHttpApi

    requests = []

    class Response:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, limit):
            assert limit == 1024 * 1024 + 1
            return b"[]"

    class Opener:
        def open(self, request, *, timeout):
            requests.append(request)
            assert timeout == 30
            return Response()

    monkeypatch.setattr(urllib.request, "build_opener", lambda handler: Opener())
    reader = GitHubPolicyReadHttpApi("fixture-token", policy=policy(), admin=False)
    path = "repos/owner/repo/rules/branches/coordination%2Ftask-registry"
    assert reader.get(path, query={"page": "1", "per_page": "100"}) == []
    assert requests[0].get_method() == "GET"
    assert requests[0].full_url == (
        "https://api.github.com/repos/owner/repo/rules/branches/"
        "coordination%2Ftask-registry?per_page=100&page=1"
    )
    assert requests[0].get_header("Authorization") == "Bearer fixture-token"
    for other, query in (
        ("https://example.invalid/user", None),
        ("repos/owner/other", None),
        ("repos/owner/repo/rulesets/51", None),
        (path, {"per_page": "100", "page": "2"}),
        (path, None),
    ):
        with pytest.raises(ValueError):
            reader.get(other, query=query)
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        (b'{"id":1,"id":2}', {}),
        (b'{"id":NaN}', {}),
        (b'{"id":1.0}', {}),
        (b"\xff", {}),
        (b"[]", {"Link": '<https://api.github.com/next>; rel="next"'}),
        (b"", {}),
        (b" " * (1024 * 1024 + 1), {}),
    ],
)
def test_policy_transport_rejects_invalid_or_incomplete_wire_response(
    monkeypatch, body, headers
):
    import urllib.request

    from tools.github_coordination_writer_policy import GitHubPolicyReadHttpApi

    class Response:
        def __init__(self):
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, limit):
            return body[:limit]

    class Opener:
        def open(self, request, *, timeout):
            return Response()

    monkeypatch.setattr(urllib.request, "build_opener", lambda handler: Opener())
    api = GitHubPolicyReadHttpApi("fixture-token", policy=policy(), admin=True)
    with pytest.raises(ValueError):
        api.get("user")


def test_policy_transport_failure_is_redacted(monkeypatch):
    import urllib.error
    import urllib.request

    from tools.github_coordination_writer_policy import GitHubPolicyReadHttpApi

    class Opener:
        def open(self, request, *, timeout):
            raise urllib.error.URLError("fixture-private-detail")

    monkeypatch.setattr(urllib.request, "build_opener", lambda handler: Opener())
    api = GitHubPolicyReadHttpApi("fixture-token", policy=policy(), admin=True)
    with pytest.raises(RuntimeError, match="authority is unverified") as error:
        api.get("user")
    assert "fixture-private-detail" not in str(error.value)
    assert error.value.__suppress_context__


@pytest.mark.parametrize("secret", ["", "a b", "a\n", "a\x00", "日本語"])
def test_policy_transport_rejects_non_printable_non_ascii_credential(secret):
    from tools.github_coordination_writer_policy import GitHubPolicyReadHttpApi

    with pytest.raises(ValueError):
        GitHubPolicyReadHttpApi(secret, policy=policy(), admin=True)


def test_policy_actor_id_boolean_or_float_cannot_match_integer():
    a, w = fixtures()
    a["repos/owner/repo/rulesets/51"]["bypass_actors"][0]["actor_id"] = 41.0
    with pytest.raises(ValueError):
        observe_writer_policy(FakeApi(a), FakeApi(w), policy=policy())


def test_policy_check_cannot_read_credentials_in_noninteractive_context(monkeypatch):
    import getpass
    import sys

    from tools.github_coordination_writer_policy import check_policy_interactive

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    def forbidden(*args, **kwargs):
        pytest.fail("noninteractive execution must not request a credential")

    monkeypatch.setattr(getpass, "getpass", forbidden)
    with pytest.raises(ValueError, match="trusted local terminal"):
        check_policy_interactive(policy())
