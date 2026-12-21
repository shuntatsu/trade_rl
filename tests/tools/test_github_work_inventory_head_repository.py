"""PR repository identity must distinguish unavailable from truncated metadata."""

from __future__ import annotations

import pytest

from tests.tools.test_github_work_inventory import FakeWorkApi
from tools import github_work_inventory
from tools.branch_hygiene import GitHubApi
from tools.github_work_inventory import GitHubWorkApi, _pull_identity, build_inventory

_REPOSITORY = "shuntatsu/trade_rl"


class _RepositoryAlias(str):
    def partition(self, *args, **kwargs):
        raise AssertionError("foreign repository inspected")

    def casefold(self):
        raise AssertionError("foreign repository compared")

    def split(self, *args, **kwargs):
        raise AssertionError("foreign repository inspected")


def _pr(head_repository_fields: dict[str, object]) -> dict[str, object]:
    return {
        "state": "open",
        "number": 123,
        "head": {
            "ref": "feature/current",
            "sha": "d" * 40,
            **head_repository_fields,
        },
        "base": {
            "ref": "main",
            "sha": "a" * 40,
            "repo": {"full_name": _REPOSITORY},
        },
    }


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, id="missing-repo-key"),
        pytest.param({"repo": {}}, id="missing-full-name"),
        pytest.param({"repo": {"full_name": None}}, id="null-full-name"),
        pytest.param({"repo": {"full_name": ""}}, id="empty-full-name"),
        pytest.param({"repo": {"full_name": " \t"}}, id="blank-full-name"),
    ],
)
def test_incomplete_head_repository_is_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="PR head repository"):
        _pull_identity(_pr(fields), _REPOSITORY)


@pytest.mark.parametrize(
    ("repo", "expected_repository"),
    [
        pytest.param(None, None, id="explicitly-unavailable"),
        pytest.param({"full_name": "other/fork"}, "other/fork", id="fork"),
        pytest.param(
            {"full_name": "Shuntatsu/Trade_RL"}, "shuntatsu/trade_rl", id="local"
        ),
    ],
)
def test_complete_head_repository_identity_is_preserved(
    repo: dict[str, str] | None, expected_repository: str | None
) -> None:
    assert _pull_identity(_pr({"repo": repo}), _REPOSITORY) == (
        123,
        "d" * 40,
        "main",
        "a" * 40,
        expected_repository,
        "feature/current",
    )


@pytest.mark.parametrize(
    "full_name",
    (
        " shuntatsu/trade_rl",
        "shuntatsu/trade_rl ",
        "shuntatsu//trade_rl",
        "shuntatsu/trade_rl/extra",
        "shuntatsu/",
        "/trade_rl",
        "shuntatsu",
        "\u017fhuntatsu/trade_rl",
        "shuntatsu/trade_RL\t",
        "shuntatsu/../trade_rl",
        "./.",
        "../..",
        "owner/.",
        "../fork",
        "shuntatsu/\ud800",
    ),
)
def test_malformed_head_repository_name_fails_closed(full_name: str) -> None:
    with pytest.raises(ValueError, match="PR head repository"):
        _pull_identity(_pr({"repo": {"full_name": full_name}}), _REPOSITORY)


@pytest.mark.parametrize(
    "full_name",
    (
        "\u017fhuntatsu/trade_rl",
        "\u017fHUNTATSU/TRADE_RL",
        " shuntatsu/trade_rl",
        "shuntatsu/trade_rl ",
    ),
)
def test_malformed_base_repository_name_fails_closed(full_name: str) -> None:
    pull = _pr({"repo": {"full_name": _REPOSITORY}})
    base = pull["base"]
    assert isinstance(base, dict)
    base["repo"] = {"full_name": full_name}
    with pytest.raises(ValueError, match="PR base"):
        _pull_identity(pull, _REPOSITORY)


@pytest.mark.parametrize(
    ("full_name", "expected_repository"),
    (
        ("SHUNTATSU/TRADE_RL", "shuntatsu/trade_rl"),
        (
            "organization-with-hyphen/repo.with.dot",
            "organization-with-hyphen/repo.with.dot",
        ),
        ("organization/repo_a-b", "organization/repo_a-b"),
    ),
)
def test_native_ascii_repository_names_keep_local_and_fork_contract(
    full_name: str, expected_repository: str
) -> None:
    pull = _pr({"repo": {"full_name": full_name}})
    assert _pull_identity(pull, _REPOSITORY)[-2:] == (
        expected_repository,
        "feature/current",
    )


@pytest.mark.parametrize(
    "name", ["./.", "../..", "owner/.", "../fork", _RepositoryAlias(_REPOSITORY)]
)
@pytest.mark.parametrize("endpoint", ("adapter", "inventory", "retirement-client"))
def test_inventory_rejects_invalid_target_before_transport(name, endpoint, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("transport reached for invalid target")

    if endpoint == "retirement-client":
        with pytest.raises(ValueError, match="repository must"):
            GitHubApi(repository=name, token="fake", api_url="https://api.github.test")
        return
    if endpoint == "adapter":
        monkeypatch.setattr(github_work_inventory, "GitHubApi", forbidden)
        with pytest.raises(ValueError, match="repository must"):
            GitHubWorkApi(repository=name, token="fake")
        return
    api = FakeWorkApi()
    api.repository = name
    for method in (
        "repository_default_branch",
        "branches",
        "open_pulls",
        "open_issues",
        "issue_comments",
        "compare_head_to_main",
        "unfinished_workflow_branch_names",
    ):
        monkeypatch.setattr(api, method, forbidden, raising=False)
    with pytest.raises(ValueError, match="repository must"):
        build_inventory(api, include_workflow_refs=True)


@pytest.mark.parametrize("compare_prs", (False, True))
@pytest.mark.parametrize("name", ("../..", _RepositoryAlias("other/fork")))
def test_inventory_rejects_malformed_fork_before_projection(
    compare_prs, name, monkeypatch
):
    api = FakeWorkApi()
    api.pull_rows = [_pr({"repo": {"full_name": name}})]

    def forbidden(*args, **kwargs):
        pytest.fail("comparison or later projection reached")

    monkeypatch.setattr(api, "compare_head_to_main", forbidden)
    monkeypatch.setattr(api, "open_issues", forbidden)
    monkeypatch.setattr(api, "issue_comments", forbidden)
    monkeypatch.setattr(
        api, "unfinished_workflow_branch_names", forbidden, raising=False
    )
    with pytest.raises(ValueError, match="PR head repository"):
        build_inventory(api, compare_prs=compare_prs, include_workflow_refs=True)


def test_pull_identity_rejects_non_native_target_before_comparison():
    with pytest.raises(ValueError, match="repository must"):
        _pull_identity(_pr({"repo": None}), _RepositoryAlias(_REPOSITORY))
