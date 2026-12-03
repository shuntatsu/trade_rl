from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[2] / "deploy/m2-publication/provision.py"
SPEC = importlib.util.spec_from_file_location("m2_publication_provision", PATH)
assert SPEC is not None and SPEC.loader is not None
provision = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(provision)


def fake_plan(monkeypatch, *, users=(), groups=(), existing=False):
    monkeypatch.setattr(
        provision, "_protected", lambda path, **kw: [[1, 2, 0, 0, 0o40755]]
    )
    monkeypatch.setattr(
        provision,
        "_exists",
        lambda name, *, group: name in (groups if group else users),
    )
    monkeypatch.setattr(provision, "_present", lambda path: existing)
    return provision.observe_plan()


def test_plan_is_fixed_create_only_and_never_certifies(monkeypatch):
    plan = fake_plan(monkeypatch)
    assert plan["collisions"] == []
    assert plan["deployment_certified"] is False
    assert plan["layout"] == [
        {
            "path": "/var/lib/trade-rl-m2",
            "owner": "root",
            "mode": 0o750,
            "group": provision.READER,
        },
        {
            "path": "/var/lib/trade-rl-m2/code",
            "owner": "root",
            "mode": 0o2750,
            "group": provision.READER,
        },
        {
            "path": "/var/lib/trade-rl-m2/probes",
            "owner": provision.PUBLISHER,
            "mode": 0o2750,
            "group": provision.READER,
        },
    ]
    assert len(plan["accounts"]) == 5
    provision._approved(plan, provision.digest(plan))
    assert provision.digest(plan) == provision.digest(
        dict(reversed(list(plan.items())))
    )


@pytest.mark.parametrize("confirmation", [None, "", "0" * 64, "yes"])
def test_confirmation_rejects_missing_or_wrong_hash(monkeypatch, confirmation):
    with pytest.raises(provision.Hold, match="confirmation"):
        provision._approved(fake_plan(monkeypatch), confirmation)


@pytest.mark.parametrize(
    "users,groups,existing",
    [
        ((provision.PUBLISHER,), (), False),
        ((provision.WORKER,), (), False),
        ((), (provision.PUBLISHER,), False),
        ((), (provision.WORKER,), False),
        ((), (provision.READER,), False),
        ((), (), True),
    ],
)
def test_collision_holds_even_with_matching_plan(monkeypatch, users, groups, existing):
    plan = fake_plan(monkeypatch, users=users, groups=groups, existing=existing)
    assert len(plan["collisions"]) == 1
    with pytest.raises(provision.Hold, match="existing account/group/path"):
        provision._approved(plan, provision.digest(plan))


def test_parent_change_invalidates_confirmation(monkeypatch):
    plan = fake_plan(monkeypatch)
    changed = {**plan, "parent_identity": [[1, 3, 0, 0, 0o40755]]}
    with pytest.raises(provision.Hold, match="confirmation"):
        provision._approved(changed, provision.digest(plan))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only operator boundary")
def test_nonroot_apply_cannot_dispatch(monkeypatch, capsys):
    monkeypatch.setattr(os, "geteuid", lambda: 1000)

    def forbidden(*args, **kwargs):
        pytest.fail("unprivileged apply dispatched a subprocess")

    monkeypatch.setattr(subprocess, "run", forbidden)
    assert provision.main(["apply", "--confirm", "0" * 64]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "HOLD"
    assert report["automatic_retry"] is False
    assert report["deployment_certified"] is False


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only filesystem operations")
def test_dangling_symlink_is_a_collision(tmp_path):
    path = tmp_path / "dangling"
    path.symlink_to(tmp_path / "missing")
    assert provision._present(path)
    assert not path.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only filesystem operations")
@pytest.mark.parametrize("kind", ["directory", "file", "symlink"])
def test_exclusive_creation_does_not_touch_existing_path(tmp_path, kind):
    target = tmp_path / provision.PREFIX
    if kind == "directory":
        target.mkdir()
        (target / "sentinel").write_text("keep")
    elif kind == "file":
        target.write_text("keep")
    else:
        target.symlink_to(tmp_path / "missing")
    before = target.lstat()
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(FileExistsError):
            provision.create_layout(fd, 60001, 60002)
    finally:
        os.close(fd)
    after = target.lstat()
    assert (before.st_ino, before.st_mode, before.st_uid, before.st_gid) == (
        after.st_ino,
        after.st_mode,
        after.st_uid,
        after.st_gid,
    )
    if kind == "directory":
        assert (target / "sentinel").read_text() == "keep"
    elif kind == "file":
        assert target.read_text() == "keep"
    else:
        assert target.is_symlink()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only filesystem operations")
def test_partial_creation_stops_without_retry_or_rollback(tmp_path, monkeypatch):
    calls = []

    def finish(fd, **kwargs):
        calls.append(kwargs)
        raise OSError("injected chown failure")

    monkeypatch.setattr(provision, "_finish_dir", finish)
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError, match="injected"):
            provision.create_layout(fd, 60001, 60002)
        assert len(calls) == 1
        assert (tmp_path / provision.PREFIX / "code").is_dir()
        assert not (tmp_path / provision.PREFIX / "probes").exists()
        with pytest.raises(FileExistsError):
            provision.create_layout(fd, 60001, 60002)
        assert len(calls) == 1
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only account database")
def test_account_roster_and_membership_rejection(monkeypatch):
    import grp
    import pwd

    users = {
        name: SimpleNamespace(
            pw_name=name,
            pw_uid=60001 + i,
            pw_gid=61001 + i,
            pw_dir=provision.HOME,
            pw_shell=provision.SHELL,
        )
        for i, name in enumerate(provision.USERS)
    }
    groups = {
        name: SimpleNamespace(
            gr_name=name,
            gr_gid=61001 + i,
            gr_mem=list(provision.USERS) if name == provision.READER else [],
        )
        for i, name in enumerate(provision.GROUPS)
    }
    monkeypatch.setattr(pwd, "getpwnam", users.__getitem__)
    monkeypatch.setattr(pwd, "getpwall", lambda: list(users.values()))
    monkeypatch.setattr(grp, "getgrnam", groups.__getitem__)
    monkeypatch.setattr(grp, "getgrall", lambda: list(groups.values()))
    monkeypatch.setattr(os, "getgrouplist", lambda name, gid: [gid, 61003])
    monkeypatch.setattr(provision, "_locked", lambda name: True)
    assert provision.verify_accounts() == (60001, 60002, 61003)

    groups[provision.READER].gr_mem.append("unrelated")
    with pytest.raises(provision.Hold, match="reader group roster"):
        provision.verify_accounts()
    groups[provision.READER].gr_mem.pop()
    monkeypatch.setattr(os, "getgrouplist", lambda name, gid: [gid, 61003, 42])
    with pytest.raises(provision.Hold, match="account policy"):
        provision.verify_accounts()
    monkeypatch.setattr(os, "getgrouplist", lambda name, gid: [gid, 61003])
    users["unrelated"] = SimpleNamespace(pw_name="unrelated", pw_uid=60001, pw_gid=3)
    with pytest.raises(provision.Hold, match="UID/GID alias"):
        provision.verify_accounts()
    del users["unrelated"]
    groups["unrelated"] = SimpleNamespace(gr_name="unrelated", gr_gid=61003, gr_mem=[])
    with pytest.raises(provision.Hold, match="group alias"):
        provision.verify_accounts()


@pytest.mark.parametrize(
    "raw,expected",
    [
        (b"trade-rl-m2-publisher:!*:1::::::\n", True),
        (b"trade-rl-m2-publisher:!:1::::::\n", True),
        (b"trade-rl-m2-publisher::1::::::\n", False),
        (b"other:!:1::::::\n", False),
        (b"trade-rl-m2-publisher:!:1::::::\nother:!:1::::::\n", False),
    ],
)
def test_locked_password_parser_does_not_accept_empty_or_other_account(
    monkeypatch, raw, expected
):
    seen = []

    def run(args, **kwargs):
        seen.append(args)
        return SimpleNamespace(returncode=0, stdout=raw)

    monkeypatch.setattr(subprocess, "run", run)
    assert provision._locked(provision.PUBLISHER) is expected
    assert seen == [[provision.GETENT, "shadow", provision.PUBLISHER]]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only local plan")
def test_plan_default_is_readonly(monkeypatch, capsys):
    fake_plan(monkeypatch)
    monkeypatch.setattr(
        provision, "apply", lambda *args: pytest.fail("unexpected apply")
    )
    assert provision.main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "READY_FOR_OPERATOR"
    assert report["plan_sha256"] == provision.digest(report["plan"])


def test_exact_account_profile():
    assert provision.ACCOUNT_LINES == (
        "g trade-rl-m2-read -",
        'u trade-rl-m2-publisher - "Trade RL M2 publisher" /nonexistent /usr/sbin/nologin',
        'u trade-rl-m2-worker - "Trade RL M2 worker" /nonexistent /usr/sbin/nologin',
        "m trade-rl-m2-publisher trade-rl-m2-read",
        "m trade-rl-m2-worker trade-rl-m2-read",
    )


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only application boundary")
@pytest.mark.parametrize("collision", [False, True])
def test_apply_revalidates_plan_before_dispatch(tmp_path, monkeypatch, collision):
    plan = fake_plan(monkeypatch, existing=collision)
    monkeypatch.setattr(provision, "PARENT", tmp_path)
    monkeypatch.setattr(provision, "_operator_runtime", lambda: None)
    monkeypatch.setattr(provision, "observe_plan", lambda: plan)
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected dispatch")
    )
    confirmation = provision.digest(plan) if collision else "0" * 64
    with pytest.raises(provision.Hold):
        provision.apply(confirmation)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only application boundary")
def test_account_creation_failure_does_not_publish_layout(tmp_path, monkeypatch):
    plan = fake_plan(monkeypatch)
    monkeypatch.setattr(provision, "PARENT", tmp_path)
    monkeypatch.setattr(provision, "_operator_runtime", lambda: None)
    monkeypatch.setattr(provision, "observe_plan", lambda: plan)
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(
        provision, "create_layout", lambda *args: pytest.fail("unexpected layout")
    )
    with pytest.raises(subprocess.CalledProcessError):
        provision.apply(provision.digest(plan))
    assert calls == [[provision.SYSUSERS, "--inline", *provision.ACCOUNT_LINES]]
    assert list(tmp_path.iterdir()) == []
