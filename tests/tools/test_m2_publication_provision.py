from __future__ import annotations

import importlib.util
import json
import os
import stat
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
            pw_passwd="x",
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

    for value in ("", "$6$synthetic-hash", "unexpected"):
        users[provision.PUBLISHER].pw_passwd = value
        with pytest.raises(provision.Hold, match="account policy"):
            provision.verify_accounts()
    users[provision.PUBLISHER].pw_passwd = "x"
    for name in provision.USERS:
        for attribute, bad_value in (
            ("pw_uid", 0),
            ("pw_gid", 0),
            ("pw_dir", "/home/unexpected"),
            ("pw_shell", "/bin/sh"),
        ):
            entry = users[name]
            original = getattr(entry, attribute)
            setattr(entry, attribute, bad_value)
            try:
                with pytest.raises(provision.Hold):
                    provision.verify_accounts()
            finally:
                setattr(entry, attribute, original)
    users[provision.WORKER].pw_uid = users[provision.PUBLISHER].pw_uid
    with pytest.raises(provision.Hold, match="UIDs not distinct"):
        provision.verify_accounts()
    users[provision.WORKER].pw_uid = 60002
    groups[provision.WORKER].gr_gid = groups[provision.PUBLISHER].gr_gid
    with pytest.raises(provision.Hold, match="GIDs not distinct"):
        provision.verify_accounts()
    groups[provision.WORKER].gr_gid = 61002
    groups[provision.PUBLISHER].gr_mem.append("unrelated")
    with pytest.raises(provision.Hold, match="account policy"):
        provision.verify_accounts()
    groups[provision.PUBLISHER].gr_mem.pop()
    monkeypatch.setattr(provision, "_locked", lambda name: False)
    with pytest.raises(provision.Hold, match="account policy"):
        provision.verify_accounts()
    monkeypatch.setattr(provision, "_locked", lambda name: True)
    users["unrelated"] = SimpleNamespace(pw_name="unrelated", pw_uid=50, pw_gid=61003)
    with pytest.raises(provision.Hold, match="UID/GID alias"):
        provision.verify_accounts()
    del users["unrelated"]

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


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only filesystem policy")
@pytest.mark.parametrize(
    "bad",
    [
        "leaf_symlink",
        "parent_symlink",
        "leaf_owner",
        "parent_owner",
        "leaf_group_write",
        "parent_other_write",
        "leaf_access_acl",
        "parent_default_acl",
    ],
)
def test_protected_ancestor_and_acl_policy(monkeypatch, bad):
    path = Path("/synthetic/protected")
    parent = path.parent
    chain = (path, *path.parents)
    values = {
        item: SimpleNamespace(
            st_mode=stat.S_IFDIR | 0o755,
            st_uid=0,
            st_gid=0,
            st_dev=1,
            st_ino=i + 1,
        )
        for i, item in enumerate(chain)
    }
    attrs = {}
    monkeypatch.setattr(Path, "lstat", lambda item: values[item])
    monkeypatch.setattr(os, "listxattr", lambda item: attrs.get(item, []))
    assert len(provision._protected(path)) == len(chain)
    target = parent if bad.startswith("parent") else path
    if bad.endswith("symlink"):
        values[target].st_mode = stat.S_IFLNK | 0o777
    elif bad.endswith("owner"):
        values[target].st_uid = 1000
    elif bad.endswith("group_write"):
        values[target].st_mode |= 0o020
    elif bad.endswith("other_write"):
        values[target].st_mode |= 0o002
    elif bad.endswith("access_acl"):
        attrs[target] = ["system.posix_acl_access"]
    else:
        attrs[target] = ["system.posix_acl_default"]
    with pytest.raises(provision.Hold):
        provision._protected(path)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only filesystem policy")
def test_finish_dir_checks_actual_mode_and_readback(tmp_path, monkeypatch):
    d = tmp_path / "fresh"
    d.mkdir(mode=0o700)
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    uid, gid = os.geteuid(), os.getegid()
    calls = []
    monkeypatch.setattr(
        os, "fchown", lambda descriptor, u, g: calls.append((descriptor, u, g))
    )
    try:
        provision._finish_dir(fd, uid=uid, gid=gid, mode=0o750)
        assert calls == [(fd, uid, gid)]
        assert stat.S_IMODE(os.fstat(fd).st_mode) == 0o750
        monkeypatch.setattr(os, "fchmod", lambda *args: None)
        with pytest.raises(provision.Hold, match="directory readback"):
            provision._finish_dir(fd, uid=uid, gid=gid, mode=0o700)
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only filesystem policy")
@pytest.mark.parametrize("bad", ["owner", "group", "mode", "symlink", "acl"])
def test_verify_layout_actual_policy(monkeypatch, bad):
    parent = Path("/synthetic")
    root = parent / provision.PREFIX
    monkeypatch.setattr(provision, "PARENT", parent)
    uid, gid = 60001, 61003
    values = {
        item: SimpleNamespace(
            st_mode=stat.S_IFDIR | 0o755, st_uid=0, st_gid=0, st_dev=1, st_ino=i + 1
        )
        for i, item in enumerate((parent, *parent.parents))
    }
    for i, (leaf, owner, mode) in enumerate(provision.LAYOUT):
        values[root / leaf] = SimpleNamespace(
            st_mode=stat.S_IFDIR | mode,
            st_uid=0 if owner == "root" else uid,
            st_gid=gid,
            st_dev=1,
            st_ino=i + 10,
        )
    attrs = {}
    monkeypatch.setattr(Path, "lstat", lambda item: values[item])
    monkeypatch.setattr(os, "listxattr", lambda item: attrs.get(item, []))
    provision.verify_layout(uid, gid)
    target = root / "probes"
    if bad == "owner":
        values[target].st_uid = 60002
    elif bad == "group":
        values[target].st_gid = 61002
    elif bad == "mode":
        values[target].st_mode |= 0o020
    elif bad == "symlink":
        values[target].st_mode = stat.S_IFLNK | 0o777
    else:
        attrs[target] = ["system.posix_acl_default"]
    with pytest.raises(provision.Hold):
        provision.verify_layout(uid, gid)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only check")
def test_check_revalidates_and_never_applies(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(provision, "_operator_runtime", lambda: calls.append("runtime"))
    monkeypatch.setattr(provision, "verify_accounts", lambda: (60001, 60002, 61003))
    monkeypatch.setattr(
        provision, "verify_layout", lambda uid, gid: calls.append((uid, gid))
    )
    monkeypatch.setattr(
        provision, "apply", lambda *args: pytest.fail("check dispatched apply")
    )
    assert provision.main(["check"]) == 0
    assert calls == ["runtime", (60001, 61003)]
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PROVISIONED_NOT_CERTIFIED"
    assert report["deployment_certified"] is False

    def fail(uid, gid):
        raise provision.Hold("layout policy mismatch")

    monkeypatch.setattr(provision, "verify_layout", fail)
    assert provision.main(["check"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "HOLD"


def test_non_linux_holds(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        provision, "observe_plan", lambda: pytest.fail("non-Linux observed host")
    )
    assert provision.main([]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["reason"] == "Linux only"
    assert report["deployment_certified"] is False


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only application lock")
def test_lock_contention_prevents_dispatch(tmp_path, monkeypatch, capsys):
    import fcntl

    monkeypatch.setattr(provision, "PARENT", tmp_path)
    monkeypatch.setattr(provision, "_operator_runtime", lambda: None)

    def locked(*args):
        raise BlockingIOError("busy")

    monkeypatch.setattr(fcntl, "flock", locked)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("dispatched while locked"),
    )
    assert provision.main(["apply", "--confirm", "0" * 64]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "HOLD"
    assert report["automatic_retry"] is False
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def trusted_runtime(monkeypatch):
    """Exercise real policy dispatch with only process/OS observations substituted."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(sys, "flags", SimpleNamespace(isolated=1, no_site=1))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    resolved = {
        Path(sys.executable): Path("/usr/bin/trusted-python"),
        Path(provision.SYSUSERS): Path("/usr/bin/trusted-sysusers"),
        Path(provision.GETENT): Path("/usr/bin/trusted-getent"),
        Path(provision.SHELL): Path("/usr/bin/trusted-nologin"),
    }
    script = Path(provision.__file__).absolute()
    calls = []
    monkeypatch.setattr(
        Path, "resolve", lambda path, *, strict: resolved[path] if strict else path
    )

    def protected(path, *, file=False):
        calls.append((path, file))
        return []

    monkeypatch.setattr(provision, "_protected", protected)
    return script, resolved, calls


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only runtime")
@pytest.mark.parametrize("missing", ["isolated", "no_site", "dont_write_bytecode"])
def test_operator_runtime_requires_each_interpreter_flag(
    monkeypatch, trusted_runtime, missing
):
    _, _, calls = trusted_runtime
    if missing == "dont_write_bytecode":
        monkeypatch.setattr(sys, missing, False)
    else:
        monkeypatch.setattr(sys.flags, missing, 0)
    with pytest.raises(provision.Hold, match="trusted administrator copy"):
        provision._operator_runtime()
    assert calls == []


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only runtime")
def test_operator_runtime_checks_script_and_all_fixed_binaries(trusted_runtime):
    script, resolved, calls = trusted_runtime
    provision._operator_runtime()
    assert calls == [(script, True), *((p, True) for p in resolved.values())]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only runtime")
@pytest.mark.parametrize(
    "rejected", ["script", "python", "sysusers", "getent", "nologin"]
)
def test_operator_runtime_propagates_each_path_failure(
    monkeypatch, trusted_runtime, rejected
):
    script, resolved, calls = trusted_runtime
    paths = [script, *resolved.values()]
    blocked = dict(
        zip(("script", "python", "sysusers", "getent", "nologin"), paths, strict=True)
    )[rejected]

    def protected(path, *, file=False):
        calls.append((path, file))
        if path == blocked:
            raise provision.Hold("untrusted executable or script")
        return []

    monkeypatch.setattr(provision, "_protected", protected)
    with pytest.raises(provision.Hold, match="untrusted executable or script"):
        provision._operator_runtime()
    assert calls == [(p, True) for p in paths[: paths.index(blocked) + 1]]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only file policy")
@pytest.mark.parametrize(
    "bad", ["directory", "symlink", "fifo", "owner", "mode", "acl"]
)
def test_protected_regular_file_policy(monkeypatch, bad):
    path = Path("/synthetic/operator.py")
    chain = (path, *path.parents)
    values = {
        item: SimpleNamespace(
            st_mode=(stat.S_IFREG | 0o644) if item == path else (stat.S_IFDIR | 0o755),
            st_uid=0,
            st_gid=0,
            st_dev=1,
            st_ino=i + 1,
        )
        for i, item in enumerate(chain)
    }
    attrs = {}
    monkeypatch.setattr(Path, "lstat", lambda item: values[item])
    monkeypatch.setattr(os, "listxattr", lambda item: attrs.get(item, []))
    assert len(provision._protected(path, file=True)) == len(chain)
    if bad == "directory":
        values[path].st_mode = stat.S_IFDIR | 0o755
    elif bad == "symlink":
        values[path].st_mode = stat.S_IFLNK | 0o777
    elif bad == "fifo":
        values[path].st_mode = stat.S_IFIFO | 0o644
    elif bad == "owner":
        values[path].st_uid = 1000
    elif bad == "mode":
        values[path].st_mode |= 0o020
    else:
        attrs[path] = ["system.posix_acl_access"]
    with pytest.raises(provision.Hold):
        provision._protected(path, file=True)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only application")
@pytest.mark.parametrize("parent_drift", [False, True])
def test_apply_full_orchestration_and_parent_identity(
    tmp_path, monkeypatch, capsys, parent_drift
):
    # Real directory open/flock/fstat. No account database or host writes.
    plan = fake_plan(monkeypatch)
    monkeypatch.setattr(provision, "PARENT", tmp_path)
    monkeypatch.setattr(provision, "_operator_runtime", lambda: None)
    monkeypatch.setattr(provision, "observe_plan", lambda: plan)
    calls = []
    actual_parent = tmp_path.lstat()
    if parent_drift:
        original_lstat = Path.lstat

        def lstat(path):
            if path == tmp_path:
                return SimpleNamespace(
                    st_dev=actual_parent.st_dev, st_ino=actual_parent.st_ino + 1
                )
            return original_lstat(path)

        monkeypatch.setattr(Path, "lstat", lstat)

    def run(args, **kwargs):
        calls.append(("sysusers", args, kwargs))
        return SimpleNamespace(returncode=0)

    def accounts():
        calls.append(("accounts",))
        return 60001, 60002, 61003

    def layout(fd, uid, gid):
        observed = os.fstat(fd)
        assert (observed.st_dev, observed.st_ino) == (
            actual_parent.st_dev,
            actual_parent.st_ino,
        )
        calls.append(("layout", uid, gid))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(provision, "verify_accounts", accounts)
    monkeypatch.setattr(provision, "create_layout", layout)
    monkeypatch.setattr(
        provision, "verify_layout", lambda uid, gid: calls.append(("verify", uid, gid))
    )
    rc = provision.main(["apply", "--confirm", provision.digest(plan)])
    report = json.loads(capsys.readouterr().out)
    assert report["deployment_certified"] is False
    if parent_drift:
        assert rc == 1
        assert report["status"] == "HOLD"
        assert report["reason"] == "parent identity changed"
        assert calls == []
    else:
        assert rc == 0
        assert report == {
            "status": "PROVISIONED_NOT_CERTIFIED",
            "publisher_uid": 60001,
            "worker_uid": 60002,
            "reader_gid": 61003,
            "deployment_certified": False,
        }
        assert calls == [
            (
                "sysusers",
                [provision.SYSUSERS, "--inline", *provision.ACCOUNT_LINES],
                {
                    "env": provision.ENV,
                    "check": True,
                    "capture_output": True,
                    "timeout": 30,
                },
            ),
            ("accounts",),
            ("layout", 60001, 61003),
            ("verify", 60001, 61003),
        ]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only filesystem operations")
@pytest.mark.parametrize("fail_child", [1, 2])
def test_partial_root_is_not_exposed_before_children_succeed(
    tmp_path, monkeypatch, fail_child
):
    calls = []
    uid = os.geteuid()
    root = tmp_path / provision.PREFIX

    def finish(fd, **kwargs):
        # Validate containment at the actual child finalization boundary.
        observed = root.lstat()
        assert observed.st_uid == uid
        assert stat.S_IMODE(observed.st_mode) & 0o077 == 0
        calls.append(kwargs)
        if len(calls) == fail_child:
            raise OSError("injected child finalization failure")
        # This fake models completed child access; setgid/chown require
        # privileges tested separately from root containment.
        os.fchmod(fd, kwargs["mode"] & 0o777)

    monkeypatch.setattr(provision, "_finish_dir", finish)
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError, match="child finalization failure"):
            provision.create_layout(fd, 60001, 61003)
        observed = root.lstat()
        assert observed.st_uid == uid
        assert stat.S_IMODE(observed.st_mode) & 0o077 == 0
        assert len(calls) == fail_child
        assert (root / "code").is_dir()
        assert (root / "probes").exists() == (fail_child == 2)
        with pytest.raises(FileExistsError):
            provision.create_layout(fd, 60001, 61003)
        assert len(calls) == fail_child
    finally:
        os.close(fd)
