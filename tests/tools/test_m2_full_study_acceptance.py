from __future__ import annotations

import errno
import importlib.util
import os
import stat
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only acceptance")

PATH = (
    Path(__file__).resolve().parents[2]
    / "deploy/m2-publication/full_study_acceptance.py"
)
SPEC = importlib.util.spec_from_file_location("m2_full_study_acceptance", PATH)
assert SPEC is not None and SPEC.loader is not None
acceptance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(acceptance)


def private_tree(tmp_path):
    root = tmp_path / "m2-full-synthetic-test"
    root.mkdir(mode=0o700)
    child = root / "sub"
    child.mkdir(mode=0o700)
    data = child / "data"
    data.write_bytes(b"fixed synthetic payload")
    data.chmod(0o600)
    return root, data


@pytest.mark.parametrize(
    "kind",
    ["symlink", "hardlink", "group-write", "executable", "already-released", "fifo"],
)
def test_release_rejects_unsafe_inventory_before_root_release(tmp_path, kind):
    root, data = private_tree(tmp_path)
    if kind == "symlink":
        (root / "linked").symlink_to(data)
    elif kind == "hardlink":
        os.link(data, root / "linked")
    elif kind == "group-write":
        data.chmod(0o660)
    elif kind == "executable":
        data.chmod(0o700)
    elif kind == "already-released":
        root.chmod(0o750)
    else:
        os.mkfifo(root / "fifo", 0o600)
    before = stat.S_IMODE(root.stat().st_mode)
    with pytest.raises(RuntimeError):
        acceptance.release_fresh(root)
    assert stat.S_IMODE(root.stat().st_mode) == before
    assert data.read_bytes() == b"fixed synthetic payload"


def test_release_keeps_bytes_and_inode_and_releases_root_last(tmp_path, monkeypatch):
    root, data = private_tree(tmp_path)
    before = acceptance.inventory(root)
    real_chmod = os.fchmod
    order = []

    def record(fd, mode):
        order.append((os.fstat(fd).st_ino, mode))
        if os.fstat(fd).st_ino != root.stat().st_ino:
            assert stat.S_IMODE(root.stat().st_mode) & 0o777 == 0o700
        real_chmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", record)
    result = acceptance.release_fresh(root)
    assert result == {
        "directories": 2,
        "files": 1,
        "bytes_unchanged": True,
        "root_released_last": True,
    }
    assert order[-1] == (root.stat().st_ino, 0o750)
    assert dict(order) == {
        root.stat().st_ino: 0o750,
        data.parent.stat().st_ino: 0o750,
        data.stat().st_ino: 0o640,
    }
    assert stat.S_IMODE(root.stat().st_mode) == 0o750
    assert stat.S_IMODE(data.parent.stat().st_mode) == 0o750
    assert stat.S_IMODE(data.stat().st_mode) == 0o640
    assert acceptance.inventory(root, phase="released") == before
    assert data.read_bytes() == b"fixed synthetic payload"


def test_pre_release_drift_never_opens_root(tmp_path, monkeypatch):
    root, data = private_tree(tmp_path)
    original = acceptance.inventory

    def drift(path, *, phase="private"):
        if phase == "ready":
            data.write_bytes(b"synthetic changed bytes")
        return original(path, phase=phase)

    monkeypatch.setattr(acceptance, "inventory", drift)
    with pytest.raises(RuntimeError, match="private pre-release inventory changed"):
        acceptance.release_fresh(root)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/m2-full-synthetic-example",
        "/var/lib/trade-rl-m2/probes/m2-full-synthetic-",
        "/var/lib/trade-rl-m2/probes/m2-full-synthetic-a b",
        "/var/lib/trade-rl-m2/probes/m2-full-synthetic-a/../m2-full-synthetic-b",
    ],
)
def test_cli_rejects_noncanonical_workspace_before_identity_or_data_io(
    path, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("identity or data IO was reached")

    monkeypatch.setattr(acceptance, "target_identity", forbidden)
    monkeypatch.setattr(acceptance, "publish", forbidden)
    monkeypatch.setattr(sys, "argv", ["acceptance", "publisher", path, "--target-host"])
    monkeypatch.setattr(os, "geteuid", lambda: 960)
    with pytest.raises(RuntimeError, match="workspace"):
        acceptance.main()


def test_worker_validates_boundary_before_artifact_read(monkeypatch):
    path = Path("/var/lib/trade-rl-m2/probes/m2-full-synthetic-test")
    monkeypatch.setattr(acceptance, "target_identity", lambda *a: {"uid": 959})

    def reject(*args, **kwargs):
        raise RuntimeError("untrusted worker tree")

    def forbidden(*args, **kwargs):
        pytest.fail("artifact read before boundary check")

    monkeypatch.setattr(acceptance, "worker_verify", reject)
    monkeypatch.setattr(acceptance, "inspect", forbidden)
    monkeypatch.setattr(os, "geteuid", lambda: 959)
    monkeypatch.setattr(
        sys, "argv", ["acceptance", "worker", str(path), "--target-host"]
    )
    with pytest.raises(RuntimeError, match="untrusted worker tree"):
        acceptance.main()


def test_inventory_limits_before_release(tmp_path):
    root, _ = private_tree(tmp_path)
    for i in range(256):
        (root / f"extra-{i}").touch(mode=0o600)
    with pytest.raises(RuntimeError, match="entry limit"):
        acceptance.release_fresh(root)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700


def test_main_never_dispatches_as_root(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "acceptance",
            "publisher",
            "/var/lib/trade-rl-m2/probes/m2-full-synthetic-test",
            "--target-host",
        ],
    )
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        acceptance,
        "target_identity",
        lambda *a: pytest.fail("identity check under root"),
    )
    monkeypatch.setattr(
        acceptance, "publish", lambda *a: pytest.fail("root publication")
    )
    with pytest.raises(RuntimeError, match="never execute as root"):
        acceptance.main()


def test_worker_rejects_symlink_root_before_inventory(tmp_path, monkeypatch):
    root, _ = private_tree(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    monkeypatch.setattr(
        acceptance,
        "inventory",
        lambda *a, **kw: pytest.fail("inventory of linked root"),
    )
    with pytest.raises(RuntimeError, match="publisher ownership"):
        acceptance.worker_verify(
            alias,
            {"publisher_uid": root.stat().st_uid, "reader_gid": root.stat().st_gid},
        )


PROBE_FILES = ("study/plan.json", "study/.mutation.lock", "dataset/arrays.npz")


def released_probe_tree(tmp_path):
    root = tmp_path / "m2-full-synthetic-worker"
    root.mkdir(mode=0o700)
    for name in PROBE_FILES:
        path = root / name
        path.parent.mkdir(mode=0o700, exist_ok=True)
        path.write_bytes(b"fixed synthetic bytes")
        path.chmod(0o600)
    acceptance.release_fresh(root)
    return root, {"publisher_uid": root.stat().st_uid, "reader_gid": root.stat().st_gid}


def emulate_worker_access(
    monkeypatch, root, *, writable=None, error=errno.EACCES, allow_open=False
):
    # Use actual published files and actual inventory. The local/CI process
    # owns this tree; inject only the distinct worker's access/open outcome.
    real_open = os.open
    access_calls = []
    probes = []
    opened = []

    def access(path, mode, *, effective_ids=False):
        assert mode == os.W_OK
        assert effective_ids is True
        access_calls.append(Path(path))
        return Path(path) == writable

    def open_probe(path, flags, *args, **kwargs):
        if flags & os.O_ACCMODE != os.O_WRONLY:
            return real_open(path, flags, *args, **kwargs)
        assert flags == os.O_WRONLY | os.O_NOFOLLOW
        assert Path(path) in {root / name for name in PROBE_FILES}
        probes.append(Path(path))
        if allow_open:
            fd = real_open(path, flags, *args, **kwargs)
            opened.append(fd)
            return fd
        raise OSError(error, "synthetic kernel write-open result")

    monkeypatch.setattr(acceptance.os, "access", access)
    monkeypatch.setattr(acceptance.os, "open", open_probe)
    return access_calls, probes, opened


@pytest.mark.parametrize("error", [errno.EACCES, errno.EPERM, errno.EROFS])
def test_worker_checks_real_released_inventory_and_exact_write_open_flags(
    tmp_path, monkeypatch, error
):
    root, identity = released_probe_tree(tmp_path)
    before = acceptance.inventory(root, phase="released")
    access_calls, probes, opened = emulate_worker_access(monkeypatch, root, error=error)
    assert acceptance.worker_verify(root, identity) == dict.fromkeys(PROBE_FILES, error)
    assert access_calls[0] == root.parent
    assert set(access_calls[1:]) == {root / name for name in before}
    assert len(access_calls) == len(before) + 1
    assert probes == [root / name for name in PROBE_FILES]
    assert opened == []
    assert acceptance.inventory(root, phase="released") == before


@pytest.mark.parametrize("entry", ["parent", "study/plan.json"])
def test_worker_rejects_effective_write_access_before_probing(
    tmp_path, monkeypatch, entry
):
    root, identity = released_probe_tree(tmp_path)
    writable = root.parent if entry == "parent" else root / entry
    _, probes, _ = emulate_worker_access(monkeypatch, root, writable=writable)
    with pytest.raises(RuntimeError, match="worker has .*write access"):
        acceptance.worker_verify(root, identity)
    assert probes == []


def test_worker_rejects_unexpected_errno_not_denial(tmp_path, monkeypatch):
    root, identity = released_probe_tree(tmp_path)
    _, probes, _ = emulate_worker_access(monkeypatch, root, error=errno.ENOENT)
    with pytest.raises(RuntimeError, match="unexpected errno"):
        acceptance.worker_verify(root, identity)
    assert probes == [root / PROBE_FILES[0]]


def test_worker_successful_write_open_is_closed_and_rejected(tmp_path, monkeypatch):
    root, identity = released_probe_tree(tmp_path)
    before = acceptance.inventory(root, phase="released")
    _, probes, opened = emulate_worker_access(monkeypatch, root, allow_open=True)
    with pytest.raises(RuntimeError, match="could open protected file for write"):
        acceptance.worker_verify(root, identity)
    assert probes == [root / PROBE_FILES[0]]
    assert len(opened) == 1
    with pytest.raises(OSError) as closed:
        os.fstat(opened[0])
    assert closed.value.errno == errno.EBADF
    assert acceptance.inventory(root, phase="released") == before


def test_real_full_study_publishes_and_reloads(tmp_path, monkeypatch):
    # The required PPO Runtime CI lane installs both extras and explicitly
    # requires this exact JUnit case to pass without skipping. Lean Core
    # intentionally does not install the optional model runtimes.
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("lightgbm")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    root = tmp_path / "m2-full-synthetic-integration"
    old_umask = os.umask(0o027)
    try:
        result = acceptance.publish(root)
        assert result["status"] == "PASS_SYNTHETIC_FULL_STUDY"
        assert result["synthetic_only"] is True
        assert result["economic_authority"] is False
        assert result["deployment_certified"] is False
        assert result["readonly_release"] == {
            "directories": 15,
            "files": 25,
            "bytes_unchanged": True,
            "root_released_last": True,
        }
        assert acceptance.inspect(root) == {
            k: v for k, v in result.items() if k != "readonly_release"
        }
        entries = acceptance.inventory(root, phase="released")
        assert len(entries) == 40
        assert all(name in entries for name in PROBE_FILES)
        # Independent filesystem roster, not only the implementation's inventory.
        expected_paths = {root, *root.rglob("*")}
        assert len(expected_paths) == 40
        assert {root / name for name in entries} == expected_paths
        for path in expected_paths:
            assert stat.S_IMODE(path.stat().st_mode) == (
                0o750 if path.is_dir() else 0o640
            )
        identity = {
            "publisher_uid": root.stat().st_uid,
            "reader_gid": root.stat().st_gid,
        }
        with monkeypatch.context() as worker:
            access_calls, probes, _ = emulate_worker_access(worker, root)
            assert acceptance.worker_verify(root, identity) == dict.fromkeys(
                PROBE_FILES, errno.EACCES
            )
            assert access_calls[0] == root.parent
            assert set(access_calls[1:]) == expected_paths
            assert len(access_calls) == len(expected_paths) + 1
            assert probes == [root / name for name in PROBE_FILES]
        assert acceptance.inventory(root, phase="released") == entries
    finally:
        os.umask(old_umask)


def fake_role_identity(monkeypatch, role, *, change=None):
    import grp
    import pwd
    from types import SimpleNamespace

    pub = SimpleNamespace(pw_name="trade-rl-m2-publisher", pw_uid=960, pw_gid=960)
    worker = SimpleNamespace(pw_name="trade-rl-m2-worker", pw_uid=959, pw_gid=959)
    reader = SimpleNamespace(gr_gid=961, gr_mem=[pub.pw_name, worker.pw_name])
    uid = 960 if role == "publisher" else 959
    groups = [uid, 961]
    flags = SimpleNamespace(isolated=1, dont_write_bytecode=True)
    fields = {
        "Uid": "\t" + " ".join([str(uid)] * 4),
        "Gid": "\t" + " ".join([str(uid)] * 4),
        "NoNewPrivs": "\t1",
        **dict.fromkeys(
            ("CapAmb", "CapBnd", "CapEff", "CapInh", "CapPrm"), "\t0000000000000000"
        ),
    }
    if change == "uid":
        fields["Uid"] = "\t0 0 0 0"
    elif change == "gid":
        fields["Gid"] = "\t0 0 0 0"
    elif change == "groups":
        groups.append(1)
    elif change in ("CapAmb", "CapBnd", "CapEff", "CapInh", "CapPrm"):
        fields[change] = "\t0000000000000001"
    elif isinstance(change, str) and change.startswith(("Uid-", "Gid-")):
        field, index = change.split("-")
        ids = [str(uid)] * 4
        ids[int(index)] = "0"
        fields[field] = "\t" + " ".join(ids)
    elif change == "missing-reader":
        groups.remove(961)
    elif change == "missing-primary":
        groups.remove(uid)
    elif change == "root-group":
        groups.append(0)
    elif change == "nnp":
        fields["NoNewPrivs"] = "\t0"
    elif change == "isolated":
        flags.isolated = 0
    elif change == "bytecode":
        flags.dont_write_bytecode = False
    elif change == "uid-alias":
        worker.pw_uid = pub.pw_uid
    elif change == "gid-alias":
        worker.pw_gid = pub.pw_gid
    elif change == "roster":
        reader.gr_mem.append("unexpected")
    elif change == "missing":
        del fields["CapAmb"]
    monkeypatch.setattr(
        pwd, "getpwnam", {pub.pw_name: pub, worker.pw_name: worker}.__getitem__
    )
    monkeypatch.setattr(grp, "getgrnam", {"trade-rl-m2-read": reader}.__getitem__)
    monkeypatch.setattr(acceptance.os, "getgroups", lambda: groups)
    monkeypatch.setattr(
        acceptance,
        "sys",
        SimpleNamespace(
            platform="linux", flags=flags, dont_write_bytecode=flags.dont_write_bytecode
        ),
    )

    def read_status(path, *args, **kwargs):
        assert path == Path("/proc/self/status")
        return "\n".join(f"{k}:{v}" for k, v in fields.items())

    def read_namespace(path):
        assert path in ("/proc/self/ns/user", "/proc/self/ns/mnt")
        return path.rsplit("/", 1)[-1] + ":[123]"

    monkeypatch.setattr(Path, "read_text", read_status)
    monkeypatch.setattr(acceptance.os, "readlink", read_namespace)
    return uid


@pytest.mark.parametrize("role", ["publisher", "worker"])
def test_role_identity_exact_proc_and_account_roster(monkeypatch, role):
    uid = fake_role_identity(monkeypatch, role)
    result = acceptance._role_identity(role)
    assert result == {
        "uid": uid,
        "gid": uid,
        "publisher_uid": 960,
        "reader_gid": 961,
        "capabilities": dict.fromkeys(
            ("CapAmb", "CapBnd", "CapEff", "CapInh", "CapPrm"), "0000000000000000"
        ),
        "no_new_privs": 1,
        "namespaces": {"user": "user:[123]", "mnt": "mnt:[123]"},
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("uid", "wrong target UID"),
        ("gid", "wrong target GID"),
        ("groups", "wrong target groups"),
        *(
            (name, "unexpected capability")
            for name in ("CapAmb", "CapBnd", "CapEff", "CapInh", "CapPrm")
        ),
        *((f"Uid-{index}", "wrong target UID") for index in range(4)),
        *((f"Gid-{index}", "wrong target GID") for index in range(4)),
        ("missing-reader", "wrong target groups"),
        ("missing-primary", "wrong target groups"),
        ("root-group", "wrong target groups"),
        ("nnp", "NoNewPrivs required"),
        ("isolated", "isolated Python required"),
        ("bytecode", "isolated Python required"),
        ("uid-alias", "distinct nonroot UIDs"),
        ("gid-alias", "distinct nonroot GIDs"),
        ("roster", "reader group roster"),
    ],
)
def test_role_identity_rejects_wrong_boundary(monkeypatch, change, message):
    fake_role_identity(monkeypatch, "worker", change=change)
    with pytest.raises(RuntimeError, match=message):
        acceptance._role_identity("worker")


def test_role_identity_missing_proc_field_fails_closed(monkeypatch):
    fake_role_identity(monkeypatch, "worker", change="missing")
    with pytest.raises(KeyError, match="CapAmb"):
        acceptance._role_identity("worker")
