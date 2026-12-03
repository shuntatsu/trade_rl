#!/usr/bin/env python3
"""Fixed M2 Linux account/layout provisioning; operator-only, never a broker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

PUBLISHER = "trade-rl-m2-publisher"
WORKER = "trade-rl-m2-worker"
READER = "trade-rl-m2-read"
USERS = (PUBLISHER, WORKER)
GROUPS = (*USERS, READER)
PARENT = Path("/var/lib")
PREFIX = "trade-rl-m2"
HOME = "/nonexistent"
SHELL = "/usr/sbin/nologin"
SYSUSERS = "/usr/bin/systemd-sysusers"
GETENT = "/usr/bin/getent"
ACCOUNT_LINES = (
    f"g {READER} -",
    f'u {PUBLISHER} - "Trade RL M2 publisher" {HOME} {SHELL}',
    f'u {WORKER} - "Trade RL M2 worker" {HOME} {SHELL}',
    f"m {PUBLISHER} {READER}",
    f"m {WORKER} {READER}",
)
# This is a disposable acceptance area, not an existing/production Study root.
LAYOUT = (("", "root", 0o750), ("code", "root", 0o2750), ("probes", PUBLISHER, 0o2750))
ENV = {"PATH": "/usr/sbin:/usr/bin", "LANG": "C", "LC_ALL": "C"}


class Hold(RuntimeError):
    """Stop without changing existing resources or automatically rolling back."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise Hold(reason)


def _no_acl(path: Path | int) -> None:
    attrs = os.listxattr(path)
    require(
        not {"system.posix_acl_access", "system.posix_acl_default"}.intersection(attrs),
        "POSIX ACL requires separate operator review",
    )


def _protected(path: Path, *, file: bool = False) -> list[list[int]]:
    require(path.is_absolute() and ".." not in path.parts, "absolute path required")
    result = []
    for item in (path, *path.parents):
        info = item.lstat()
        is_file = file and item == path
        require(
            (stat.S_ISREG(info.st_mode) if is_file else stat.S_ISDIR(info.st_mode))
            and info.st_uid == 0
            and info.st_mode & 0o022 == 0,
            f"untrusted owner, mode, or path type: {item}",
        )
        _no_acl(item)
        result.append(
            [info.st_dev, info.st_ino, info.st_uid, info.st_gid, info.st_mode]
        )
    return result


def _present(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _exists(name: str, *, group: bool) -> bool:
    import grp
    import pwd

    try:
        if group:
            grp.getgrnam(name)
        else:
            pwd.getpwnam(name)
    except KeyError:
        return False
    return True


def observe_plan() -> dict[str, object]:
    parents = _protected(PARENT)
    collisions = [f"user:{name}" for name in USERS if _exists(name, group=False)]
    collisions += [f"group:{name}" for name in GROUPS if _exists(name, group=True)]
    if _present(PARENT / PREFIX):
        collisions.append("managed-root")
    return {
        "schema": "trade_rl_m2_publication_provision_v1",
        "accounts": list(ACCOUNT_LINES),
        "layout": [
            {
                "path": str(PARENT / PREFIX / leaf),
                "owner": owner,
                "mode": mode,
                "group": READER,
            }
            for leaf, owner, mode in LAYOUT
        ],
        "parent_identity": parents,
        "collisions": collisions,
        "deployment_certified": False,
    }


def digest(plan: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def _approved(plan: dict[str, object], confirmation: str | None) -> None:
    require(
        plan["collisions"] == [],
        "existing account/group/path; do not adopt or overwrite",
    )
    require(confirmation == digest(plan), "missing or changed plan confirmation")


def _locked(name: str) -> bool:
    # Only the two fixed, new system accounts are queried; never emit shadow data.
    result = subprocess.run(
        [GETENT, "shadow", name], capture_output=True, check=False, env=ENV, timeout=10
    )
    if result.returncode != 0:
        return False
    rows = result.stdout.splitlines()
    if len(rows) != 1:
        return False
    fields = rows[0].split(b":")
    return (
        len(fields) == 9
        and fields[0] == name.encode()
        and fields[1].startswith((b"!", b"*"))
    )


def verify_accounts() -> tuple[int, int, int]:
    import grp
    import pwd

    users = {name: pwd.getpwnam(name) for name in USERS}
    groups = {name: grp.getgrnam(name) for name in GROUPS}
    reader_gid = groups[READER].gr_gid
    uids = {entry.pw_uid for entry in users.values()}
    gids = {entry.gr_gid for entry in groups.values()}
    require(len(uids) == 2 and min(uids) > 0, "UIDs not distinct nonroot")
    require(len(gids) == 3 and min(gids) > 0, "GIDs not distinct nonroot")
    require(set(groups[READER].gr_mem) == set(USERS), "reader group roster mismatch")
    for name, entry in users.items():
        require(
            entry.pw_passwd in ("x", "!", "*")
            and entry.pw_gid == groups[name].gr_gid
            and entry.pw_dir == HOME
            and entry.pw_shell == SHELL
            and set(os.getgrouplist(name, entry.pw_gid)) == {entry.pw_gid, reader_gid}
            and set(groups[name].gr_mem) <= {name}
            and _locked(name),
            f"account policy mismatch: {name}",
        )
    for entry in pwd.getpwall():
        if entry.pw_name not in USERS:
            require(
                entry.pw_uid not in uids and entry.pw_gid not in gids,
                "unexpected UID/GID alias",
            )
    for group_entry in grp.getgrall():
        if group_entry.gr_name not in GROUPS:
            require(group_entry.gr_gid not in gids, "unexpected group alias")
    return users[PUBLISHER].pw_uid, users[WORKER].pw_uid, reader_gid


def _mkdir_open(parent_fd: int, name: str) -> int:
    # No replacement, no chmod/chown of a pre-existing path.
    os.mkdir(name, mode=0o700, dir_fd=parent_fd)
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)


def _finish_dir(fd: int, *, uid: int, gid: int, mode: int) -> None:
    _no_acl(fd)
    os.fchown(fd, uid, gid)
    os.fchmod(fd, mode)
    os.fsync(fd)
    info = os.fstat(fd)
    require(
        (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) == (uid, gid, mode),
        "directory readback mismatch",
    )


def create_layout(parent_fd: int, publisher_uid: int, reader_gid: int) -> None:
    """Create a fresh fixed tree; leave restricted partial state on any failure."""
    fd = _mkdir_open(parent_fd, PREFIX)
    try:
        # The root remains 0700/root-owned until both children have been created.
        for name, owner, mode in LAYOUT[1:]:
            child = _mkdir_open(fd, name)
            try:
                _finish_dir(
                    child,
                    uid=0 if owner == "root" else publisher_uid,
                    gid=reader_gid,
                    mode=mode,
                )
            finally:
                os.close(child)
        _finish_dir(fd, uid=0, gid=reader_gid, mode=LAYOUT[0][2])
        info = os.fstat(fd)
        named = os.stat(PREFIX, dir_fd=parent_fd, follow_symlinks=False)
        require(
            (info.st_dev, info.st_ino) == (named.st_dev, named.st_ino),
            "managed root identity changed",
        )
        os.fsync(parent_fd)
    finally:
        os.close(fd)


def verify_layout(publisher_uid: int, reader_gid: int) -> None:
    _protected(PARENT)
    for name, owner, mode in LAYOUT:
        path = PARENT / PREFIX / name
        info = path.lstat()
        require(
            stat.S_ISDIR(info.st_mode)
            and (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode))
            == (0 if owner == "root" else publisher_uid, reader_gid, mode),
            f"managed directory policy mismatch: {path}",
        )
        _no_acl(path)


def _operator_runtime() -> None:
    require(os.geteuid() == 0, "administrator must run locally; no elevation provided")
    require(
        bool(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode),
        "run trusted administrator copy with python3 -I -S -B",
    )
    _protected(Path(__file__).absolute(), file=True)
    for path in (Path(sys.executable), Path(SYSUSERS), Path(GETENT), Path(SHELL)):
        _protected(path.resolve(strict=True), file=True)


def apply(confirmation: str | None) -> tuple[int, int, int]:
    import fcntl

    _operator_runtime()
    parent_fd = os.open(PARENT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # Serialize only cooperating invocations; administrator must quiesce
        # other privileged identity/path writers.
        fcntl.flock(parent_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = observe_plan()
        _approved(plan, confirmation)
        info = os.fstat(parent_fd)
        named = PARENT.lstat()
        require(
            (info.st_dev, info.st_ino) == (named.st_dev, named.st_ino),
            "parent identity changed",
        )
        subprocess.run(
            [SYSUSERS, "--inline", *ACCOUNT_LINES],
            env=ENV,
            check=True,
            capture_output=True,
            timeout=30,
        )
        publisher_uid, worker_uid, reader_gid = verify_accounts()
        create_layout(parent_fd, publisher_uid, reader_gid)
        verify_layout(publisher_uid, reader_gid)
        return publisher_uid, worker_uid, reader_gid
    finally:
        os.close(parent_fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "apply", "check"), nargs="?", default="plan"
    )
    parser.add_argument("--confirm")
    args = parser.parse_args(argv)
    if args.confirm is not None and args.action != "apply":
        parser.error("--confirm is apply-only")
    try:
        require(sys.platform == "linux", "Linux only")
        if args.action == "plan":
            plan = observe_plan()
            ready = plan["collisions"] == []
            print(
                json.dumps(
                    {
                        "status": "READY_FOR_OPERATOR" if ready else "HOLD_EXISTING",
                        "plan": plan,
                        "plan_sha256": digest(plan),
                    },
                    sort_keys=True,
                )
            )
            return 0 if ready else 1
        if args.action == "apply":
            ids = apply(args.confirm)
        else:
            _operator_runtime()
            ids = verify_accounts()
            verify_layout(ids[0], ids[2])
        print(
            json.dumps(
                {
                    "status": "PROVISIONED_NOT_CERTIFIED",
                    "publisher_uid": ids[0],
                    "worker_uid": ids[1],
                    "reader_gid": ids[2],
                    "deployment_certified": False,
                },
                sort_keys=True,
            )
        )
        return 0
    except (Hold, OSError, KeyError, subprocess.SubprocessError) as error:
        # No automatic deletion or retry, even after partial creation.
        print(
            json.dumps(
                {
                    "status": "HOLD",
                    "reason": str(error)
                    if isinstance(error, Hold)
                    else type(error).__name__,
                    "deployment_certified": False,
                    "automatic_retry": False,
                },
                sort_keys=True,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
