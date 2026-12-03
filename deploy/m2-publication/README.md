# M2 publication identity provisioning (operator only)

This fixed Linux profile prepares a **new disposable acceptance area** for the
strong publication-isolation boundary in
[Controlled Experiment Loop](../../docs/architecture/controlled-experiment-loop.md)
and [#1131](https://github.com/shuntatsu/trade_rl/issues/1131).
It does not deploy a service, execute a Study, authorize research, or certify
production isolation.

| Resource | Policy |
| --- | --- |
| `trade-rl-m2-publisher` | New nonroot system account, own primary group, locked password, nologin |
| `trade-rl-m2-worker` | Different new nonroot system account, own primary group, locked password, nologin |
| `trade-rl-m2-read` | Supplementary group containing only the two accounts |
| `/var/lib/trade-rl-m2` | root-owned, reader group, 0750 |
| `/var/lib/trade-rl-m2/code` | root-owned, reader group, 2750 |
| `/var/lib/trade-rl-m2/probes` | publisher-owned, reader group, 2750 |

The worker group may read/traverse according to file modes, never write these
directories. The publisher owns the disposable probe parent. Neither account
receives sudo, capabilities, a login shell or an arbitrary command service.
The operator separately installs trusted read-only probe code/runtime.
Do not put real research data in the probe parent. Use a restrictive umask (027 or stricter) for probe children, never group-writable publication content.

## Administrator procedure

Linux and systemd-sysusers with `--inline` are required. Use a direct authorized
administrator terminal, not the development MCP. Review the exact approved
source and copy the script to an administrator-owned, protected directory;
independently compare its SHA-256 with the approved source. Never execute a
user-writable checkout as root. The interpreter, stdlib, host OS, account
database and administrator must be trusted before launching the script.
The in-process ownership checks do not establish the trust of already-running code. The fixed system binaries are checked at their resolved targets to support standard usrmerge symlinks; the operator must trust their invocation paths before launch.

Using that protected copy and trusted system Python, first obtain a read-only
plan:

```bash
python3 -I -S -B /root/m2-publication-admin/provision.py plan
```

Proceed only for READY_FOR_OPERATOR with no collisions. Review the entire
profile, quiesce concurrent privileged account/path writers, and explicitly
supply the exact plan_sha256 returned by plan:

```bash
python3 -I -S -B /root/m2-publication-admin/provision.py apply --confirm '<reviewed plan_sha256>'
python3 -I -S -B /root/m2-publication-admin/provision.py check
```

The hash binds the fixed profile and observed ancestor identities; it is not
an authentication credential. Apply rechecks under a cooperative lock.
Existing user/group/path names are rejected, including dangling symlinks.
No caller-supplied account/path/command is accepted. No adoption, recursive
chown, automatic deletion, rollback or retry is provided. Partial creation
can occur if a later operation fails; preserve it and investigate locally
rather than retrying apply. Check is read-only and reports
PROVISIONED_NOT_CERTIFIED only after the account/layout readback. It does not
inspect arbitrary contents or prove the absence of hidden NSS identities.
Existing ACLs, unsafe owners/modes, alias/group discrepancies and unexpected
account policies cause HOLD where observed.

## Acceptance after provisioning

Use the separately developed disposable two-identity probe recorded in
[#1131](https://github.com/shuntatsu/trade_rl/issues/1131#issuecomment-7353686293),
with source pins rechecked against the intended deployment. Install the probe,
interpreter/runtime and source under trusted protected ownership. The actual
publisher must not execute worker-controlled code, imports, callbacks or
credentials. Verify actual UID/GID, groups, capabilities, no-new-privileges,
ACLs, SELinux and mount boundaries; run the probe under both distinct nonroot
identities in a new workspace under probes. Require denied pre/post publication
writes, genuine publication/readback, no replacement and failure/crash controls.
Passing the disposable probe does not authorize real-data research or live
trading. Actual deployment isolation remains a separate open acceptance condition.

This profile grants no new MCP authority. An installed management endpoint
requires a separately reviewed, administrator-installed fixed-operation boundary.
