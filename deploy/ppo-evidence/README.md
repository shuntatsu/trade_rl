# Dedicated PPO evidence PostgreSQL service

This is independent of `deploy/market-store`. It stores only versioned PPO
actor/native/join evidence, not market data or model ZIPs. Use one service
for multiple independent training attempts. The existing file-backed trainer
and market store remain unchanged.

## Start and initialize (Linux)

Install Docker with Compose and the locked Python runtime. Copy
`.env.example` to `.env` in this directory and set a unique random password.
Never commit credentials or a DSN. From the repository root:

```bash
docker compose -f deploy/ppo-evidence/compose.yml --env-file deploy/ppo-evidence/.env up -d
docker compose -f deploy/ppo-evidence/compose.yml --env-file deploy/ppo-evidence/.env ps
uv sync --extra train-sb3 --extra store --locked
# Set TRADE_RL_PPO_EVIDENCE_URL securely in your environment; use database
# ppo_evidence, role ppo_evidence, 127.0.0.1:55433 by default.
uv run python -c 'from trade_rl.strategies.rl.portfolio_postgres_training import initialize_postgres_ppo_evidence; initialize_postgres_ppo_evidence()'
```

This idempotent initializer checks its dedicated database and versioned schema.
No market-store URL fallback. The database has its own persistent volume and
loopback port; do not attach the market-data volume. The Python API takes the
same env/explicit URL for any study:

```python
from trade_rl.strategies.rl.portfolio_postgres_training import (
    fit_shared_portfolio_ppo_postgres,
    verify_postgres_ppo_attempt,
)

# env, transform, and config are the existing typed portfolio PPO inputs.
receipt = fit_shared_portfolio_ppo_postgres(
    env, transform=transform, output_root=attempt_root, config=config,
)
# Retain receipt independently in the caller's trusted study/run registry.
verified = verify_postgres_ppo_attempt(attempt_root, receipt=receipt)
for reference in verified.references.values():
    payload = verified.read(reference)  # exact canonical JSON bytes
```

The receipt includes the attempt ID and manifest/completion hashes; never
reconstruct a trusted receipt solely from the artifact being verified. This
is a distinct training-evidence path, **not** a legacy inference bundle.
Use the existing file-backed trainer for the existing bundle API. No automatic
migration, retry/resume, live trading, or economic authorization is added.

## Durability and operational scope

Each hot record and frontier update commits in one synchronous transaction.
The server must be a primary with `fsync`, `full_page_writes`, and
`synchronous_commit` enabled. Readback uses a repeatable-read snapshot,
exact ordered hashes and bounded control/checkpoint verification. A failed
or uncertain commit is never retried or accepted as training success.
Keep failed attempts for diagnosis. The current API is bounded to 2048
timesteps, 128 rollouts, 16384 hot records, 4 MiB per hot record,
256 MiB aggregate hot payload, 64 MiB per checkpoint and 512 MiB aggregate
controls. It assumes a trusted operator/database owner and private local
artifact root with POSIX no-follow support, not a multi-tenant security
boundary or a proven power-loss recovery guarantee.

Persist both the dedicated PostgreSQL backup and the local control/checkpoint
artifacts plus separately retained receipts. Example backup (without
credentials in the command, and with the service already running):

```bash
docker compose -f deploy/ppo-evidence/compose.yml --env-file deploy/ppo-evidence/.env exec -T postgres pg_dump -U ppo_evidence -Fc ppo_evidence > ppo-evidence.dump
```

Restore only into a separate fresh database/service, verify with the retained
receipt, and do not overwrite a running study. Ordinary `docker compose stop`
preserves data; volume deletion is not part of this runbook. New production
credentials and the actual host service setup are operator tasks. Tests use a
separate disposable service in the PPO Runtime CI lane.
