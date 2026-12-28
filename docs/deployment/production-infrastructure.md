# AeroTwin production infrastructure bootstrap

## Scope

This deployment scaffold provisions the shared infrastructure required by a
future durable inverse-job service:

- PostgreSQL 16 for durable relational job and tenant data.
- Redis 7 with append-only persistence and password authentication for queue
  transport.
- Named persistent volumes for both services.
- Loopback-only host port bindings by default.

It does **not** claim that the current API uses PostgreSQL or Redis. The
current `Database` and `InverseJobRepository` are SQLite-backed, and inverse
execution is still synchronous from the HTTP caller's perspective. Do not
point production traffic at this scaffold and assume distributed queueing is
active.

## Start the infrastructure locally

1. Copy `deploy/.env.infrastructure.example` to `deploy/.env.infrastructure`.
2. Replace both placeholder passwords with independent, randomly generated
   secrets. Do not commit the resulting file.
3. From the repository root, run:

   ```bash
   docker compose --env-file deploy/.env.infrastructure -f deploy/compose.infrastructure.yml up -d
   docker compose --env-file deploy/.env.infrastructure -f deploy/compose.infrastructure.yml ps
   ```

4. Confirm both health checks report healthy before connecting any application.
5. Back up PostgreSQL and Redis volumes and test restore procedures before
   treating either service as durable production infrastructure.

The Compose file binds service ports to 127.0.0.1. For remote production
deployment, use private networking, firewall rules, TLS, managed secrets and
managed backups; do not expose database or Redis ports publicly.

## Required application integration (not yet implemented)

Before declaring the durable queue complete, the application still needs:

- A PostgreSQL repository implementation and schema migrations.
- A Redis/RQ (or equivalent) enqueue API and independently supervised worker
  entrypoint.
- Atomic job claiming, lease expiry, heartbeat, stale-job recovery and
  idempotent state transitions.
- Bounded queue depth, per-tenant quotas, retry/backoff and cancellation.
- A transactional submission design (outbox or equivalent) so a committed job
  cannot be lost between database persistence and broker enqueue.
- API polling semantics and tenant-scoped job reads.
- Integration tests against real PostgreSQL and Redis services in CI.

Do not remove the current production data-route guard until these controls and
authentication/authorization are implemented and tested.

## Authentication and tenant authorization gate

AeroTwin currently has no configured identity provider. The production guard
returns 503 for data-bearing routes; this is intentional and must remain in
place. Before replacing it, choose and configure an OIDC issuer and audience,
validate JWT signatures/issuer/audience/expiry, define a stable tenant claim,
and enforce tenant ownership on every create/list/read operation. Add tests
for missing, malformed, expired, wrong-issuer, wrong-audience and cross-tenant
tokens. Never trust a tenant ID supplied only in a request body or query string.

No identity provider, credentials, issuer, audience or tenant-claim contract
has been provisioned by this change.

## Scientific and runtime release gates

- Keep `AEROTWIN_INVERSE_ENABLED=false` until the model/science owners approve
  initialization and boundary-condition assumptions.
- Run the real trainer with the approved collocation bundle and frozen
  validation set in the supported Python/PyTorch environment.
- Verify spawn, termination, cleanup and CUDA behavior on each target OS.
- Obtain successful backend CI on Windows and Linux.
- Record benchmark configuration, artifact hashes, metrics and owner sign-off.

## Current status

Infrastructure Compose scaffold: added.
PostgreSQL/Redis provisioned and tested: no.
Application PostgreSQL/Redis integration: no.
Durable background queue: no.
OIDC authentication and tenant authorization: no.
Scientific approval and real PyTorch validation: pending.
