# API architecture

Detailed write-up for `src/recsys/serving/`: request flow, performance, caching,
scalability, and the authentication/authorization design that was scoped out of the
exercise. See the [README](README.md) for setup, dataset, and approach.

## Table of contents

- [Architecture](#architecture)
- [Performance & latency](#performance--latency)
- [Caching](#caching)
- [Scalability](#scalability)
- [Versioning & monitoring](#versioning--monitoring)
- [Authentication & authorization (not implemented)](#authentication--authorization-not-implemented)

## Architecture

`client → load balancer → stateless FastAPI replicas`. Each replica loads the
serialized model artifact once at process startup (`serving/api.py` `lifespan`) and
keeps it read-only in memory — no per-request disk or database access on the hot path.
Replicas share no state with each other, so any of them can serve any request.

## Performance & latency

`GET /users/{id}/recommendations` computes the user's top-N on demand
(`model.recommend`) and both endpoints run a single in-memory dot-product per
candidate item — sub-millisecond for the catalog sizes MovieLens involves. At larger
catalog scale, an ANN index (e.g. FAISS) over the item factor matrix would keep
candidate retrieval sub-linear instead of scoring every item.

## Caching

Recommendations are cached per `(user_id, n)` key with a TTL (`serving/cache.py`,
`RECSYS_CACHE_TTL_SECONDS`) behind a minimal `get`/`set`/`get_or_set` interface — the
in-process implementation used here can be swapped for a shared cache (e.g. Redis)
without touching route code, which matters once there's more than one replica and you
want cache hits to be shared across them. For consistently low latency at higher
traffic, the next step is an offline batch job that precomputes top-N for all users on
a schedule and writes them straight into the shared cache/store, so the API serves
cache hits almost exclusively and only computes on demand for a cache miss (e.g. a user
who rated something since the last batch run). The in-process `TTLCache` used here is
thread-safe (a single lock guards reads/writes, including the compute step, so
concurrent misses on the same key only recompute once) but has no maximum size or
background eviction sweep — entries are only reclaimed lazily when their exact key is
looked up again after expiry. That's fine at MovieLens-catalog scale for a demo
service; a production deployment behind Redis would set `maxmemory` + an eviction
policy instead.

## Scalability

Because replicas are stateless and read-only with respect to the model, scaling out is
just adding more replicas behind the load balancer — no coordination needed. Model
artifacts are versioned by file path/name, so a new model can be rolled out by
deploying replicas pointed at the new artifact and cycling out the old ones
(blue/green), with no downtime and an easy rollback.

## Versioning & monitoring

Not implemented here, noted as the production next step: tag each artifact with a
version and training-data snapshot id, log prediction/recommendation requests for
offline quality monitoring, and track basic service metrics (latency, cache hit rate,
error rate) per replica.

## Authentication & authorization (not implemented)

Every endpoint (`/health`, `/users/{id}/recommendations`, `/predict`) is currently
open — no caller identity or access control. This was a deliberate scope cut for the
exercise's time budget, not an oversight: the exercise prioritized the model
deep-dive and the serving architecture above over an auth layer that's largely
boilerplate on top of FastAPI. It shouldn't ship to a real deployment as-is.

Below is a concrete proposal for what would be added. Authentication is presented
first, then authorization — matching the order a request is actually processed in:
the caller has to be authenticated (identity established) before its role can be
checked against what it's trying to do.

### Authentication

Suggested mechanism: OAuth2 bearer tokens (JWT), using FastAPI's built-in
`OAuth2PasswordBearer` support —

1. A token endpoint (e.g. `POST /auth/token`) issues a signed JWT containing the
   user's id and role after verifying credentials.
2. A `get_current_user` dependency extracts the `Authorization: Bearer <token>`
   header, verifies the JWT signature/expiry, and returns a `User(id, role)`.
3. The authorization dependencies from the section below consume `get_current_user`'s
   result to decide `403` vs. allow.

For service-to-service calls (e.g. an internal batch job hitting `/predict`), a
simpler static API-key header (checked against a small allowlist) would be enough
instead of full OAuth2 — no need for user login flows there.

### Authorization

Once a caller is authenticated, proposed roles and the permissions each one would map
to, per endpoint:

| Role        | Description                                   | `GET /health` | `GET /users/{id}/recommendations` | `POST /predict` |
|-------------|------------------------------------------------|:---:|:---:|:---:|
| `anonymous` | Unauthenticated caller                        | ✅ | ❌ | ❌ |
| `user`      | Authenticated end user                        | ✅ | own `id` only | own `user_id` only |
| `admin`     | Internal/operator account                     | ✅ | any `id` | any `user_id` |

- `user` requests would be scoped to their own `user_id`/`id` — a `user` requesting
  `GET /users/42/recommendations` while authenticated as user `7` would get `403`, not
  `42`'s data.
- `admin` exists for internal tooling/debugging (e.g. support looking up another
  user's recommendations) and would also gate any future model-management endpoints
  (trigger retraining, view metrics).
- Enforcement point: a FastAPI dependency (e.g. `require_role`/`require_self_or_admin`)
  added per route via `Depends(...)`, so the check is declarative at the route
  signature rather than duplicated in each handler body.
