# Deployment

## Option A — Docker Compose (full stack)

```bash
cp .env.example .env          # then set POSTGRES_PASSWORD and API_KEY
docker compose up --build     # first run: bootstrap builds data + trains (~5-10 min)
```

PowerShell:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

| service | purpose | port |
|---|---|---|
| `redpanda` | Kafka-API event log | 19092 |
| `postgres` | system of record | internal |
| `redis` | shared latest state | internal |
| `mlflow` | experiment tracking UI | 5000 |
| `bootstrap` | one-shot: data + train if no champion exists | — |
| `producer` | synthetic smart-meter stream (`EVENTS_PER_SECOND`) | — |
| `worker` | stream processor (Kafka → decisions) | — |
| `api` | REST API (`/docs`) | 8000 |
| `dashboard` | Streamlit UI | 8501 |

To connect **your own meter**, stop `producer` and POST readings to `/api/v1/events`
(or produce to topic `energy.events.raw` with the `MeterEvent` schema).

## Option B — single machine, no containers (daily use)

```bash
make setup && make data && make train
EMBEDDED_PROCESSOR=1 make api        # API processes posted events in-process (no Kafka needed)
make dashboard
```

## Configuration surface

* Behaviour: `config/*.yaml` (windowing, features, models, thresholds, policy, simulator).
* Infrastructure & secrets: environment variables (`.env`, never committed).
* Swap dataset: `config.yaml → dataset.source: uci` + `make data-uci`.

## Production hardening checklist

- [ ] Secrets from a secret manager (Docker/K8s secrets, Vault, cloud KMS) — not `.env` files.
- [ ] `API_KEY` set (or replace with OAuth2/JWT at a gateway); TLS terminated at a reverse proxy.
- [ ] Rate limiting at the gateway (the in-process limiter is per instance).
- [ ] PostgreSQL backups + Alembic migrations; partition `events` by month.
- [ ] Kafka replication factor ≥ 3 and topic retention policies in multi-node clusters.
- [ ] Prometheus scraping `/metrics`; alerts on drift ALERT, PH alarms, `db_healthy=false`, quarantine rate.
- [ ] Scheduled retraining with the promotion gate; human sign-off for policy changes (`policy_version`).
