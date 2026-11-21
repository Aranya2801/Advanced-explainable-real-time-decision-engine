# Security Policy

## Supported versions
The latest `main` branch / release receives security fixes.

## Reporting a vulnerability
Please **do not open a public issue**. Use GitHub's private *Report a vulnerability* (Security → Advisories) on this
repository, or contact the maintainer privately. Include affected component, reproduction steps and impact. You will
receive an acknowledgement within 7 days.

## Security design
* **No secrets in the repository.** Configuration secrets come from environment variables; `.env` is git-ignored and
  `.env.example` contains placeholders only. CI runs gitleaks, Bandit and pip-audit.
* **API authentication:** set `API_KEY` to require `X-API-Key` on inference and ingestion endpoints (use a gateway with
  OAuth2/OIDC + TLS for internet exposure).
* **Input validation:** Pydantic models (`extra="forbid"`), batch size limits, data contracts with quarantine.
* **Rate limiting:** per-client token bucket (use gateway-level limiting when horizontally scaled).
* **Least privilege:** containers run as a non-root user; Postgres password is required (no default).
* **Model artefacts** are loaded with joblib — only load bundles produced by your own training pipeline.
* **Privacy:** smart-meter data is personal data; see `docs/responsible_ai.md` for minimisation and retention guidance.

## Secret-management guidance
Local: `.env` (never committed). Docker: Compose/Swarm secrets. Kubernetes: Secrets + external secret operator. Cloud:
AWS Secrets Manager / GCP Secret Manager / Azure Key Vault. Rotate `API_KEY` and DB credentials periodically.
