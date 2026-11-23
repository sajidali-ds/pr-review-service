# pr-review-service
Event-driven backend service that reviews GitHub pull requests: verified webhooks, idempotent job intake, a Redis/RQ worker queue with exponential-backoff retries, Postgres state tracking, and an LLM-powered review step.
