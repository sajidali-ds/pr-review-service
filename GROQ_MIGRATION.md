# Groq provider migration

The application now uses Groq Chat Completions exclusively through the HTTPS REST endpoint
`https://api.groq.com/openai/v1/chat/completions`, using the existing `httpx` dependency. The
Groq SDK is not required. Set `GROQ_API_KEY`; the default model is `openai/gpt-oss-120b`.

The GPT-OSS model is selected because Groq's current model catalogue lists it as available,
with function calling and a published developer price. The retired Llama 3.3 / 3.1 IDs were
replaced. Model IDs and prices can change; verify the provider catalogue before deployment.

## Local verification

- Python AST/bytecode compilation: 261 Python files passed.
- Groq transport/factory tests: 18 passed using `httpx.MockTransport`.
- POSIX Prometheus multiprocess smoke test: passed (four forked workers, aggregated counters).
- YAML parse: `render.yaml`, GitHub Actions workflow, and `docker-compose.yml` passed.
- `python scripts/check_repo.py`: no problems; README still contains 23 project-specific documentation placeholders, so `--strict` remains blocked until those are completed.
- Full repository pytest suite was not run in this offline environment because the test
  dependencies (`fakeredis`, among others) are not installed and package installation could not
  reach the package index. Run `pip install -r requirements.txt -e .[dev]` and `pytest` locally
  before merging.
- No live Groq request was sent; it requires a valid `GROQ_API_KEY`.
