"""Shared pieces for the review-pipeline tests: a scripted GitHub, a scripted LLM, a real
Postgres, and the real job runner (retry / failure policy included)."""

import json
from datetime import timedelta
from pathlib import Path

from prometheus_client import CollectorRegistry

from app.clients.github_auth import GitHubAuth
from app.clients.github_client import GitHubClient
from app.config import Settings
from app.db import repositories as repo
from app.metrics import Metrics
from app.schemas.github import ReviewJob
from app.services.prompt_loader import load_prompts
from app.services.review_service import ReviewService
from app.workers.tasks import run_attempt
from tests import sample_diffs as d
from tests.fake_github import FakeGitHub
from tests.fakes import FakeLLM

STALE = timedelta(minutes=15)
# FakeLLM answers as "fake-model-1" with 100 input + 20 output tokens per call, which at these
# prices costs exactly $0.002 per call. Not in the built-in price table, so tests opt in.
FAKE_PRICES = {"fake-model-1": {"input_per_mtok": 10, "output_per_mtok": 50}}
CALL_COST = "0.002000"
DIFF = d.MODIFIED + d.added_file("package-lock.json", 5)  # one reviewable file + one lockfile


def c(
    file="app/auth.py",
    line=13,
    severity="high",
    category="security",
    text="Password is stored in plain text",
    confidence=0.9,
) -> dict:
    return {
        "file": file,
        "line": line,
        "severity": severity,
        "category": category,
        "comment": text,
        "confidence": confidence,
    }


def reply(*comments: dict) -> str:
    return json.dumps(list(comments))


def make_job(sha="abc123", delivery="d-1") -> ReviewJob:
    return ReviewJob(
        delivery_id=delivery,
        repo_full_name="octo/repo",
        pr_number=7,
        head_sha=sha,
        installation_id=999,
    )


def settings(**overrides) -> Settings:
    """Defaults keep the older tests on the plain single-pass flow; agent tests opt in with
    review_mode="agent", surrounding_context_lines=N, prompt_version="v2"."""
    values = {
        "review_mode": "single_pass",
        "surrounding_context_lines": 0,
        "prompt_version": "v1",
        **overrides,
    }
    return Settings(
        _env_file=None,
        github_app_id="1",
        github_private_key_path=Path("unused.pem"),
        github_webhook_secret="s",
        **values,
    )


class Harness:
    """Runs reviews through run_attempt(), the same code path the RQ worker uses.

    After review(): `raised` holds the exception that would have sent the job to RQ's
    failed registry (None if the attempt returned normally), and `retries` lists the retries
    that were scheduled as (delay_seconds, review_id, job).
    """

    def __init__(
        self,
        engine,
        mock,
        http,
        rsa_keys,
        *,
        llm_replies,
        diff=DIFF,
        cfg=None,
        cache=None,
        metrics=None,
        **gh,
    ):
        self.engine = engine
        self.cfg = cfg or settings()
        self.metrics = metrics or Metrics(CollectorRegistry())  # isolated per test
        self.github = FakeGitHub(mock, diff=diff, **gh)
        self.llm = FakeLLM(llm_replies)
        client = GitHubClient(http, GitHubAuth("1", rsa_keys[0], http))
        self.service = ReviewService(
            engine,
            client,
            self.llm,
            load_prompts(self.cfg.prompt_version),
            self.cfg,
            cache=cache,
            metrics=self.metrics,
        )
        self.retries: list[tuple[float, int, ReviewJob]] = []
        self.raised: Exception | None = None

    def _schedule(self, delay: float, review_id: int, job: ReviewJob) -> str:
        self.retries.append((delay, review_id, job))
        return "rq-retry"

    async def attempt(self, review_id: int, job: ReviewJob, rq_job_id: str | None = None) -> None:
        self.raised = None
        try:
            await run_attempt(
                engine=self.engine,
                service=self.service,
                schedule_retry=self._schedule,
                settings=self.cfg,
                review_id=review_id,
                job=job,
                rq_job_id=rq_job_id,
                jitter=False,
            )
        except Exception as exc:  # what RQ would see: the job is going to the failed registry
            self.raised = exc

    async def review(self, job: ReviewJob | None = None) -> dict:
        """Claim (as the webhook does) and run one attempt."""
        job = job or make_job()
        review_id = await repo.claim_review(self.engine, job, STALE)
        assert review_id is not None
        await self.attempt(review_id, job)
        return await repo.get_review(self.engine, review_id)
