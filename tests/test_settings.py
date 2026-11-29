import pytest
from pydantic import ValidationError

from tests.harness import settings


def test_defaults_describe_a_consistent_agent_configuration():
    from app.config import Settings

    s = Settings(
        _env_file=None, github_app_id="1", github_private_key_path="k", github_webhook_secret="s"
    )
    assert (s.review_mode, s.prompt_version) == ("agent", "v2")
    assert s.agent_timeout_seconds + s.agent_finalize_timeout_seconds < s.job_timeout_seconds
    assert s.review_stale_minutes * 60 > s.job_timeout_seconds


def test_one_chunks_agent_time_must_fit_inside_the_job_timeout():
    with pytest.raises(ValidationError, match="must fit inside job_timeout_seconds"):
        settings(agent_timeout_seconds=580.0, agent_finalize_timeout_seconds=30.0)


def test_stale_window_must_outlast_the_job_timeout():
    with pytest.raises(ValidationError, match="longer than job_timeout_seconds"):
        settings(review_stale_minutes=5, job_timeout_seconds=600)


def test_review_mode_only_accepts_the_two_known_values():
    with pytest.raises(ValidationError):
        settings(review_mode="chaos")


def test_an_unknown_prompt_version_fails_at_startup_not_on_the_first_review():
    with pytest.raises(ValidationError, match="unknown prompt version 'v99'"):
        settings(prompt_version="v99")


@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_the_prompt_version_is_selectable(version):
    assert settings(prompt_version=version).prompt_version == version


def test_the_prompt_version_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("PROMPT_VERSION", "v3")
    from app.config import Settings

    s = Settings(
        _env_file=None, github_app_id="1", github_private_key_path="k", github_webhook_secret="s"
    )
    assert s.prompt_version == "v3"


def test_cost_cache_and_metrics_defaults():
    s = settings()
    assert s.response_cache_enabled and s.response_cache_ttl_seconds == 3 * 24 * 3600
    assert s.metrics_port == 9100 and s.model_prices == {}
