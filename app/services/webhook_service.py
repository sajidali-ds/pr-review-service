import hashlib
import hmac

from app.schemas.github import PullRequestEvent, ReviewJob

HANDLED_ACTIONS = {"opened", "synchronize", "reopened"}


def verify_signature(secret: str, body: bytes, signature_header: str | None) -> bool:
    """Check GitHub's X-Hub-Signature-256 header against our own HMAC of the raw body."""
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    expected = f"sha256={digest}"
    # compare_digest takes the same time no matter where the strings first differ.
    # Encoding to bytes also avoids a TypeError if the header contains non-ASCII text.
    return hmac.compare_digest(expected.encode(), signature_header.encode())


def should_handle(event_name: str, event: PullRequestEvent | None) -> bool:
    return event_name == "pull_request" and event is not None and event.action in HANDLED_ACTIONS


def build_job(delivery_id: str, event: PullRequestEvent) -> ReviewJob:
    return ReviewJob(
        delivery_id=delivery_id,
        repo_full_name=event.repository.full_name,
        pr_number=event.pull_request.number,
        head_sha=event.pull_request.head.sha.lower(),  # one canonical form everywhere
        installation_id=event.installation.id,
    )
