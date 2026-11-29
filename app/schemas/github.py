from pydantic import BaseModel


class Ref(BaseModel):
    sha: str
    ref: str


class PullRequest(BaseModel):
    number: int
    head: Ref
    base: Ref


class Repository(BaseModel):
    full_name: str


class Installation(BaseModel):
    id: int


class PullRequestEvent(BaseModel):
    """Only the fields we need from GitHub's pull_request webhook payload.
    Pydantic ignores all the other fields by default."""

    action: str
    pull_request: PullRequest
    repository: Repository
    installation: Installation


class ReviewJob(BaseModel):
    """What the background worker needs to review one PR at one commit."""

    delivery_id: str
    repo_full_name: str
    pr_number: int
    head_sha: str
    installation_id: int


class ChangedFile(BaseModel):
    """One entry from GET /repos/{repo}/pulls/{n}/files (other fields are ignored)."""

    filename: str
    status: str
    additions: int = 0
    deletions: int = 0
    changes: int = 0
    previous_filename: str | None = None


class InlineComment(BaseModel):
    """One inline comment in a create-review request. side RIGHT = the new version of the file."""

    path: str
    line: int
    side: str = "RIGHT"
    body: str


class ReviewAuthor(BaseModel):
    type: str | None = None  # "Bot" for GitHub Apps


class PullRequestReview(BaseModel):
    """An existing review on a PR (only the fields we use)."""

    id: int
    body: str | None = None
    commit_id: str | None = None
    user: ReviewAuthor | None = None
