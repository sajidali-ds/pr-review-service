"""Every data shape of the harness: the dataset on disk and the results of a run."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Category = Literal["bug", "security", "style"]
Severity = Literal["critical", "high", "medium", "low"]
CommentLabel = Literal["useful", "wrong", "noise"]


# ---------- dataset ----------


class Issue(BaseModel):
    """One KNOWN problem in a case. Lines are NEW-file (head) line numbers, 1-based."""

    id: str
    file: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    category: Category
    severity: Severity = "high"
    description: str = ""
    injected: bool = False  # True when made by `evals inject`
    bug_type: str | None = None  # e.g. the mutator name

    @model_validator(mode="after")
    def _range_is_ordered(self) -> "Issue":
        if self.end_line < self.start_line:
            raise ValueError(f"issue {self.id}: end_line < start_line")
        return self


class CaseLabels(BaseModel):
    """labels.json. An empty `issues` list means 'a clean PR: nothing should be reported'."""

    issues: list[Issue] = Field(default_factory=list)
    notes: str = ""


class Case(BaseModel):
    id: str
    path: Path
    diff_text: str
    repo_dir: Path | None  # the repository at the head commit; None = diff only
    labels: CaseLabels
    content_hash: str  # hash of the diff + every repo file: the reviewed change
    labels_hash: str  # hash of labels.json: changes when you fix a label

    @property
    def is_clean(self) -> bool:
        return not self.labels.issues


# ---------- results of a run ----------


class CommentRecord(BaseModel):
    fingerprint: str  # stable id of (case, file, line, text): the key of manual labels
    file: str  # as the model wrote it
    line: int  # as the model wrote it
    mapped_file: str | None = None  # where it would really be posted (None = dropped)
    mapped_line: int | None = None
    severity: Severity
    category: Category
    confidence: float
    body: str
    would_post: bool
    suppressed_reason: str | None = None  # low_confidence | duplicate | over_cap | dropped reasons

    @property
    def effective_file(self) -> str:
        return self.mapped_file or self.file

    @property
    def effective_line(self) -> int:
        return self.mapped_line if self.mapped_line is not None else self.line


class CaseResult(BaseModel):
    case_id: str
    content_hash: str
    labels_hash: str
    status: Literal["ok", "partial", "failed"]
    error: str | None = None
    retryable_failure: bool = False
    chunks: int = 0
    chunks_failed: int = 0
    cache_hits: int = 0
    live_chunks: int = 0
    tools_available: bool = True
    comments: list[CommentRecord] = Field(default_factory=list)
    llm_calls: int = 0
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_latency_ms: int = 0  # sum of API call times
    wall_ms: int = 0  # whole chunk review incl. tools (as recorded when it ran live)
    cost_usd: str | None = None  # "as if nothing was cached"; None = a model has no price
    spent_usd: str | None = None  # real spend of THIS run (cache hits cost 0)
    models: list[str] = Field(default_factory=list)  # model ids the API reported


class RunConfig(BaseModel):
    model_requested: str
    temperature: float | None
    prompt_version: str
    prompt_fingerprint: str
    review_mode: Literal["single_pass", "agent"]
    chunk_token_budget: int
    chunk_context_lines: int
    surrounding_context_lines: int
    min_confidence: float
    max_comments_per_review: int
    relocate_max_distance: int
    agent_max_steps: int
    agent_token_budget: int
    agent_timeout_seconds: float
    max_output_tokens: int
    validation_retries: int


class RunRecord(BaseModel):
    schema_version: int
    run_id: str
    experiment: str
    created_at: str
    config: RunConfig
    dataset_path: str
    dataset_hash: str
    environment: dict[str, str]
    models_reported: list[str]
    warnings: list[str] = Field(default_factory=list)
    cases: list[CaseResult]
