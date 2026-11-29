import hashlib
import re
import secrets
from pathlib import Path
from string import Template

from pydantic import BaseModel

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
VERSION_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")  # also keeps "../x" out


DEFAULT_FINALIZE = (
    "You cannot investigate any further ($reason). Do not call any tools. Reply NOW with ONLY "
    "the JSON array of review comments, based on what you have seen so far (or [] if there is "
    "nothing worth reporting)."
)
FINALIZE_REASONS = {
    "max_steps": "the step limit was reached",
    "token_budget": "the token budget is used up",
    "timeout": "the time limit was reached",
}


class PromptBundle(BaseModel):
    """All prompt text for one version, loaded from app/prompts/<version>/*.md."""

    version: str
    system: str
    review: str  # instructions placed BEFORE the diff (a string.Template)
    reminder: str  # placed AFTER the diff
    retry: str  # sent when the model's answer was invalid (a string.Template)
    tools: str = ""  # explains the tools and their limits (a string.Template); optional
    finalize: str = DEFAULT_FINALIZE  # sent when a limit is hit (a string.Template)

    @property
    def fingerprint(self) -> str:
        """Short hash of ALL the prompt text. A released version should never be edited (add
        a new one instead), but if someone does, the fingerprint changes: the response cache
        stops serving answers written under the old wording, and the metrics row records
        which wording produced a review."""
        parts = [self.system, self.review, self.reminder, self.retry, self.tools, self.finalize]
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:12]

    def build_user_message(
        self,
        diff_text: str,
        chunk_index: int,
        total_chunks: int,
        nonce: str | None = None,
        tools_section: str = "",
    ) -> str:
        """instructions, then the diff in random-suffix tags, then a short reminder."""
        # Random per call: a malicious diff cannot contain the closing tag because it
        # cannot know the suffix in advance.
        nonce = nonce or secrets.token_hex(4)
        instructions = Template(self.review).substitute(
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            nonce=nonce,
            tools_section=tools_section,
        )
        # The diff is concatenated, never passed through Template/format, so "$" or "{}"
        # in the code can't be interpreted as placeholders.
        return f"{instructions}\n<diff_{nonce}>\n{diff_text}\n</diff_{nonce}>\n\n{self.reminder}"

    def build_tools_section(self, max_steps: int, max_tool_calls: int) -> str:
        if not self.tools:
            return ""
        return Template(self.tools).substitute(max_steps=max_steps, max_tool_calls=max_tool_calls)

    def build_retry_message(self, problem: str) -> str:
        return Template(self.retry).substitute(problem=problem)

    def build_finalize_message(self, reason: str) -> str:
        return Template(self.finalize).substitute(reason=FINALIZE_REASONS.get(reason, reason))


def available_versions(base_dir: Path = PROMPTS_DIR) -> list[str]:
    return sorted(p.name for p in base_dir.iterdir() if p.is_dir() and (p / "system.md").is_file())


def load_prompts(version: str, base_dir: Path = PROMPTS_DIR) -> PromptBundle:
    folder = base_dir / version
    if not VERSION_NAME.match(version) or not folder.is_dir():
        raise ValueError(f"unknown prompt version: {version!r}")
    return PromptBundle(
        version=version,
        system=(folder / "system.md").read_text().strip(),
        review=(folder / "review.md").read_text().strip(),
        reminder=(folder / "reminder.md").read_text().strip(),
        retry=(folder / "retry.md").read_text().strip(),
        **_optional(folder),
    )


def _optional(folder: Path) -> dict[str, str]:
    """tools.md and finalize.md only exist from v2 on; older versions just do not use them."""
    found = {}
    for key in ("tools", "finalize"):
        path = folder / f"{key}.md"
        if path.is_file():
            found[key] = path.read_text().strip()
    return found
