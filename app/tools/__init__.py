from app.config import Settings
from app.services.token_counter import TokenCounter
from app.tools.base import ToolRegistry
from app.tools.grep_repo import GrepRepoTool
from app.tools.limits import ToolBudget
from app.tools.list_tests import ListTestsTool
from app.tools.read_file import ReadFileTool
from app.tools.snapshot import RepoSnapshot


def build_toolset(
    snapshot: RepoSnapshot, settings: Settings, counter: TokenCounter
) -> ToolRegistry:
    """The three read-only tools plus one shared call budget for the whole review."""
    budget = ToolBudget(settings.tool_max_calls_per_review, settings.tool_calls_per_minute)
    return ToolRegistry(
        [ReadFileTool(snapshot), GrepRepoTool(snapshot), ListTestsTool(snapshot)], budget, counter
    )
