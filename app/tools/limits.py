import time
from collections import deque
from collections.abc import Callable


class ToolBudget:

    def __init__(
        self,
        max_total_calls: int,
        max_calls_per_window: int,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_total = max_total_calls
        self._max_window = max_calls_per_window
        self._window = window_seconds
        self._clock = clock
        self._recent: deque[float] = deque()
        self.used = 0

    def take(self) -> str | None:
        """Try to spend one call. None = granted; otherwise the refusal message."""
        if self.used >= self._max_total:
            return (
                f"tool call limit reached ({self._max_total} per review). "
                "Do not call more tools: give your final answer with what you know."
            )
        now = self._clock()
        while self._recent and now - self._recent[0] >= self._window:
            self._recent.popleft()
        if len(self._recent) >= self._max_window:
            wait = self._window - (now - self._recent[0])
            return (
                f"rate limit: at most {self._max_window} tool calls per "
                f"{self._window:.0f} seconds. Try again in about {wait:.0f}s, or answer now."
            )
        self._recent.append(now)
        self.used += 1
        return None
