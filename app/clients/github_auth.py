import asyncio
import time
from collections.abc import Callable
from datetime import datetime

import httpx
import jwt

# Refresh the installation token when less than this many seconds remain.
REFRESH_MARGIN_SECONDS = 300


class GitHubAuth:
    """GitHub App auth: private key -> short-lived app JWT -> installation access token."""

    def __init__(
        self,
        app_id: str,
        private_key: str,
        http: httpx.AsyncClient,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._app_id = app_id
        self._private_key = private_key
        self._http = http
        self._clock = clock  # injectable so tests can move time forward
        self._cache: dict[int, tuple[str, float]] = {}  # installation_id -> (token, expires_at)
        self._lock = asyncio.Lock()

    def create_app_jwt(self) -> str:
        now = int(self._clock())
        payload = {
            "iat": now - 60,  # backdate 60s to tolerate clock drift vs GitHub
            "exp": now + 9 * 60,  # GitHub allows at most 10 minutes
            "iss": self._app_id,
        }
        return jwt.encode(payload, self._private_key, algorithm="RS256")

    async def get_installation_token(self, installation_id: int) -> str:
        # One lock for all installations: simple, and a token request is rare (~1 per hour).
        async with self._lock:
            cached = self._cache.get(installation_id)
            if cached and cached[1] - self._clock() > REFRESH_MARGIN_SECONDS:
                return cached[0]

            response = await self._http.post(
                f"/app/installations/{installation_id}/access_tokens",
                headers={
                    "Authorization": f"Bearer {self.create_app_jwt()}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
            )
            response.raise_for_status()
            data = response.json()
            expires_at = datetime.fromisoformat(data["expires_at"]).timestamp()
            self._cache[installation_id] = (data["token"], expires_at)
            return data["token"]
