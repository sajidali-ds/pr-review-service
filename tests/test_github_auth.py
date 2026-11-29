from datetime import datetime

import httpx
import jwt
import pytest
import respx

from app.clients.github_auth import GitHubAuth

API = "https://api.github.com"
INSTALL_URL = f"{API}/app/installations/999/access_tokens"
T0 = datetime.fromisoformat("2030-01-01T00:00:00Z").timestamp()


class FakeClock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return FakeClock(T0)


@pytest.fixture
async def auth(rsa_keys, clock):
    async with httpx.AsyncClient(base_url=API) as http:
        yield GitHubAuth("12345", rsa_keys[0], http, clock=clock)


def token_response(token: str, expires_at: str = "2030-01-01T01:00:00Z") -> httpx.Response:
    return httpx.Response(201, json={"token": token, "expires_at": expires_at})


def test_app_jwt_is_rs256_with_expected_claims(rsa_keys, auth):
    token = auth.create_app_jwt()
    assert jwt.get_unverified_header(token)["alg"] == "RS256"
    claims = jwt.decode(
        token,
        rsa_keys[1],
        algorithms=["RS256"],
        options={"verify_exp": False, "verify_iat": False},
    )
    assert claims["iss"] == "12345"
    assert claims["exp"] - claims["iat"] <= 10 * 60  # GitHub's hard limit


@respx.mock
async def test_installation_token_is_cached(auth):
    route = respx.post(INSTALL_URL).mock(return_value=token_response("tok-1"))
    assert await auth.get_installation_token(999) == "tok-1"
    assert await auth.get_installation_token(999) == "tok-1"
    assert route.call_count == 1


@respx.mock
async def test_installation_token_is_refreshed_near_expiry(auth, clock):
    route = respx.post(INSTALL_URL).mock(
        side_effect=[token_response("tok-1"), token_response("tok-2", "2030-01-01T02:00:00Z")]
    )
    assert await auth.get_installation_token(999) == "tok-1"
    clock.now = T0 + 3600 - 60  # 1 minute left, inside the 5-minute refresh margin
    assert await auth.get_installation_token(999) == "tok-2"
    assert route.call_count == 2


@respx.mock
async def test_each_installation_has_its_own_cache_entry(auth):
    respx.post(INSTALL_URL).mock(return_value=token_response("tok-999"))
    respx.post(f"{API}/app/installations/1000/access_tokens").mock(
        return_value=token_response("tok-1000")
    )
    assert await auth.get_installation_token(999) == "tok-999"
    assert await auth.get_installation_token(1000) == "tok-1000"


@respx.mock
async def test_request_uses_app_jwt_as_bearer(auth):
    route = respx.post(INSTALL_URL).mock(return_value=token_response("tok-1"))
    await auth.get_installation_token(999)
    assert route.calls.last.request.headers["authorization"].startswith("Bearer ey")


@respx.mock
async def test_github_error_is_raised_not_cached(auth):
    route = respx.post(INSTALL_URL).mock(side_effect=[httpx.Response(401), token_response("tok-1")])
    with pytest.raises(httpx.HTTPStatusError):
        await auth.get_installation_token(999)
    assert await auth.get_installation_token(999) == "tok-1"
    assert route.call_count == 2
