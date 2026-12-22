"""The test-suite's own guards work (conftest.py). A guard that silently does
nothing is worse than none: it makes leaks look impossible."""

import httpx
import pytest


def test_real_http_requests_are_blocked():
    with pytest.raises(AssertionError, match="real HTTP request: api.github.com"):
        httpx.get("https://api.github.com/user")


def test_mock_transport_still_works():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    with httpx.Client(transport=transport) as client:
        assert client.get("https://api.github.com/user").status_code == 200


def test_real_github_app_from_env_is_never_used():
    from githubtriage.config import settings
    from githubtriage.github_identity import app_configured

    assert settings.github_app_id is None
    assert not app_configured()
