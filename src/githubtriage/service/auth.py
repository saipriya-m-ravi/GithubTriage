"""Log in with GitHub, and who may approve (slice 7 module 7).

The flow (OAuth "web application flow", through our GitHub App):

    /login ──► github.com/login/oauth/authorize?client_id&redirect_uri&state
                     (the person logs in on GitHub and agrees)
           ◄── /auth/callback?code&state
    we check `state` → swap `code` for a user token (server to server, with
    the client secret) → ask GitHub "whose token is this?" → keep the LOGIN in
    the session and throw the token away.

What we keep: only the login name, in a signed cookie. Not the user's token:
we don't act as the person, ever — the App's bot posts. Nothing to steal.

Being logged in is not permission. Every look at a draft and every decision
asks GitHub, fresh, for the person's role on THAT repo (roles change; a cached
"yes" would outlive a removed maintainer). admin / maintain / write may
approve; triage / read / none may not.
"""

import hmac
import logging
import secrets
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

from githubtriage.config import settings
from githubtriage.github_client import GitHubClient
from githubtriage.github_identity import identity_for

logger = logging.getLogger(__name__)

APPROVER_ROLES = {"admin", "maintain", "write"}
SESSION_HOURS = 8


def login_configured() -> bool:
    return bool(
        settings.github_app_client_id
        and settings.github_app_client_secret
        and settings.github_app_client_secret.get_secret_value()
        and settings.session_secret
        and settings.session_secret.get_secret_value()
    )


def callback_url() -> str:
    return settings.public_url.rstrip("/") + "/auth/callback"


def current_login(request: Request) -> str | None:
    return request.session.get("login")


def csrf_token(request: Request) -> str:
    """One random token per session, put in every form. A forged form on
    another site can make the browser send our cookie, but can't read this
    token, so its POST is refused. (SameSite=Lax cookies already block most
    such posts; this is the second lock.)"""
    token = request.session.get("csrf")
    if not token:
        token = request.session["csrf"] = secrets.token_urlsafe(32)
    return token


def csrf_ok(request: Request, submitted: str | None) -> bool:
    expected = request.session.get("csrf")
    return bool(expected and submitted) and hmac.compare_digest(expected, submitted)


def role_on(repo: str, login: str) -> str:
    """The person's role on the repo, asked with our own identity (the App)."""
    who = identity_for(repo)
    with GitHubClient(who.token, settings.github_api_url) as gh:
        return gh.get_permission(repo, login)


def can_approve(repo: str, login: str) -> bool:
    return role_on(repo, login) in APPROVER_ROLES


router = APIRouter()


@router.get("/login")
def login(request: Request):
    if not login_configured():
        return RedirectResponse("/?error=login_not_configured", status_code=303)
    # `state`: a one-time random value tied to this browser's session. GitHub
    # sends it back; if it doesn't match, the callback wasn't started by this
    # person (login CSRF: an attacker logging the victim in as the attacker).
    state = secrets.token_urlsafe(32)
    request.session["oauth_state"] = state
    query = urlencode(
        {
            "client_id": settings.github_app_client_id,
            "redirect_uri": callback_url(),
            "state": state,
            "allow_signup": "false",
        }
    )
    return RedirectResponse(
        f"{settings.github_web_url}/login/oauth/authorize?{query}", status_code=303
    )


@router.get("/auth/callback")
def callback(request: Request, code: str = "", state: str = ""):
    expected = request.session.pop("oauth_state", None)
    if not (expected and state and hmac.compare_digest(expected, state)) or not code:
        logger.warning("login refused: state mismatch or no code")
        return RedirectResponse("/?error=login_failed", status_code=303)
    transport = request.app.state.github_transport  # tests: MockTransport
    try:
        with httpx.Client(transport=transport, timeout=15) as http:
            exchanged = http.post(
                f"{settings.github_web_url}/login/oauth/access_token",
                headers={"Accept": "application/json"},
                data={
                    "client_id": settings.github_app_client_id,
                    "client_secret": settings.github_app_client_secret.get_secret_value(),
                    "code": code,
                    "redirect_uri": callback_url(),
                },
            ).json()
            user_token = exchanged.get("access_token")
            if not user_token:
                # GitHub answers 200 with {"error": ...} for a bad/used code.
                logger.warning("login refused: %s", exchanged.get("error", "no token"))
                return RedirectResponse("/?error=login_failed", status_code=303)
            user = http.get(
                f"{settings.github_api_url}/user",
                headers={
                    "Authorization": f"Bearer {user_token}",
                    "Accept": "application/vnd.github+json",
                },
            ).json()
    except (httpx.HTTPError, ValueError):
        logger.warning("login failed: GitHub unreachable or odd answer")
        return RedirectResponse("/?error=login_failed", status_code=303)
    login_name = user.get("login")
    if not login_name or user.get("type") != "User":
        return RedirectResponse("/?error=login_failed", status_code=303)
    # A fresh session at login: nothing from before (an attacker-planted
    # session id or value) carries over into the logged-in one.
    request.session.clear()
    request.session["login"] = login_name
    logger.info("login: %s", login_name)
    return RedirectResponse("/", status_code=303)


@router.post("/logout")
async def logout(request: Request):
    form = await request.form()
    if csrf_ok(request, form.get("csrf")):
        request.session.clear()
    return RedirectResponse("/", status_code=303)
