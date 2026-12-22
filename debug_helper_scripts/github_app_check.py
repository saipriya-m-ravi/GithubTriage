"""Live check for the GitHub App (slice 7 module 3). Reads only; posts nothing.

    uv run python debug_helper_scripts/github_app_check.py owner/sandbox-repo

Shows: the bot login, that a token for the repo can be made (and when it
expires), what that token may read, and that it can't reach another repo.
Never prints the token or the key.
"""

import argparse
import sys
import time

from githubtriage.config import settings
from githubtriage.github_app import GitHubApp, load_app_credentials
from githubtriage.github_client import GitHubClient, GitHubError


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", help="a repo the App is installed on (owner/name)")
    parser.add_argument(
        "--not-installed",
        default="pydantic/pydantic",
        help="a repo the App is NOT installed on (expect: refused)",
    )
    args = parser.parse_args()

    app = GitHubApp(load_app_credentials(settings), settings.github_api_url)
    print(f"bot login: {app.bot_login()}")

    token = app.token_for(args.repo)
    cached = app._tokens[args.repo.lower()]  # debug script: peek at the expiry
    print(
        f"token for {args.repo}: ok, expires in {(cached.expires_at - time.time()) / 60:.0f} min"
    )

    with GitHubClient(token, settings.github_api_url) as gh:
        issues = list(gh.list_issues(args.repo, state="all", max_pages=1))
        print(f"read {len(issues)} issue(s) from {args.repo} with the token")

    try:
        app.token_for(args.not_installed)
        print(f"UNEXPECTED: got a token for {args.not_installed}")
        return 1
    except GitHubError as e:
        print(f"{args.not_installed}: refused as expected ({type(e).__name__})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
