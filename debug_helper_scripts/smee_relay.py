"""Local webhook relay (slice 7 module 5): smee.io channel → our local /webhook.

GitHub can't reach 127.0.0.1, so the App sends deliveries to a public smee.io
channel; this script listens to that channel and forwards each delivery here.
(GitHub's own relay is a Node tool; this is the same idea in Python.)

    SMEE_URL=https://smee.io/<your-channel>   in .env (keep it private: anyone
                                             with the URL can read deliveries)
    uv run python debug_helper_scripts/smee_relay.py [--save DIR]

The catch: smee hands over the delivery as PARSED JSON, not GitHub's original
bytes, and the signature covers the original bytes. So the relay re-encodes
the way GitHub does (compact, non-ASCII kept) and checks — with the webhook
secret, never printed — whether its bytes still match GitHub's signature. It
forwards GitHub's own signature header, so our server does the real check.

--save writes each delivery (headers we use + body) to DIR, for test fixtures.
"""

import argparse
import hashlib
import hmac
import json
import sys
from pathlib import Path

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from githubtriage.config import settings

FORWARD_HEADERS = ("x-github-event", "x-github-delivery", "x-hub-signature-256")


class RelaySettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    smee_url: str


def encode_like_github(body: dict) -> bytes:
    return json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def events(channel: str):
    """Server-sent events from the smee channel: one dict per delivery."""
    with httpx.stream(
        "GET", channel, headers={"Accept": "text/event-stream"}, timeout=None
    ) as response:
        response.raise_for_status()
        data = []
        for line in response.iter_lines():
            if line.startswith("data:"):
                data.append(line[5:].strip())
            elif line == "" and data:
                event = json.loads("".join(data))
                data = []
                if isinstance(event, dict) and "body" in event:
                    yield event


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="http://127.0.0.1:8000/webhook")
    parser.add_argument("--save", type=Path, help="directory for raw deliveries")
    args = parser.parse_args()

    channel = RelaySettings().smee_url
    secret = (
        settings.github_webhook_secret.get_secret_value().encode()
        if settings.github_webhook_secret
        else b""
    )
    print("relay: listening (channel from SMEE_URL) ->", args.target, flush=True)
    for event in events(channel):
        headers = {h: str(event.get(h, "")) for h in FORWARD_HEADERS}
        body = encode_like_github(event["body"])
        if secret:
            ours = "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()
            same = hmac.compare_digest(ours, headers["x-hub-signature-256"])
            check = "bytes match GitHub's signature" if same else "BYTES DIFFER"
        else:
            check = "no secret to check with"
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            path = args.save / f"{headers['x-github-delivery'] or 'delivery'}.json"
            path.write_text(
                json.dumps({"headers": headers, "body": event["body"]}, indent=2),
                encoding="utf-8",
            )
        r = httpx.post(
            args.target,
            content=body,
            headers={**headers, "content-type": "application/json"},
            timeout=15,
        )
        print(
            f"relay: {headers['x-github-event']} {headers['x-github-delivery']}"
            f" ({check}) -> {r.status_code} {r.text}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
