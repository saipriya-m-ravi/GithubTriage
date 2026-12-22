"""Turn deliveries saved by smee_relay.py --save into anonymised test fixtures.

    uv run python debug_helper_scripts/record_webhook_fixture.py SAVED.json [...]

Writes tests/fixtures/webhooks/<event>_<action>.json. Same rules as the API
fixtures (record_github_fixtures.py): every login becomes a placeholder (the
repo owner "maintainer1"), user objects shrink to {login, type}, e-mails are
replaced, and nothing is written if a real login survives (fail closed).
The signature header is dropped — it was made with the real webhook secret;
tests sign with their own.
"""

import json
import re
import sys
from pathlib import Path

from record_github_fixtures import EMAIL, anonymise, collect_logins

OUT_DIR = Path("tests/fixtures/webhooks")


def main(paths: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    for raw_path in paths:
        saved = json.loads(Path(raw_path).read_text(encoding="utf-8"))
        body = saved["body"]
        owner = body["repository"]["full_name"].split("/")[0]
        logins = [owner]
        collect_logins(body, logins)
        placeholders = {
            login.lower(): ("maintainer1" if i == 0 else f"user{i}")
            for i, login in enumerate(logins)
        }
        pattern = re.compile(
            r"(?<![A-Za-z0-9-])("
            + "|".join(re.escape(x) for x in sorted(logins, key=len, reverse=True))
            + r")(?![A-Za-z0-9-])",
            re.IGNORECASE,
        )

        def replace(text: str, pattern=pattern, placeholders=placeholders) -> str:
            return pattern.sub(lambda m: placeholders[m[1].lower()], text)

        fixture = {
            "headers": {
                "x-github-event": saved["headers"]["x-github-event"],
                "x-github-delivery": saved["headers"]["x-github-delivery"],
            },
            "body": anonymise(body, replace, third_party=False),
        }
        text = json.dumps(fixture, indent=2, ensure_ascii=False)
        leaked = [x for x in logins if re.search(re.escape(x), text, re.IGNORECASE)]
        if leaked or EMAIL.search(text.replace("user@example.com", "")):
            print(f"{raw_path}: refused, real data survived: {leaked}", file=sys.stderr)
            return 1
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        name = (
            f"{fixture['headers']['x-github-event']}_{body.get('action', 'none')}.json"
        )
        (OUT_DIR / name).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {OUT_DIR / name}  (logins replaced: {len(logins)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
