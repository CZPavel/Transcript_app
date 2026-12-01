from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from pathlib import Path

MAX_DIFF_CHARS = 120_000
DEFAULT_MODEL = os.environ.get("OPENAI_REVIEW_MODEL") or "gpt-5-mini"


def read_event_payload() -> dict:
    event_path = os.environ.get("GITHUB_EVENT_PATH", "")
    if not event_path:
        return {}
    return json.loads(Path(event_path).read_text(encoding="utf-8"))


def pull_request_number(event: dict) -> int | None:
    pr = event.get("pull_request") or {}
    number = pr.get("number")
    return int(number) if isinstance(number, int) else None


def git_output(*args: str) -> str:
    result = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return result.stdout


def build_diff(base_ref: str) -> str:
    subprocess.run(["git", "fetch", "origin", base_ref, "--depth", "1"], check=True)
    diff = git_output("diff", "--unified=1", f"origin/{base_ref}...HEAD")
    return diff[:MAX_DIFF_CHARS]


def post_pr_comment(body: str, *, pr_number: int) -> None:
    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    if not token or not repo or not pr_number:
        print(body)
        return

    url = f"{api}/repos/{repo}/issues/{pr_number}/comments"
    data = json.dumps({"body": body}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request) as response:
        print(f"Posted PR comment, status={response.status}")


def main() -> int:
    event = read_event_payload()
    pr_number = pull_request_number(event)
    base_ref = os.environ.get("GITHUB_BASE_REF", "main")

    if not os.environ.get("OPENAI_API_KEY"):
        body = (
            "## GPT PR Review\n\n"
            "Skipped: `OPENAI_API_KEY` is not configured for this repository.\n\n"
            "To enable automated GPT review, add the repository secret `OPENAI_API_KEY`.\n"
        )
        if pr_number:
            post_pr_comment(body, pr_number=pr_number)
        else:
            print(body)
        return 0

    diff = build_diff(base_ref)
    if not diff.strip():
        body = "## GPT PR Review\n\nNo meaningful diff found for review."
        if pr_number:
            post_pr_comment(body, pr_number=pr_number)
        else:
            print(body)
        return 0

    from openai import OpenAI

    client = OpenAI()
    prompt = f"""Review this pull request diff for:
- correctness / bugs
- maintainability
- missing tests
- documentation gaps

Be concise. Use sections: Summary, Risks, Suggested fixes, Test gaps.
If there are no major issues, say so explicitly.

Repository: {os.environ.get('GITHUB_REPOSITORY', '')}
Base ref: {base_ref}
Model: {DEFAULT_MODEL}

Diff:

{diff}
"""
    response = client.responses.create(
        model=DEFAULT_MODEL,
        input=[
            {
                "role": "system",
                "content": "You are a senior software reviewer producing actionable pull request feedback.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )
    review_text = getattr(response, "output_text", "").strip() or "No review text returned."
    body = "## GPT PR Review\n\n" + review_text
    if pr_number:
        post_pr_comment(body, pr_number=pr_number)
    else:
        print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
