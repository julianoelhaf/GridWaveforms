"""Check commit identities, credit lines, and publication metadata before release."""

import argparse
import json
from pathlib import Path
import re
import subprocess

TOOL = re.compile(
    r"claude|anthropic|chatgpt|openai|copilot|codex|gemini|\bAI\b|artificial intelligence|dependabot|\[bot\]", re.I
)
CREDIT = re.compile(
    r"co-authored-by|signed-off-by|reviewed-by|approved-by|generated (?:with|by)|"
    r"authored by|credited to|contribut(?:or|ed by)|written by|🤖",
    re.I,
)


def check_text(text, where):
    for line in text.splitlines():
        if CREDIT.search(line) and TOOL.search(line):
            raise ValueError(f"{where}: automated attribution")


def check_identity(identity, where):
    if TOOL.search(identity):
        raise ValueError(f"{where}: nonhuman credit identity")


def check_event(event):
    for key in ("pull_request", "issue", "release", "review"):
        item = event.get(key, {})
        person = item.get("user") or item.get("author")
        if person:
            check_identity(person.get("login", ""), key)
            if person.get("type") == "Bot":
                raise ValueError(f"{key}: bot attribution")
        check_text(
            (item.get("title") or item.get("name") or "")
            + "\n"
            + (item.get("body") or ""),
            key,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--event", type=Path)
    parser.add_argument(
        "--message", type=Path, help="proposed squash or release message"
    )
    args = parser.parse_args()
    history = subprocess.check_output(
        [
            "git",
            "log",
            "-z",
            "--format=%H%x1f%an <%ae>%x1f%cn <%ce>%x1f%B",
            args.revision,
            "--",
        ],
        text=True,
    )
    for record in history.split("\0"):
        if record:
            sha, author, committer, body = record.split("\x1f", 3)
            check_identity(author, sha)
            check_identity(committer, sha)
            check_text(body, sha)
    if args.event:
        check_event(json.loads(args.event.read_text()))
    if args.message:
        check_text(args.message.read_text(), args.message.name)
    for filename in ("CITATION.cff", "CHANGELOG.md", "README.md", "CONTRIBUTORS.md"):
        path = Path(filename)
        if path.exists():
            check_text(path.read_text(), filename)
    # CFF credits can be written on multiple lines, without any trailer.
    import yaml

    for person in yaml.safe_load(Path("CITATION.cff").read_text()).get("authors", []):
        check_identity(" ".join(map(str, person.values())), "CITATION.cff")


if __name__ == "__main__":
    main()
