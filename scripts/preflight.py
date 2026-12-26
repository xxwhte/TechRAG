"""Read-only privacy checks. Never print identities, matching text or credentials."""

import json
import re
import subprocess
from pathlib import Path

if __package__:
    from .release import ROOT, files
else:
    from release import ROOT, files

MEDIA_SUFFIXES = {".gif", ".mp4", ".png"}

PATTERNS = {
    "private key": r"-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----",
    "token": r"(?:github_pat_|gh[pousr]_|hf_|sk-(?:proj-)?|xox[baprs]-)[\w-]{16,}|AKIA[A-Z0-9]{16}",
    "credential URL": r"://[^\s/:@]{2,40}:[^\s/@]{3,100}@",
    "email": r"(?i)\b[a-z0-9_.+-]+@[a-z0-9.-]+\.[a-z]{2,}\b",
    "home folder": r"(?i)(?:[a-z]:[\\/]+users[\\/]+|/(?:users|home)/)[^/\\\s]+",
    "secret": r"""(?i)(?:api[_-]?key|password|passwd|secret|access[_-]?token|bearer)[\s"'=:]{1,10}[\w+./=-]{8,}""",
}


def inspect(path, content):
    if path.suffix in MEDIA_SUFFIXES:
        return []
    text = content.decode("utf-8")
    flags = [label for label, pattern in PATTERNS.items() if re.search(pattern, text)]
    if path.suffix == ".ipynb" and any(c.get("outputs") for c in json.loads(text)["cells"]):
        flags.append("notebook outputs")
    return flags


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL).decode("utf-8")


def private(identity):
    return bool(re.search(r"<[^<>\s@]+@users\.noreply\.github\.com>", identity, re.I))


def main():
    allowed = set(files())
    issues = 0
    for path in sorted(allowed):
        for label in inspect(path, (ROOT / path).read_bytes()):
            print(f"Review {path} ({label})")
            issues += 1
    print(f"Release files scanned: {len(allowed)}. Text warnings: {issues}.")
    try:
        if Path(git("rev-parse", "--show-toplevel").strip()).resolve() != ROOT:
            raise ValueError("TechRAG must be the repository root")
        selected = {
            Path(p)
            for p in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
            if p
        }
        if allowed != selected:
            print("Git and release file lists differ:", len(selected ^ allowed))
            issues += 1
        # The index can differ from the current worktree. Check its contents separately.
        for filename in git("ls-files", "-z", "--cached").split("\0"):
            if filename and Path(filename) in allowed and Path(filename).suffix not in MEDIA_SUFFIXES:
                if inspect(Path(filename), git("show", ":" + filename).encode("utf-8")):
                    print("Review staged content:", filename)
                    issues += 1
        for field in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
            if not private(git("var", field)):
                print(field, "does not use GitHub noreply. Check local user.email and user.name.")
                issues += 1
        history = git("log", "--all", "--format=<%ae>%n<%ce>").splitlines()
        if any(not private(identity) for identity in history):
            print("Review commit history for exposed identities.")
            issues += 1
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("Cannot verify Git metadata. Check repository root, author and committer.")
        issues += 1
    print("Inspect media, prior revisions and author name manually before sharing.")
    return int(issues != 0)


if __name__ == "__main__":
    raise SystemExit(main())
