"""Build a source ZIP from an explicit allowlist, including the saved reports."""

import argparse
import re
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
PATTERNS = [
    "README.md",
    ".gitignore",
    ".gitattributes",
    ".python-version",
    "Start.cmd",
    "pyproject.toml",
    "uv.lock",
    ".github/workflows/*.yml",
    "techrag/**/*.py",
    "techrag/search/ranker.json",
    "techrag/web/index.html",
    "techrag/web/static/*.js",
    "techrag/web/static/*.css",
    "tests/*.py",
    "experiments/*.py",
    "scripts/*.py",
    "benchmarks/*.json",
    "docs/*.md",
    "docs/*.html",
    "docs/avito.json",
    "docs/reports/*.json",
    "docs/media/Демо.mp4",
    "docs/media/python-search.gif",
    "docs/media/python-search.mp4",
    "docs/media/preview.png",
    "docs/media/guide-search.png",
]


def files():
    selected = set()
    for pattern in PATTERNS:
        paths = list(ROOT.glob(pattern))
        if not paths:
            raise ValueError(f"No files for {pattern}")
        for path in paths:
            rel = path.relative_to(ROOT)
            if path.resolve() != ROOT / rel or path.is_symlink() or not path.is_file():
                raise ValueError(f"Unexpected path: {rel}")
            if ".tmp." in rel.name or path.stat().st_size > 20 * 1024**2:
                raise ValueError(f"Unexpected artifact: {rel}")
            selected.add(rel)
    for path in selected:
        if path.suffix != ".md":
            continue
        for ref in re.findall(r"\]\(([^)#]+)", (ROOT / path).read_text(encoding="utf-8")):
            if not ref.startswith(("https://", "http://")):
                resolved = (ROOT / path.parent / ref).resolve().relative_to(ROOT)
                if (ROOT / resolved).is_dir() and any(resolved in item.parents for item in selected):
                    continue
                if resolved not in selected:
                    raise ValueError(f"Broken link from {path}: {ref}")
    return sorted(selected)


def build(dest):
    paths = files()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            entry = zipfile.ZipInfo("TechRAG/" + path.as_posix())
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (ROOT / path).read_bytes())
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid archive")
    print(dest, len(paths), "files")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "dist" / f"TechRAG-v{VERSION}.zip")
    build(cli.parse_args().out)
