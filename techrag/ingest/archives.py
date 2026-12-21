"""Pinned, local-only inputs for the expanded corpus."""

import hashlib

import httpx

from techrag.ingest.corpus import BASE, SHA256
from techrag.storage import DB

SHARDS = {
    29: SHA256,
    30: "fc1305c1f34a8dfc6ce16da8740407e03d10abd970817730fc9cf5423f849ce9",
    28: "d2cd9c82de6843a5195a377067282757994e8891c27772d60e5d43aff329caa5",
    27: "c2a23e4b15c47ca9f3875fd336930ce924ba62c0df24a114788d821ac2fb5e6a",
    26: "f29a58d1d699df7e206c02713cf60f56250f17923fb36cf7ff0054cbc4834bdd",
    25: "848217d8c481caf712b7c616ee82b8e1c72f2b3ad69716bd0846cb1befedbf82",
}
REPOS = {
    "doka": ("doka-guide/content", "97bd932fd0009d9c5ec85d3668745939fcb8360e"),
    "javascript": ("javascript-tutorial/ru.javascript.info", "d9cd3d1327d27b6e3d174850be4e97114b355d1a"),
}
ZIP_HASHES = {
    "doka": "c7ed01fede5074b10c3d0a706cb5e80463890777bdecf680a9c9eaa3cfa8c9c0",
    "javascript": "d470242ad1feb328e46a0e679b2e586dd4143f5fc042ec9b119f6ca034d6f535",
}


def get(url, name, sha):
    path = DB.parent / name
    path.parent.mkdir(exist_ok=True, parents=True)
    src = path
    if not path.exists():
        print("Downloading", name, flush=True)
        src = path.with_suffix(".partial")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with src.open("wb") as out:
                for block in r.iter_bytes(1024 * 1024):
                    out.write(block)
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if sha and digest != sha:
        raise ValueError(f"Checksum mismatch: {src}")
    if src != path:
        src.replace(path)
    print(name, digest, flush=True)
    return path


def shard(n):
    name = f"train-{n:05}-of-00031.parquet"
    return get(f"{BASE}/{name}", name, SHARDS[n])


def repo(key):
    project, commit = REPOS[key]
    return get(f"https://codeload.github.com/{project}/zip/{commit}", key + ".zip", ZIP_HASHES.get(key))


if __name__ == "__main__":
    for key in REPOS:
        repo(key)
    for n in SHARDS:
        shard(n)
