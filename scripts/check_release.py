"""Install the freshly built ZIP in isolation and smoke-test its demo offline."""

import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

if __package__:
    from .release import ROOT, VERSION, files
else:
    from release import ROOT, VERSION, files


def check():
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv must be on PATH")
    archive = ROOT / "dist" / f"TechRAG-v{VERSION}.zip"
    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    env.update(UV_OFFLINE="1", UV_LINK_MODE="copy", PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(archive) as source:
            expected = files()
            if source.namelist() != ["TechRAG/" + p.as_posix() for p in expected]:
                raise ValueError("Unexpected archive contents")
            for path in expected:
                if source.read("TechRAG/" + path.as_posix()) != (ROOT / path).read_bytes():
                    raise ValueError(f"Stale archive entry: {path}")
            source.extractall(folder)
        root = Path(folder) / "TechRAG"
        subprocess.run([uv, "sync", "--locked", "--offline", "--no-dev"], cwd=root, env=env, check=True)
        python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [python, "-m", "unittest", "tests.test_distribution", "tests.test_release.DemoTests"],
            cwd=root,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    check()
