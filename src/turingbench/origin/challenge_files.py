"""Acquire exact optional stress-test models outside the repository. No download is executed."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .catalog import RELEASE, load_json
from .fetch import acquire, destination, matches

HOME = Path("models") / "challenge"
FILES = load_json(RELEASE / "sources/challenge.json")
MODELS = ("glm9", "ministral14", "qwen9")


def locate(name):
    return HOME / FILES[name]["name"]


def runtime():
    """Unpack only the fixed version's server and libraries, with checks on existing files."""
    import shutil
    import zipfile
    from hashlib import sha256

    from .catalog import sha256 as digest

    folder = HOME / "b13385"
    folder.mkdir(parents=True, exist_ok=True)
    for part in ("windows-server", "windows-cudart"):
        src = locate(part)
        if not matches(src, FILES[part]):
            raise ValueError("Runtime archive failed checksum")
        with zipfile.ZipFile(src) as z:
            for item in z.infolist():
                name = item.filename
                if name != "llama-server.exe" and not name.endswith(".dll"):
                    continue
                if Path(name).name != name or "/" in name:
                    raise ValueError("Unexpected layout")
                target = destination(folder, name)
                with z.open(item) as f:
                    if target.exists():
                        if sha256(f.read()).hexdigest() != digest(target):
                            raise ValueError("Different runtime exists")
                        continue
                    with target.open("xb") as stream:
                        shutil.copyfileobj(f, stream)
    return folder / "llama-server.exe"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--unpack-windows-runtime", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    names = a.names or (["windows-server", "windows-cudart"] if a.unpack_windows_runtime else list(MODELS))
    if any(n not in FILES for n in names) or len(set(names)) != len(names):
        p.error("Choose unique keys from sources/challenge.json")

    def one(k):
        print("checking", k, FILES[k]["size"], flush=True)
        acquire(HOME, FILES[k], a.verify)
        print("verified", k, flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, names))
    if a.unpack_windows_runtime:
        print(runtime())
