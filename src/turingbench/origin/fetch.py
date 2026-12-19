"""Retrieve public input snapshots from the pinned inventory, with size and SHA-256 validation."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from .catalog import load_json, save_json, sha256
from .common import RAW, read
from .inventory import COLLECTIONS, INDEX, MODEL_NAMES

AGENT = "Origin24/1.0 (+https://github.com/Prism-Shadow/TuringBench)"


def destination(root, name):
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()) or target == root.resolve() or "\\" in name or ":" in name:
        raise ValueError("Invalid entry in inventory")
    return target


def repo_url(info):
    import requests

    if "url" in info:
        url = info["url"]
    elif info.get("study") == "poster-votes" and info["name"].startswith("layout2014/images/"):
        from .poster_archive import image_urls

        url = image_urls()[info["name"]]
    elif info["study"] == "chart" and "project" in info:
        # Resolve numeric, public repository IDs at rebuild time instead of listing student handles.
        endpoint = f"repositories/{int(info['project'])}"
        if os.getenv("TB_USE_GH") == "1":
            slug = subprocess.check_output(
                ["gh", "api", "--hostname", "github.com", endpoint, "--jq", ".full_name"],
                text=True,
                timeout=45,
                stderr=subprocess.DEVNULL,
            ).strip()
        else:
            r = requests.get(
                f"https://api.github.com/{endpoint}",
                headers={"User-Agent": AGENT},
                timeout=30,
            )
            r.raise_for_status()
            slug = r.json()["full_name"]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", slug):
            raise ValueError("Invalid public repository name")
        url = f"https://codeload.github.com/{slug}/zip/{info['revision']}"
    else:
        raise ValueError("Missing source URL")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError("Expected public HTTPS")
    return url


def matches(target, info):
    return target.is_file() and target.stat().st_size == info["size"] and sha256(target) == info["sha256"]


def acquire_parts(info, partial, block_size=32 * 1024 * 1024):
    """Use short, verifiable ranges to recover interrupted archive downloads."""
    import requests

    total = int(info["size"])
    if block_size < 1 or "byte_start" in info:
        raise ValueError("Expected a positive block size and a whole archive")
    offset = partial.stat().st_size if partial.exists() else 0
    if not 0 <= offset <= total:
        raise ValueError("Unexpected partial size")
    url = repo_url(info)
    with requests.Session() as session:
        while offset < total:
            end = min(offset + block_size, total) - 1
            headers = {"User-Agent": AGENT, "Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
            for attempt in range(6):
                try:
                    with session.get(url, headers=headers, timeout=(20, 120), stream=True) as response:
                        response.raise_for_status()
                        if (
                            urlsplit(response.url).scheme != "https"
                            or response.status_code != 206
                            or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{total}"
                        ):
                            raise ValueError("Changed archive or unsupported partial download")
                        buf = bytearray()
                        for data in response.iter_content(2**19):
                            if len(buf) + len(data) > end + 1 - offset:
                                raise ValueError("Archive slice larger than requested")
                            buf.extend(data)
                        if len(buf) == end + 1 - offset:
                            with partial.open("ab") as f:
                                f.write(buf)
                            offset = end + 1
                            break
                except requests.RequestException as exc:
                    if getattr(exc.response, "status_code", None) in (401, 403, 404, 410):
                        raise RuntimeError("Archive is unavailable") from None
                if attempt == 5:
                    raise RuntimeError(f"Incomplete archive slice for {info['name']}")
                time.sleep(2**attempt)


def acquire(root, info, verify_only=False):
    import requests

    path = destination(root, info["name"])
    if path.exists() or verify_only:
        if matches(path, info):
            return
        raise ValueError(f"Missing or changed snapshot: {info['name']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    offset = info.get("byte_start", 0)
    size = info["size"]
    last = offset + size - 1
    if info.get("byte_end", last) != last:
        raise ValueError("Bad byte range")
    for attempt in range(6):
        received = partial.stat().st_size if partial.exists() else 0
        if received == size:
            break
        if received > size:
            raise ValueError("Unexpected partial size")
        if attempt == 2 and info["name"].startswith(("revisions/", "ami/")):
            acquire_parts(info, partial, block_size=1024 * 1024)
            break
        if attempt == 2 and info["name"].startswith("lens/") and size > 64 * 1024 * 1024:
            acquire_parts(info, partial)
            break
        headers = {"User-Agent": AGENT, "Accept-Encoding": "identity"}
        if "byte_start" in info or received:
            headers["Range"] = f"bytes={offset + received}-{last}"
        try:
            url = repo_url(info)
            with requests.get(url, headers=headers, timeout=(20, 120), stream=True) as r:
                r.raise_for_status()
                if urlsplit(r.url).scheme != "https":
                    raise ValueError("Insecure redirect")
                if r.status_code == 206:
                    if not r.headers.get("Content-Range", "").startswith(
                        f"bytes {offset + received}-{last}/"
                    ):
                        raise ValueError("Unexpected content range")
                elif "byte_start" in info:
                    raise ValueError("Server did not provide the required archive range")
                else:
                    received = 0
                with partial.open("ab" if received else "wb") as f:
                    # BSDS500 serves a .tgz with Content-Encoding: x-gzip even for identity.
                    # Its digest and byte ranges refer to the compressed representation.
                    chunks = (
                        r.raw.stream(2**19, decode_content=False)
                        if info.get("wire_bytes")
                        else r.iter_content(2**19)
                    )
                    for block in chunks:
                        received += len(block)
                        if received > size:
                            raise ValueError("Source changed or returned an unexpected size")
                        f.write(block)
            if received == size:
                break
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if status in (401, 403, 404, 410) or attempt == 5:
                raise RuntimeError(f"Cannot retrieve {info['name']} (HTTP {status})") from None
        time.sleep(2**attempt)
    if not matches(partial, info):
        raise ValueError(f"SHA-256 mismatch for {info['name']}; refusing to replace the study sample")
    partial.replace(path)


def download_record(item):
    root, info, verify = item
    try:
        acquire(root, info, verify)
        if root == RAW and not verify:
            meta = destination(Path("origin"), info["name"] + ".json")
            if not meta.exists():
                save_json(meta, info)
        return None
    except Exception as error:
        return f"{info['name']}: {error}"


def main(args):
    jobs = []
    models = []
    studies = list(COLLECTIONS) if args.all_data else (args.study or [])
    if studies:
        for record in read(INDEX / "files.jsonl.gz"):
            if record["study"] in studies:
                jobs.append((RAW, record, args.verify))
    for alias in args.model or []:
        info = load_json(INDEX / "models.json")[alias]
        root = Path("models") / info["id"].split("/")[-1]
        for entry in info["files"]:
            url = f"https://huggingface.co/{info['id']}/resolve/{info['sha']}/{entry['name']}"
            jobs.append((root, dict(**entry, url=url), args.verify))
        models.append((root, {k: info[k] for k in ("id", "sha")}))
    print(len(jobs), "files", round(sum(r["size"] for _, r, _ in jobs) / 1e9, 2), "GB", flush=True)
    if args.list_only:
        return
    if not args.verify and "poster-votes" in studies:
        # Image paths in the original pages contain crowd-worker IDs. Resolve them locally only
        # after verifying all HTML/PDF hashes. Images in the inventory have only row positions.
        for item in jobs:
            name = item[1]["name"]
            if name.startswith("layout2014/") and not name.startswith("layout2014/images/"):
                error = download_record(item)
                if error:
                    raise RuntimeError(error)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, error in enumerate(pool.map(download_record, jobs), 1):
            if error:
                print(error, flush=True)
                failures.append(error)
            if i % 50 == 0:
                print(i, len(jobs), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} unresolved inputs. No changed source was silently substituted.")
    if not args.verify:
        for root, meta in models:
            if not (root / "meta.json").exists():
                save_json(root / "meta.json", meta)
    print("Validated", len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", nargs="+", choices=sorted(COLLECTIONS))
    p.add_argument("--all-data", action="store_true")
    p.add_argument("--model", nargs="+", choices=sorted(MODEL_NAMES))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--list-only", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if not a.study and not a.model and not a.all_data:
        p.error("Select one or more --study, --all-data or --model")
    main(a)
