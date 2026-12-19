"""Serve one checksum-pinned challenge model on loopback only for the lifetime of a run."""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .challenge_files import FILES, HOME, MODELS, locate
from .common import uid
from .fetch import matches

CONTEXT = 2048
TEMPERATURE = 0.80
TOP_P = 0.92
TOP_K = 50
REVISION = "heldout-generation-v1"
SYSTEM = "Follow the user's task. Return only the requested answer."


def completion(model, messages, max_tokens, case):
    prompt = [{"role": "system", "content": SYSTEM}, *messages]
    return dict(
        model=model,
        messages=prompt,
        max_tokens=int(max_tokens),
        frequency_penalty=0.0,
        presence_penalty=0.0,
        repeat_penalty=1.0,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        min_p=0.0,
        stream=False,
        cache_prompt=False,
        seed=int(uid(REVISION, model, case)[:8], 16) % 2_147_483_647,
    )


def server_binary(override):
    if override:
        exe = Path(override).resolve(strict=True)
    else:
        exe = (HOME / "b13385" / "llama-server.exe").resolve(strict=True)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    version = subprocess.run(
        [str(exe), "--version"], capture_output=True, timeout=30, creationflags=flags, check=True
    )
    if b"13385" not in version.stdout + version.stderr:
        raise ValueError("Use the pinned b13385 llama-server build")
    return exe


def request(address, token, payload):
    import requests

    with requests.Session() as client:
        client.trust_env = False
        headers = {"Authorization": "Bearer " + token}
        for trial in range(3):
            try:
                rsp = client.post(
                    address + "/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=(8, 360),
                    allow_redirects=False,
                )
                if rsp.status_code == 200:
                    return rsp.json()
                if rsp.status_code in (400, 413, 422):
                    return {"status": rsp.status_code}
                if rsp.status_code not in (429, 503):
                    raise RuntimeError(f"Local inference response {rsp.status_code}")
            except (requests.ConnectionError, requests.Timeout):
                if trial == 2:
                    raise RuntimeError("Local inference unavailable") from None
            time.sleep(2)
        raise RuntimeError("Local inference failed repeatedly")


@contextmanager
def server(name, slots, cpu=False, binary=None):
    import requests

    if name not in MODELS or not 1 <= slots <= 16:
        raise ValueError("Unexpected model or parallelism")
    if not matches(locate(name), FILES[name]):
        raise ValueError("Generation checkpoint did not match pinned digest")
    exe = server_binary(binary)
    host = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
    address = f"http://{host}:{port}"
    token = secrets.token_urlsafe(32)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="origin-generation-") as tmp:
        key = Path(tmp) / "auth.txt"
        key.write_text(token + "\n", encoding="ascii")
        cmd = [
            str(exe),
            "-m",
            str(locate(name).resolve(strict=True)),
            "-a",
            name,
            "--host",
            host,
            "--port",
            str(port),
            "--api-key-file",
            str(key),
            "--offline",
            "--no-ui",
            "--no-slots",
            "--no-mmproj",
            "--no-cache-prompt",
            # Separate server-side RAM cache can still retain idle slots on b13385.
            "--cache-ram",
            "0",
            "--no-context-shift",
            "--parallel",
            str(slots),
            "--ctx-size",
            str(CONTEXT * slots),
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "--threads",
            "4",
            "--fit",
            "off",
            "--flash-attn",
            "on",
            "--reasoning",
            "off",
            "--jinja",
        ]
        cmd += ["-ngl", "0", "--device", "none"] if cpu else ["-ngl", "all"]
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("LLAMA_ARG_", "LLAMA_API_"))}
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        log = Path("work") / "challenge" / ("local-" + name + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("wb") as out:
            child = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                creationflags=flags,
                env=env,
            )
            try:
                with requests.Session() as client:
                    client.trust_env = False
                    for _ in range(360):
                        if child.poll() is not None:
                            raise RuntimeError(f"Generation backend stopped during startup. See {log}.")
                        try:
                            response = client.get(
                                address + "/health",
                                headers={"Authorization": "Bearer " + token},
                                timeout=1,
                                allow_redirects=False,
                            )
                            if response.status_code == 200 and response.json().get("status") == "ok":
                                break
                        except requests.RequestException:
                            pass
                        time.sleep(0.5)
                    else:
                        raise TimeoutError("Local inference startup timed out")

                def chat(payload):
                    if child.poll() is not None:
                        raise RuntimeError("Generation backend stopped")
                    return request(address, token, payload)

                yield chat
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=10)
