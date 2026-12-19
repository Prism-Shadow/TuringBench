"""Loopback-only UI. Never accept paths, shell commands, repository IDs or model URLs."""

from __future__ import annotations

import json
import struct
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .classify import (
    AUDIO,
    MOVIES,
    RASTER,
    file_observation,
    panel_observation,
    text_observation,
)
from .common import RELEASE
from .counts import NAMES as ORIGIN_DOMAINS

MAX_BYTES = 64 * 1024 * 1024
TEXT_FILES = {".txt", ".md", ".rst", ".csv", ".json", ".py"}


def unpack_panels(data):
    """Lengths in network byte order. Drop names and decode only images."""
    stream = memoryview(data)
    panels = []
    while len(stream) >= 4 and len(panels) < 8:
        n = struct.unpack_from("!I", stream)[0]
        if not 0 < n <= len(stream) - 4:
            raise ValueError("分镜图内容不完整")
        panels.append(bytes(stream[4 : 4 + n]))
        stream = stream[4 + n :]
    if stream or not 6 <= len(panels) <= 8:
        raise ValueError("请按顺序提供 6 到 8 张分镜图")
    return panels


def observe(data, kind, domain, page=1):
    if page < 1 or page != 1 and kind != ".pdf":
        raise ValueError("PDF 页码不正确")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("素材不能为空或超过 64 MiB")
    if domain and domain not in ORIGIN_DOMAINS:
        raise ValueError("不支持此领域")
    if kind in TEXT_FILES or kind == "text":
        if len(data) > 200000:
            raise ValueError("请先选取较短片段")
        if kind == ".py" and not domain:
            domain = "python"
        return text_observation(data.decode("utf-8-sig"), domain)
    if kind == "panels":
        if domain and domain != "storyboard":
            raise ValueError("分镜图应当使用视频分镜领域")
        return panel_observation(unpack_panels(data))
    if kind not in RASTER | MOVIES | AUDIO | {".pdf"}:
        raise ValueError("不支持这种文件类型")
    with tempfile.TemporaryDirectory(prefix="turingbench-") as temp:
        path = Path(temp) / ("input" + kind)
        path.write_bytes(data)
        return file_observation(path, domain, page)


def handler(detector, html):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        timeout = 45
        server_version = "TuringBench"
        sys_version = ""

        def log_message(self, *args):
            # No filenames, request bodies or query parameters in logs.
            return

        def send(self, status, obj=None):
            # Drain short rejected requests before closing. Unread POST data can cause a TCP
            # reset on Windows and hide the actual HTTP error from the browser.
            if status >= 400 and self.command == "POST" and not getattr(self, "body_read", False):
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if 0 < size <= 65536 and not self.headers.get("Transfer-Encoding"):
                        self.connection.settimeout(1.0)
                        self.rfile.read(size)
                except (OSError, ValueError):
                    pass
            body = (
                html if obj is None else json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
            )
            mime = "text/html" if obj is None else "application/json"
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; "
                "img-src data:; media-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def authorized(self, post=False):
            port = self.server.server_address[1]
            host = self.headers.get("Host")
            if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return False
            if post:
                return (
                    self.headers.get("Origin") == "http://" + host
                    and self.headers.get("X-Origin24") == "local"
                    and self.headers.get_content_type() == "application/octet-stream"
                )
            return True

        def do_GET(self):
            if not self.authorized():
                return self.send(403, {"error": "仅限本机访问"})
            if self.path == "/":
                return self.send(200)
            if self.path == "/api/status":
                if detector.engine == "counts":
                    from .genres import LABELS

                    return self.send(
                        200, {"engine": detector.engine, "max_bytes": MAX_BYTES, "genres": LABELS}
                    )
                return self.send(200, {"engine": detector.engine, "max_bytes": MAX_BYTES})
            return self.send(404, {"error": "未提供该页面"})

        def do_POST(self):
            if not self.authorized(True):
                return self.send(403, {"error": "请从本机页面提交"})
            url = urlsplit(self.path)
            if url.path != "/api/analyze":
                return self.send(404, {"error": "未知路径"})
            try:
                n = int(self.headers.get("Content-Length", "-1"))
                params = parse_qs(url.query, strict_parsing=True, max_num_fields=4)
                kind = params["kind"][0]
                page = int(params.get("page", [1])[0])
                prior = float(params.get("prior", [0.5])[0])
                domain = params.get("domain", ["auto"])[0]
                both = params.get("both", ["0"])
                if both not in (["0"], ["1"]) or (
                    both == ["1"] and (detector.engine != "review" or kind not in TEXT_FILES | {"text"})
                ):
                    raise ValueError
                if not 0 < prior < 1 or len(kind) > 10:
                    raise ValueError
            except (KeyError, ValueError, OverflowError):
                return self.send(400, {"error": "请核对请求参数"})
            if self.headers.get("Transfer-Encoding") or not 0 < n <= MAX_BYTES:
                return self.send(413, {"error": "请选取非空且不超过 64 MiB 的材料"})
            if not lock.acquire(blocking=False):
                return self.send(409, {"error": "正在分析另一份材料，请稍后重试"})
            try:
                data = self.rfile.read(n)
                self.body_read = True
                if len(data) != n:
                    return self.send(400, {"error": "文件传输中断"})
                sample = observe(data, kind, None if domain == "auto" else domain, page)
                from .brief import attach

                if both == ["1"]:
                    detector.prepare()
                    from .typicality import attach as compare_distances

                    result = compare_distances(detector.application.compare(sample, prior), sample[1])
                else:
                    result = detector.predict(sample, prior)
                return self.send(200, attach(result))
            except UnicodeError:
                return self.send(400, {"error": "请提供 UTF-8 编码的文字"})
            except (ValueError, RecursionError) as e:
                msg = str(e)
                return self.send(
                    400,
                    {
                        "error": msg[:180]
                        if msg and "/" not in msg and "\\" not in msg
                        else "无法读取，请检查内容与选定领域是否一致"
                    },
                )
            except ImportError:
                return self.send(500, {"error": "该类型需要额外依赖，请参照安装说明"})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except Exception as exc:
                # Keep request data, temporary paths and backtraces off the wire.
                print("Analysis failed", type(exc).__name__, flush=True)
                return self.send(422, {"error": "无法完成分析，请检查文件格式、模型和依赖"})
            finally:
                lock.release()

    return Handler


def serve(detector, port, *, open_browser=False):
    if not 0 <= port <= 65535:
        raise ValueError("无效端口")
    html = (RELEASE / "explorer.html").read_bytes()
    detector.prepare()
    with ThreadingHTTPServer(("127.0.0.1", port), handler(detector, html)) as httpd:
        url = f"http://127.0.0.1:{httpd.server_port}/"
        print(f"请在本机打开 {url}  按 Ctrl+C 结束", flush=True)
        if open_browser:
            import webbrowser

            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
