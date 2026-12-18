"""Read a local study workspace. This optional service is separate from the public detector."""

from __future__ import annotations

import argparse
import json
import secrets
import threading
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path

from . import local, materials, pair_index
from .counts import NAMES


def render(info):
    root = Path(__file__).with_name("view")
    template = (root / "library.html").read_text(encoding="utf-8")
    serial = json.dumps(info, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return (
        template.replace("/*__STYLE__*/", (root / "library.css").read_text(encoding="utf-8"))
        .replace("/*__APP__*/", (root / "library.js").read_text(encoding="utf-8"))
        .replace("/*__INFO__*/", serial)
    ).encode("utf-8")


def session_handler(html, key):
    lock = threading.Lock()

    class Library(local.handler(None, html)):
        def do_GET(self):
            if self.path != "/" or not self.authorized():
                return self.send(404, {"error": "页面不可用"})
            self.send(200)

        def do_POST(self):
            supplied = self.headers.get("X-Reader", "")
            if (
                self.path != "/pair"
                or not self.authorized(True)
                or not supplied.isascii()
                or not secrets.compare_digest(key, supplied)
            ):
                return self.send(403, {"error": "请通过本次启动时给出的本机地址访问"})
            try:
                n = int(self.headers["Content-Length"])
                if not 0 < n <= 512 or self.headers.get("Transfer-Encoding"):
                    raise ValueError
                data = self.rfile.read(n)
                self.body_read = True
                q = json.loads(data.decode("utf8"))
                if (
                    not isinstance(q, dict)
                    or not q
                    or not q.keys() <= {"domain", "split", "number", "case", "setting"}
                ):
                    raise ValueError
                if q.get("domain") not in NAMES:
                    raise ValueError
            except (TypeError, ValueError, KeyError, RecursionError):
                return self.send(400, {"error": "请检查领域和序号"})
            if not lock.acquire(blocking=False):
                return self.send(429, {"error": "正在读取另一份材料，请稍后重试"})
            try:
                with closing(pair_index.connect()) as db:
                    response = materials.pair(db, **q)
                self.send(200, response)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except Exception as e:
                # Never expose paths, media keys, text, or private parsing errors to the client or log.
                print("Pair read failed", type(e).__name__, flush=True)
                self.send(422, {"error": "读取失败。请检查所在领域和编号，确认原件、索引与版本一致。"})
            finally:
                lock.release()

    return Library


def serve(browser):
    with closing(pair_index.connect()) as db:
        page = render(materials.metadata(db))
    key = secrets.token_urlsafe(32)
    with ThreadingHTTPServer(("127.0.0.1", 0), session_handler(page, key)) as httpd:
        url = f"http://127.0.0.1:{httpd.server_port}/#{key}"
        print("本机样本库含未公开的材料。仅供本机查阅，请勿分享地址或转发作品。", flush=True)
        print(url, flush=True)
        if browser:
            import webbrowser

            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "verify", "serve"))
    p.add_argument("--workspace", type=Path, default=Path.cwd(), help="Completed separate study workspace")
    p.add_argument("--open-browser", action="store_true")
    p.add_argument("--all-splits", action="store_true", help="Check the first pair in every available split")
    args = p.parse_args()
    try:
        pair_index.workspace(args.workspace)
        if args.action == "build":
            pair_index.build()
        elif args.action == "verify":
            with closing(pair_index.connect()) as db:
                materials.verify(db, args.all_splits)
        else:
            serve(args.open_browser)
    except (OSError, ValueError, ImportError) as e:
        p.exit(2, "本机样本库未就绪，请检查研究依赖、工作目录和索引。" + str(e) + "\n")


if __name__ == "__main__":
    main()
