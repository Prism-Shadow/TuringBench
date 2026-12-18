"""Run the archived Python tests only inside an isolated, resource-limited WASI guest.

The host Python process does not import, compile to native code or execute solutions.
Only the checksum-pinned standard library subtree is mounted, and it is read-only.
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from .common import RAW

DIGEST = "67e1c32a85d5e0600c0939f5fd4023ca0127f1a9e81f5499697467bda67af78d"


@contextmanager
def runner():
    import wasmtime as wt

    archive = RAW / "wasi.zip"
    if sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Refused unexpected CPython-WASI payload")
    config = wt.Config()
    config.consume_fuel = True
    config.wasm_threads = False
    engine = wt.Engine(config)
    with tempfile.TemporaryDirectory(prefix="tb-stdlib-") as root, ZipFile(archive) as z:
        files = [p for p in z.namelist() if p.startswith("lib/") and ".." not in p and "\\" not in p]
        z.extractall(root, members=files)
        module = wt.Module(engine, z.read("python.wasm"))
        linker = wt.Linker(engine)
        linker.define_wasi()
        lib = str(Path(root, "lib").resolve())

        def run(source, debug=False, fuel=6_000_000_000):
            if len(source) > 50000 or "\0" in source:
                return "size"
            guest = wt.WasiConfig()
            guest.argv = ["python.wasm", "-B", "-S", "-P", "-c", source]
            guest.env = [("PYTHONHOME", "/"), ("PYTHONHASHSEED", "17"), ("PYTHONUTF8", "1")]
            guest.preopen_dir(lib, "/lib", fs_mutable=False)
            stdout, stderr = bytearray(), bytearray()

            def limited(sink):
                def consume(data):
                    if len(sink) < 4096:
                        sink.extend(data[: 4096 - len(sink)])
                    return len(data)

                return consume

            guest.stderr_custom = limited(stderr)
            guest.stdout_custom = limited(stdout)
            with wt.Store(engine) as store:
                store.set_fuel(fuel)
                store.set_limits(memory_size=96 * (1 << 20), instances=2, memories=1)
                store.set_wasi(guest)
                outcome = "pass"
                try:
                    instance = linker.instantiate(store, module)
                    instance.exports(store)["_start"](store)
                except wt.ExitTrap as exc:
                    if exc.code:
                        outcome = "fail"
                except wt.Trap as exc:
                    outcome = "fuel" if "fuel" in str(exc).lower() else "trap"
                except wt.WasmtimeError:
                    outcome = "guest_error"
                left = store.get_fuel()
            if debug:
                return outcome, bytes(stdout[:1024]), bytes(stderr[:1024]), fuel - left
            if outcome == "fail":
                if b"AssertionError" in stderr:
                    return "assertion"
                if b"SyntaxError" in stderr or b"IndentationError" in stderr:
                    return "syntax"
                if b"ModuleNotFoundError" in stderr or b"ImportError" in stderr:
                    return "import"
                return "exception"
            return outcome

        result = run("import re, math, collections\nassert math.isqrt(25) == 5", debug=True)
        if result[0] != "pass":
            raise RuntimeError(f"WASI interpreter self-check failed: {result}")
        if run("assert False") != "assertion":
            raise RuntimeError("WASI assertions unavailable")
        yield run
