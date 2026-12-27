"""Verify both forms of the Windows package using disposable, empty model folders."""
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request
from zipfile import ZipFile


def digest(path):
    return sha256(path.read_bytes()).digest()


def verify_history(client, url, models):
    """Exercise retention and stale writes over real HTTP with disposable history."""
    history = models / ".ocak-chats"
    history.mkdir(exist_ok=True)
    for i in range(200):
        file = history / f"old{i}.json"
        file.write_text(json.dumps({"id": f"old{i}", "updated": i}), encoding="utf-8")
    os.utime(history / "old0.json", (1000000000, 1000000000))
    endpoint = url + "/v1/ocak/chats"

    def request(method, key="", body=None, expected=200):
        data = None if body is None else json.dumps(body).encode()
        req = Request(endpoint + key, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with client.open(req, timeout=15) as reply:
                if reply.status != expected:
                    raise RuntimeError(f"Unexpected {method} response {reply.status}")
                return json.load(reply) if reply.status == 200 else None
        except HTTPError as exc:
            if exc.code != expected:
                raise
            exc.close()

    chat = {"id": "new", "updated": 201, "messages": ["private"]}
    chat["revision"] = request("PUT", "/new", chat)["revision"]
    records = request("GET")
    if len(records) != 201 or [r["id"] for r in records if r.get("deleted")] != ["old0"]:
        raise RuntimeError("Chat retention lost a live record or failed to mark the oldest")
    request("DELETE", "/new", expected=204)
    request("PUT", "/new", chat, expected=409)
    request("PUT", "/old0", {"id": "old0"}, expected=409)
    marker = next(r for r in request("GET") if r["id"] == "new")
    if not marker.get("deleted") or "messages" in marker:
        raise RuntimeError("Deleted chat still contains a conversation")
    # A directory in place of the record forces a real filesystem error.
    (history / "blocked.json").mkdir()
    request("DELETE", "/blocked", expected=500)


def verify(folder, env):
    if not (folder / "update.ps1").is_file():
        raise RuntimeError("Missing Windows updater")
    for name in ("RaptorLLM.exe", "raptor-cli.exe"):
        if digest(folder / name) != digest(Path("target/release") / name):
            raise RuntimeError(f"{name} differs from the release build")
    hw = subprocess.check_output([folder / "raptor-cli.exe", "hw"], env=env, timeout=60)
    if b"CPU:" not in hw or b"RAM:" not in hw:
        raise RuntimeError("Incomplete hardware report")
    print(hw.decode(errors="replace"))
    models = folder / "empty-models"
    models.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))
    with subprocess.Popen([folder / "RaptorLLM.exe", "--host", "127.0.0.1", "--port", str(port),
                           "--models-dir", models], env=env) as proc:
        try:
            deadline = time.monotonic() + 45
            while proc.poll() is None:
                try:
                    with client.open(url + "/health", timeout=3) as health:
                        if health.status == 200:
                            break
                except URLError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.25)
            else:
                raise RuntimeError("Server exited before startup")
            for route, file in [("/", "frontend/dist/index.html"), ("/ui", "crates/ocak-server/src/ui.html")]:
                with client.open(url + route, timeout=10) as response:
                    if response.read() != Path(file).read_bytes():
                        raise RuntimeError(f"Stale embedded page {route}")
            with client.open(url + "/v1/ocak/status", timeout=20) as response:
                if json.load(response)["models"] != []:
                    raise RuntimeError("Unexpected model in smoke test")
            verify_history(client, url, models)
        finally:
            proc.terminate()
            proc.wait(timeout=15)


def main():
    artifacts = Path("target/windows-release").resolve()
    archive, = artifacts.glob("*.zip")
    setup, = artifacts.glob("*-setup.exe")
    with TemporaryDirectory(dir=artifacts.parent) as tmp:
        base = Path(tmp)
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("OCAK_", "RAPTOR_"))}
        env.update(HOME=tmp, USERPROFILE=tmp, LOCALAPPDATA=tmp)
        portable, installed = base / "portable", base / "test install"
        with ZipFile(archive) as z:
            z.extractall(portable)
        verify(portable, env)
        subprocess.run([setup, "/quiet", f"/dir={installed}"], check=True, timeout=120, env=env)
        verify(installed, env)
        # An incomplete update fails after the first two executables are copied.
        broken = base / "broken"
        broken.mkdir()
        for name in ("RaptorLLM.exe", "raptor-cli.exe", "version.txt"):
            (broken / name).write_bytes(b"broken")
        before = {p: digest(p) for p in installed.rglob("*") if p.is_file()}
        failure = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                  portable / "install.ps1", "-Source", broken, "-Destination", installed,
                                  "-NoShortcuts"], env=env, capture_output=True, timeout=60)
        if not failure.returncode or b"LICENSE" not in failure.stderr or before != {p: digest(p) for p in installed.rglob("*") if p.is_file()}:
            raise RuntimeError("Incomplete update did not roll back")
        print("Portable ZIP, installer, both binaries, embedded pages, status, chat retention and rollback passed")


if __name__ == "__main__":
    main()
