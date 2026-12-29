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
    history = models / ".raptor-chats"
    history.mkdir(exist_ok=True)
    for i in range(200):
        file = history / f"old{i}.json"
        file.write_text(json.dumps({"id": f"old{i}", "updated": i}), encoding="utf-8")
    os.utime(history / "old0.json", (1000000000, 1000000000))
    endpoint = url + "/v1/raptor/chats"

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
    if not (folder / "raptor-update.exe").is_file():
        raise RuntimeError("Missing Windows updater")
    version = Path("drive/version.txt").read_text().strip()
    if (folder / "version.txt").read_text().strip() != version or list(folder.rglob("*.html")):
        raise RuntimeError("Expected the current native release without browser assets")
    for name in ("RaptorLLM.exe", "raptor-cli.exe", "raptor-server.exe"):
        if digest(folder / name) != digest(Path("target/release") / name):
            raise RuntimeError(f"{name} differs from the release build")
    hw = subprocess.check_output([folder / "raptor-cli.exe", "hw"], env=env, timeout=60)
    if b"CPU:" not in hw or b"RAM:" not in hw or f"RaptorLLM v{version}".encode() not in hw:
        raise RuntimeError("Incomplete hardware report")
    print(hw.decode(errors="replace"))
    models = folder / "empty-models"
    models.mkdir()
    report = folder / "smoke.json"
    if not os.getenv("RAPTOR_SKIP_WINDOW"):
        subprocess.run([folder / "RaptorLLM.exe", "--models-dir", models, "--smoke-report", report],
                       check=True, timeout=60, env=env)
        window = json.loads(report.read_text())
        if window["error"] or window["version"] != version:
            raise RuntimeError(report.read_text())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))
    with subprocess.Popen([folder / "raptor-server.exe", "--host", "127.0.0.1", "--port", str(port),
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
            for route in ["/", "/ui"]:
                try:
                    client.open(url + route, timeout=10)
                except HTTPError as exc:
                    if exc.code != 404:
                        raise
                else:
                    raise RuntimeError(f"Unexpected browser page {route}")
            with client.open(url + "/v1/raptor/status", timeout=20) as response:
                status = json.load(response)
                if status["models"] != [] or status["engine_version"] != version:
                    raise RuntimeError("Unexpected model or engine version in smoke test")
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
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("RAPTOR_", "RAPTOR_"))}
        env.update(HOME=tmp, USERPROFILE=tmp, LOCALAPPDATA=tmp, RAPTORLLM_STATE_DIR=tmp)
        portable, installed = base / "portable", base / "test install"
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise RuntimeError("Bad archive checksum")
            z.extractall(portable)
        verify(portable, env)
        subprocess.run([setup, "/quiet", f"/dir={installed}"], check=True, timeout=120, env=env)
        verify(installed, env)
        # Force a mid-install failure and verify all previously replaced files roll back.
        blocked = installed / "docs" / "RAPTOR-DRIVE.md"
        blocked.unlink()
        blocked.mkdir()
        (installed / "raptor-cli.exe").write_bytes(b"previous installation")
        before = {p: digest(p) for p in installed.rglob("*") if p.is_file()}
        failure = subprocess.run([setup, "/quiet", f"/dir={installed}"], env=env, timeout=60)
        if not failure.returncode or before != {p: digest(p) for p in installed.rglob("*") if p.is_file()}:
            raise RuntimeError("Incomplete update did not roll back")
        print("Portable ZIP, setup, executable hashes, API, chat retention and rollback passed")


if __name__ == "__main__":
    main()
