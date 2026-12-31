"""Verify both forms of the Windows package using disposable, empty model folders."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler, Request
from zipfile import ZipFile

if __package__:
    from .windows_pe import imports, verify_executable
else:
    from windows_pe import imports, verify_executable


def digest(path):
    return sha256(path.read_bytes()).digest()


def smoke_environment(environ, home):
    isolated = ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
                "XDG_DATA_HOME", "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "RAPTORLLM_STATE_DIR")
    excluded = set(isolated) | {"HOMEDRIVE", "HOMEPATH", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    env = {key: value for key, value in environ.items()
           if not key.upper().startswith(("RAPTOR_", "O" + "CAK_")) and key.upper() not in excluded}
    env.update({key: str(home) for key in isolated})
    return env


def verify_history(client, url, models, restarted):
    """Check a running server with a disposable model directory, before or after restart."""
    history = models / ".raptor-chats"
    if not restarted:
        history.mkdir(exist_ok=True)
        for i in range(200):
            file = history / f"old{i}.json"
            file.write_text(json.dumps({"id": f"old{i}", "updated": i, "messages": [f"message{i}"]}), encoding="utf-8")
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

    def assert_history(include_new):
        first = request("GET")
        live = [record for record in first if not record.get("deleted")]
        markers = [record for record in first if record.get("deleted")]
        if len(live) != 200:
            raise RuntimeError("First history page did not contain 200 live chats")
        cursor = live[-1]["_history_cursor"]
        second = request("GET", "?" + urlencode({"before": cursor}))
        older = [record for record in second if not record.get("deleted")]
        expected = {f"old{i}" for i in range(200)} | ({"new"} if include_new else set())
        records = live + older
        if len(older) != (1 if include_new else 0) or len(records) != len(expected):
            raise RuntimeError("History pagination lost or duplicated a live chat")
        if {record["id"] for record in records} != expected:
            raise RuntimeError("History pagination returned the wrong chats")
        for record in records:
            if record["id"] == "new":
                if record.get("messages") != ["private"]:
                    raise RuntimeError("New chat content changed")
            else:
                number = int(record["id"][3:])
                if record.get("updated") != number or record.get("messages") != [f"message{number}"]:
                    raise RuntimeError("Existing chat content changed")
        if include_new:
            if markers or older[0]["id"] != "old0":
                raise RuntimeError("Saving a chat deleted a record or lost the oldest page")
        elif len(markers) != 1 or markers[0]["id"] != "new" or "messages" in markers[0]:
            raise RuntimeError("Explicit deletion did not leave a content-free marker")
        oldest = request("GET", "/old0")
        if oldest.get("messages") != ["message0"] or oldest.get("deleted"):
            raise RuntimeError("The oldest saved chat was not preserved")

    chat = {"id": "new", "updated": 201, "messages": ["private"]}
    if not restarted:
        chat["revision"] = request("PUT", "/new", chat)["revision"]
        assert_history(include_new=True)
        request("DELETE", "/new", expected=204)
        request("PUT", "/new", chat, expected=409)
        # A directory in place of the record forces a real filesystem error.
        (history / "blocked.json").mkdir()
        request("DELETE", "/blocked", expected=500)
    assert_history(include_new=False)
    marker = request("GET", "/new")
    if not marker.get("deleted") or "messages" in marker:
        raise RuntimeError("Deleted chat still contains a conversation")
    request("PUT", "/new", chat, expected=409)


def verify(folder, env, architecture, build):
    if not (folder / "raptor-update.exe").is_file():
        raise RuntimeError("Missing Windows updater")
    version = Path("drive/version.txt").read_text().strip()
    if (folder / "version.txt").read_text().strip() != version or list(folder.rglob("*.html")):
        raise RuntimeError("Expected the current native release without browser assets")
    for name in ("RaptorLLM.exe", "raptor-cli.exe", "raptor-server.exe", "raptor-update.exe"):
        verify_executable((folder / name).read_bytes(), architecture)
        build_name = "raptor-setup.exe" if name == "raptor-update.exe" else name
        if digest(folder / name) != digest(build / build_name):
            raise RuntimeError(f"{name} differs from the release build")
    for vendor in ("hip", "cuda"):
        relative = Path("backends") / ("llama-" + vendor)
        if not (folder / relative).exists():
            continue
        for name in ("raptor_llama.dll", "llama.dll", "llama-common.dll", "ggml.dll", "ggml-base.dll",
                     "ggml-cpu.dll", f"ggml-{vendor}.dll", "LICENSE.llama.cpp", "LICENSE-jsonhpp"):
            file = relative / name
            if name.endswith(".dll"):
                # Optional SDK add-ons require the vendor runtime and its VC++
                # dependencies. Check architecture and imports separately from
                # the self-contained app binaries above.
                imports((folder / file).read_bytes(), architecture)
            if digest(folder / file) != digest(build / file):
                raise RuntimeError(f"Unexpected vendor package file {file}")
    dll = "raptor_blood.dll"
    if dll in {name.lower() for name in imports((folder / "raptor-cli.exe").read_bytes(), architecture)}:
        verify_executable((folder / dll).read_bytes(), architecture)
        if digest(folder / dll) != digest(build / dll):
            raise RuntimeError("Packaged Blood library differs from the release build")
        for notice in ("LICENSE", "THIRD-PARTY-NOTICES.md", "UNICODE-LICENSE.txt"):
            if not (folder / "docs" / "blood" / notice).read_bytes():
                raise RuntimeError(f"Missing Blood notice {notice}")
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
    client = build_opener(ProxyHandler({}))

    def verify_server(restarted):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        with subprocess.Popen([folder / "raptor-server.exe", "--host", "127.0.0.1", "--port", str(port),
                               "--models-dir", models], env=env) as proc:
            verify_running_server(proc, url, restarted)

    def verify_running_server(proc, url, restarted):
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
            verify_history(client, url, models, restarted)
        finally:
            proc.terminate()
            proc.wait(timeout=15)

    verify_server(restarted=False)
    verify_server(restarted=True)


def main():
    artifacts = Path("target/windows-release").resolve()
    build = Path(os.environ.get("RAPTOR_WINDOWS_BUILD_DIR", "target/release"))
    machine = platform.machine().lower()
    architecture = os.environ.get("RAPTOR_WINDOWS_ARCH", {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine))
    if architecture not in ("x64", "arm64"):
        raise ValueError("Set RAPTOR_WINDOWS_ARCH to x64 or arm64")
    archive, = artifacts.glob("*.zip")
    setup, = artifacts.glob("*-setup.exe")
    verify_executable(setup.read_bytes(), architecture)
    with TemporaryDirectory(dir=artifacts.parent) as tmp:
        base = Path(tmp)
        env = smoke_environment(os.environ, base)
        portable, installed = base / "portable", base / "test install"
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise RuntimeError("Bad archive checksum")
            z.extractall(portable)
        verify(portable, env, architecture, build)
        subprocess.run([setup, "/quiet", f"/dir={installed}"], check=True, timeout=120, env=env)
        verify(installed, env, architecture, build)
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
