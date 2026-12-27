"""Package a Windows release without running either binary. Run from the project root."""
import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package(build: Path, output: Path) -> None:
    server = build / "RaptorLLM.exe"
    cli = build / "raptor-cli.exe"
    ui = Path("frontend/dist/index.html")
    studio = Path("crates/ocak-server/src/ui.html")
    exe = server.read_bytes()
    for page in [ui, studio]:
        if page.read_bytes() not in exe:
            raise SystemExit(f"Rebuild RaptorLLM before packaging. Missing or outdated {page}")
    for path in [server, cli]:
        with path.open("rb") as handle:
            if handle.read(2) != b"MZ":
                raise SystemExit(f"Expected a Windows executable at {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    files = [
        server,
        cli,
        Path("install.ps1"),
        Path("README.md"),
        Path("docs/FEATURE-GAPS.md"),
        Path("LICENSE"),
        Path("frontend/ASSET-LICENSES.txt"),
        Path("frontend/dist/THIRD-PARTY.md"),
        Path("target/THIRD-PARTY-LICENSES.txt"),
    ]
    tmp = output.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        for src in files:
            archive.write(src, src.name)
        archive.write("docs/KV-COMPARISON.md")
        archive.write("docs/RAPTOR-DRIVE.md")
        archive.write("packaging/update.ps1", "update.ps1")
        archive.write("drive/version.txt", "version.txt")
        for pack in ("Qwen4-35B-A3B.raptor", "Muse-Glimmer-1.5-30B.raptor"):
            archive.write("drive/" + pack)
        archive.writestr("Update RaptorLLM.cmd", (
            '@echo off\r\nsetlocal\r\n'
            '"%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0update.ps1"\r\n'
            'if errorlevel 1 echo Update failed. Check the message above.\r\npause\r\n'
        ))
        archive.write(ui, "RaptorLLM.html")
        for mode in ("q8", "hk8v4", "tq3", "tq3v2"):
            archive.writestr(
                f"RaptorLLM-{mode}.cmd",
                f'@echo off\r\nsetlocal\r\nset "OCAK_KV_QUANT={mode}"\r\n"%~dp0RaptorLLM.exe"\r\n',
            )
        archive.writestr("START-HERE.txt", """RaptorLLM for Windows x64

Extract this ZIP into a folder before opening any files.
Double-click RaptorLLM.exe to open the app on http://127.0.0.1:8090/
Close the local server with Ctrl+C in its window.
To install for this user, run the setup EXE from the GitHub release.
Close both binaries before running Update RaptorLLM from Start or this folder.
In My models, select Raptor Drive to build or download a coding drafter.
See docs/RAPTOR-DRIVE.md for supported modes and how to disable drafting.

Vulkan paged attention uses Q4 by default. AMD APUs with 16 GiB of RAM
or less keep HK8V4. Close the server before changing layouts.
RaptorLLM-q8.cmd restores the previous Q8 cache for sensitive models.
RaptorLLM-hk8v4.cmd preserves 8-bit keys with smaller 4-bit values.
RaptorLLM-tq3.cmd and RaptorLLM-tq3v2.cmd use experimental TurboQuant.
See docs/KV-COMPARISON.md for measurements and tradeoffs.

For an offline preview, open RaptorLLM.html instead.
Two coding drafters are included. Download target GGUFs separately.

Choose Settings > Model folder to set the download location.
Use My models > Add folder to index existing GGUFs, including nested folders.
Use Rescan after adding files. Expand Skipped files or folders for errors.
Open Model Hub to browse the top 10 in each category, search Hugging Face,
or paste a repository ID or GGUF link into the search field.
Review your file and destination before confirming the download.
To use a model, open Chat or RaptorLLM Studio.

Read README.md for more details. No installation is required.
""")
    with ZipFile(tmp) as archive:
        if archive.testzip() or archive.read("RaptorLLM.html") != ui.read_bytes():
            raise SystemExit("ZIP verification failed")
        print("Verified both embedded pages and archive contents:", archive.namelist())
    tmp.replace(output)
    print(output, output.stat().st_size, "bytes")

def release(build: Path, folder: Path) -> None:
    version = Path("drive/version.txt").read_text().strip()
    if os.environ.get("TAG", "v" + version) != "v" + version:
        raise SystemExit("Release tag must match drive/version.txt")
    stem = f"RaptorLLM-v{version}-x86_64-windows"
    archive = folder / (stem + ".zip")
    setup = folder / (stem + "-setup.exe")
    package(build, archive)
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                    "/reference:System.IO.Compression.dll", "/reference:System.IO.Compression.FileSystem.dll",
                    "/reference:System.Windows.Forms.dll", f"/resource:{archive},payload.zip",
                    f"/out:{setup}", str(Path("packaging") / "RaptorSetup.cs")], check=True)
    assets = [archive, setup]
    for src in sorted(Path("drive").glob("*.raptor")):
        assets.append(Path(shutil.copyfile(src, folder / src.name)))
    checks = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in assets)
    (folder / "SHA256SUMS.txt").write_text(checks, encoding="ascii", newline="\n")
    print(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("target/release"))
    parser.add_argument("--output", type=Path, default=Path("target/RaptorLLM-Windows-x64.zip"))
    parser.add_argument("--release-dir", type=Path, help="Build the setup EXE, ZIP, pack assets and checksums")
    options = parser.parse_args()
    if options.release_dir:
        release(options.build, options.release_dir)
    else:
        package(options.build, options.output)
