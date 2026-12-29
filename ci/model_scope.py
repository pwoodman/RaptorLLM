"""Explicit approved models in a temporary isolated profile and model directory."""
import argparse
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

from ci.run_nextest import isolated_environment

MUSE = "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf"
QWEN1 = "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
QWEN2 = "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"
SIZES = {MUSE: 13124419872, QWEN1: 19360743520, QWEN2: 11520258240}


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def approved_files(model, shard2=None, require_qwen=False):
    model = Path(model).absolute()
    if model.name not in (MUSE, QWEN1) or (require_qwen and model.name != QWEN1):
        raise ValueError("model must be an approved first shard or Muse file")
    if model.name == QWEN1:
        if not shard2:
            raise ValueError("Qwen requires the explicit second shard")
        other = Path(shard2).absolute()
        if other.name != QWEN2 or other.parent.resolve() != model.parent.resolve():
            raise ValueError("Qwen shards must have approved names in the same directory")
        files = [model, other]
    else:
        if shard2:
            raise ValueError("Muse does not take a second shard")
        files = [model]
    for path in files:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != SIZES[path.name]:
            raise ValueError(f"missing or wrong-sized approved file: {path}")
    return files


def stage_files(files, models):
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe no-follow source opens are unsupported on this filesystem")
    needed = sum(SIZES[path.name] for path in files)
    if shutil.disk_usage(models).free < needed + (1 << 30):
        raise ValueError("insufficient free space for isolated model copies plus 1 GiB")
    identities = {}
    for path in files:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size != SIZES[path.name]:
            raise ValueError(f"unsafe or changed source: {path}")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as source:
            opened = os.fstat(source.fileno())
            if not stat.S_ISREG(opened.st_mode) or identity(opened) != identity(before):
                raise ValueError(f"source changed before copying: {path}")
            target = models / path.name
            with target.open("xb") as destination:
                shutil.copyfileobj(source, destination, 1024 * 1024)
            after = os.fstat(source.fileno())
            if identity(after) != identity(opened) or identity(path.lstat()) != identity(opened):
                raise ValueError(f"source changed during copying: {path}")
            identities[path] = identity(opened)
            staged = target.lstat()
            if (not stat.S_ISREG(staged.st_mode) or staged.st_size != SIZES[path.name]
                    or (staged.st_dev, staged.st_ino) == (opened.st_dev, opened.st_ino)):
                raise ValueError(f"invalid staged copy: {path.name}")
    for path, expected in identities.items():
        if identity(path.lstat()) != expected:
            raise ValueError(f"source changed while staging the model: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--shard2")
    parser.add_argument("--require-qwen", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        parser.error("a command after -- is required")
    separator = argv.index("--")
    args = parser.parse_args(argv[:separator])
    command = argv[separator + 1:]
    if not command:
        parser.error("a command after -- is required")
    try:
        files = approved_files(args.model, args.shard2, args.require_qwen)
        with TemporaryDirectory(prefix="raptor-approved-") as tmp:
            root = Path(tmp)
            home, models = root / "home", root / "models"
            home.mkdir()
            models.mkdir()
            stage_files(files, models)
            env = isolated_environment(os.environ, home)
            env["RAPTOR_MODELS_DIR"] = str(models)
            env["RAPTOR_APPROVED_MODEL"] = str(models / files[0].name)
            env["RAPTOR_APPROVED_ID"] = files[0].name.removesuffix(".gguf").split("-00001-of-")[0]
            return subprocess.call(command, env=env)
    except (OSError, ValueError) as error:
        print(f"approved model: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
