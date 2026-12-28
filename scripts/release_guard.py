"""Audit linked worktrees locally and pushed task branches before a native release."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


def git(root, *args):
    # A Git hook exports its own index and worktree. Inspect each checkout independently.
    env = {k: v for k, v in os.environ.items() if k not in {
        "GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_PREFIX",
        "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    }}
    return subprocess.check_output(["git", "-C", str(root), *args], env=env)


def rev(root, ref):
    return git(root, "rev-parse", "--verify", ref + "^{commit}").decode().strip()


def dirty_digest(root):
    """Include the index, working copy and untracked files. Never follow symlinks."""
    digest = sha256()
    changed = False
    for opts in (["--cached"], []):
        patch = git(root, "diff", "--no-ext-diff", "--no-textconv", "--no-color",
                    "--binary", "--no-renames", *opts, "--")
        changed |= bool(patch)
        digest.update(sha256(patch).digest())
    for raw in git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
        if not raw:
            continue
        path = root / os.fsdecode(raw)
        changed = True
        digest.update(raw + b"\0")
        content = sha256()
        if path.is_symlink():
            content.update(os.fsencode(os.readlink(path)))
        else:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    content.update(chunk)
        digest.update(content.digest())
    return digest.hexdigest() if changed else None


def inventory(root):
    """Return branch, commit and change fingerprint without local paths or file contents."""
    pending = {}
    refs = git(root, "for-each-ref", "--no-merged=HEAD", "--format=%(refname) %(objectname)",
               "refs/heads", "refs/remotes/origin/codex/").decode().splitlines()
    for line in refs:
        ref, sha = line.split()
        name = ref.removeprefix("refs/heads/").removeprefix("refs/remotes/")
        pending[name] = {"head": sha}

    listing = git(root, "worktree", "list", "--porcelain", "-z")
    for block in listing.strip(b"\0").split(b"\0\0"):
        fields = dict(line.partition(b" ")[::2] for line in block.split(b"\0"))
        if b"bare" in fields:
            continue
        tree = Path(os.fsdecode(fields[b"worktree"]))
        if tree.samefile(root):
            continue
        sha = fields[b"HEAD"].decode()
        branch = fields.get(b"branch", b"").decode().removeprefix("refs/heads/")
        name = branch or "detached/" + sha
        dirty = dirty_digest(tree)
        if not branch and git(root, "rev-list", "-1", sha, "--not", "HEAD").strip():
            pending[name] = {"head": sha}
        if dirty:
            if "changes" in pending.get(name, {}):
                raise ValueError(f"Multiple dirty checkouts of {name}. Review each before release.")
            pending[name] = {"head": sha, "changes": dirty}
    return pending


def audit(root, tag=None):
    version = (root / "drive/version.txt").read_text().strip()
    manifest = json.loads((root / ".github/release-worktrees.json").read_text(encoding="utf-8"))
    issues = []
    if manifest["version"] != version:
        issues.append("Refresh the worktree review for " + version)
    if git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all"):
        issues.append("The release checkout has uncommitted changes")
    if tag:
        if tag != "v" + version:
            issues.append("Tag differs from drive/version.txt")
        if rev(root, "HEAD") != rev(root, "refs/remotes/origin/main"):
            issues.append("The release checkout must match origin/main")
    for name, row in inventory(root).items():
        saved = manifest["review"].get(name, {})
        if any(saved.get(key) != row.get(key) for key in ("head", "changes")):
            issues.append(f"Unreviewed work in {name} at {row['head'][:12]}")
    for name, saved in manifest["review"].items():
        if saved.get("decision") not in {"integrated", "superseded", "deferred"} or not saved.get("reason", "").strip():
            issues.append(f"Missing decision or rationale for {name}")
        if saved.get("decision") == "integrated" and not saved.get("evidence"):
            issues.append(f"Missing evidence for {name}")
        for path in saved.get("evidence", []):
            if (Path(path).is_absolute() or ".." in Path(path).parts or not (root / path).is_file()
                    or not git(root, "--literal-pathspecs", "ls-files", "-z", "--", path)):
                issues.append(f"Missing tracked evidence for {name}: {path}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true", help="Print candidates for manual review")
    mode.add_argument("--tag", help="Also require this release version and checkout at origin/main")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.inventory:
            print(json.dumps(inventory(root), sort_keys=True, indent=2))
            return 0
        errors = audit(root, args.tag)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Release review failed: {exc}", file=sys.stderr)
        return 1
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print("Review python scripts/release_guard.py --inventory and docs/RELEASE.md", file=sys.stderr)
        return 1
    print("Release worktree review passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
