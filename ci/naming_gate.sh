#!/usr/bin/env bash
set -euo pipefail

# Validate resolved package names and paths, including aliased dependencies.
# Metadata with --no-deps needs neither a registry download nor a Git checkout.
python - <<'PY'
import json
from pathlib import Path
import subprocess

meta = json.loads(subprocess.check_output([
    "cargo", "metadata", "--format-version", "1", "--no-deps", "--locked", "--offline"
]))
root = Path(meta["workspace_root"]).resolve()
packages = {p["name"]: Path(p["manifest_path"]).resolve().parent for p in meta["packages"]}
required = {"raptor-app", "raptor-server", "raptor-engine", "raptor-blood", "raptor-package"}
if missing := required.difference(packages):
    raise SystemExit(f"Missing product crates: {sorted(missing)}")
for name, path in packages.items():
    if not name.startswith("raptor-") or not path.is_relative_to(root / "crates"):
        raise SystemExit(f"Unexpected workspace package: {name} in {path}")
for package in meta["packages"]:
    for dep in package["dependencies"]:
        name = dep["name"]
        if dep.get("path") or name.startswith("raptor-"):
            if name not in packages or Path(dep.get("path") or ".").resolve() != packages[name]:
                raise SystemExit(f"Unresolved local dependency: {name}")
        elif not (dep.get("source") or "").startswith("registry+"):
            raise SystemExit(f"Unexpected non-registry dependency: {name}")
print(f"Verified {len(packages)} local RaptorLLM packages")
PY
