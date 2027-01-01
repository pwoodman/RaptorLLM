# Releasing RaptorLLM

A task is integrated when its tested changes reach `main`. A build in a worktree, a push to a task branch or a passing pull request alone does not put those changes in a release. Mark a feature shipped only after checking the published package.

## Before leaving a task

1. Check `git status --short --branch --untracked-files=all`. Include new sources, assets, tests and packaging changes. Keep generated binaries, private settings, traces and models out of Git.
2. Review the [feature map](FEATURE-MAP.md) and record test evidence. Commit the reviewed files. When authorized, push the branch and link its PR. If work stays local, report the worktree, outstanding files and reason.
3. Compare the PR with the intended base. Confirm the native desktop, CLI and server are built from the same source. Use [the desktop checks](DESKTOP.md) before merging.

## Review every checkout

On the release machine, run these commands in the intended checkout. Refresh the remote references first. The inventory prints branch names, revisions and fingerprints without file contents or personal paths.

```sh
git fetch origin
git worktree list
python scripts/release_guard.py --inventory
python -m unittest scripts.test_release_guard
```

Review each candidate against the release branch. The inventory includes dirty linked checkouts, unmerged local branches and unmerged `origin/codex/*` branches. A clean checkout reachable from the candidate requires no special treatment. Detached checkouts with unique commits or edits also appear.

Record the release version and review in [the release worktree manifest](../.github/release-worktrees.json). For each pending entry keep the exact `head` and, when present, the `changes` fingerprint. Set `decision` to `integrated`, `superseded` or `deferred`. Explain the reason and list tracked evidence paths. For a deferral, identify what still needs to happen. Inspect the actual diff before updating any fingerprint. Never discard local work to make the check pass.

A new edit, staged file, new file or unreviewed commit invalidates the matching entry. The evidence check verifies file presence. It cannot judge feature parity or detect work on a disconnected machine. Publish task branches for review and run the local check on every development machine that holds pending work. Ignored build outputs are excluded.

## Check the release candidate

Commit the review and run `python scripts/release_guard.py` from a clean checkout. The tracked [pre-push hook](../.githooks/pre-push) also runs the review for version tags pushed to origin and checks the tag target. To enable it in a fresh clone with no other hooks, use `git config --local core.hooksPath .githooks`. If you already have hooks, incorporate this check into your existing pre-push hook instead. Normal branch pushes and Drive pack tags are unaffected.

Once the PR is merged, fetch again. From the exact commit at `origin/main`, run the following final check with the intended tag.

```sh
python scripts/release_guard.py --tag v2.1.0
```

This command only checks readiness. Creating a tag or publishing requires separate authorization. Use the version in [drive/version.txt](../drive/version.txt). Do not reuse an existing release number or replace a published asset. A squash merge can leave a task tip outside the ancestry of main. Confirm the squash contains the reviewed work before recording that tip or retiring the branch.

## Verify what ships

The version-tag workflow checks the main commit, review manifest and remote task branches before packaging. GitHub runners cannot see uncommitted files on a developer machine. Each CI executable carries the product version, source revision and role. The Rust packager rejects a mixed set or a browser binary. Locally built development executables identify their revision as `local`. Run `raptor-cli --version` to inspect the build.

Check all three platform jobs, the Windows setup and ZIP, the Ubuntu and Arch packages and their checksums. Follow the [native desktop smoke procedure](DESKTOP.md) and the [model restrictions](../AGENTS.md). Confirm the actual Start menu target opens the Rust window, HTTP is optional and the API returns 404 for both retired browser routes. Record the tag, commit, checksums and any unverified hardware separately from historical benchmarks.

### 2.1.0 package checks

The native package jobs and Render build use [Blood 0.0.27](../ci/setup_blood.py) for both the application and the packager. Compare the compiler archive digest before extracting it. The build fetches locked distribution dependencies and sets a generic CPU target. Windows stages the matching DLL from Cargo's build output. Linux links the inference library statically. Verify Blood notices in both archives. Keep package output, extracted files and smoke test state in the runner temporary directory, outside the Cargo cache. Keep [official llama.cpp](OFFICIAL-RUNTIME.md) separate from these packages.

Run the [catalog tests](../crates/raptor-server/src/drive/catalog.rs) with the current product version. Confirm that an older pack and one requiring exactly this version work and that a future minimum is rejected. Preserve the current Drive pack versions when changing the engine release.

The [Vulkan results](DECODE-EXPERIMENTS.md) cover specific opt-in settings on a Windows Radeon system. They exclude startup and do not establish release-wide improvements. Verify model placement and output on each target. The [migration inventory](BLOOD-MIGRATION.md) describes the remaining Rust and inherited implementation.

### Render candidate build

The [Render Workflow](../ci/render_build.py) builds the native Linux desktop, CLI, API and packaging tools from a supplied candidate revision. On a worker with Clang 16 or newer, LLD and llvm-ar on PATH, register it with the build command `pip install -r ci/render-requirements.txt` and the start command `python ci/render_build.py`. Disable automatic deployment and start `linux_packages` with the exact Git commit expected in the registered version. The task returns package sizes, hashes, revision and build time. Release publication still uses the native Windows and Linux GitHub matrix.

Debian 12 images with Python 3.11.2 lack the safe tar extraction filter required for Blood. The sandbox script checks for the filter and provisions an isolated Python 3.12.16 via uv 0.14.0 when necessary. The build retains compiler archive verification and extraction safeguards.

For 2.1.0 copy the [Sandbox script](../ci/render_sandbox.sh) into a fresh Debian 12 Sandbox. Run `bash /tmp/render_sandbox.sh <full-commit> <tree-hash>` there with the values of `git rev-parse HEAD` and `git rev-parse 'HEAD^{tree}'` from the clean, pushed checkout. Copy `/root/raptor-native/packages` out and check both digests against `SHA256SUMS`. For a manual build use a fresh Sandbox with Clang 16 or newer, LLD and llvm-ar. On Debian 12 install `clang-19 lld-19 llvm-19` and prepend `/usr/lib/llvm-19/bin` to PATH before running the build. Use an empty model folder for Xvfb. Verify both archives against the expected source revision and compare each program across both packages.

The full Rust build exceeded the Workflow's temporary storage on the 2.0 candidate. A Render Sandbox with 8 CPUs, 16 GB RAM and about 39 GB free compiled the exact `d9740ee` source and passed native Xvfb window checks for the DEB and Arch archive. To keep packages from a Sandbox build, check out the exact commit, install the Linux build and smoke dependencies from the native package workflow, install `ci/render-requirements.txt` in a virtual environment, and run `python ci/render_build.py --revision "$revision" --packages "$PWD/packages"`. Copy the packages and verify the reported hashes before stopping the Sandbox.

The same procedure built candidate `718f04c` in 189.4 seconds. The DEB and Arch archives contained matching desktop, CLI and server binaries. Both archives launched the native window in Xvfb, and their copied SHA-256 checksums matched the Render build reports.

| Render 2.0.0 candidate package | SHA-256 |
| --- | --- |
| `raptorllm_2.0.0-1_amd64.deb` | `a0bfba2e01c01fd9149b37ac99eb959cb2a2ae7eec9c1b165315587e830f49fb` |
| `raptorllm-2.0.0-1-x86_64.pkg.tar.gz` | `043b26edcb2efa23531d0f59c9b0e516ac887f1a58feb1bede5188e3aa3be5fe` |
