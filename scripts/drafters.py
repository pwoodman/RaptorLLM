"""Render the Raptor Drive library and publish versioned pack assets from the same repository."""
import argparse
import hashlib
import json
import math
from datetime import date
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "drive"
REPO = "pwoodman/RaptorLLM"
WEB = f"https://github.com/{REPO}"
TASKS = {"code": "Rust tutorial", "audit": "Production audit", "copy": "Python copy"}
HEX = re.compile("[0-9a-f]{64}")
# The archived 1.0.0 measurement predates per-source counters. Its hardware
# banner omits an obsolete GPU flag. The measurements are unchanged.
LEGACY_QWEN_REPORT = "cfd3165e081c97830d14ddeaaa27dcb7de89f38a4e9bba8ff26a25233ca8c66c"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def version(s):
    require(re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", s, re.ASCII), f"Invalid version {s}")
    numbers = tuple(map(int, s.split(".")))
    require(max(numbers) < 2**32, "Version out of range")
    return numbers


def tag(p):
    return f"drafter-{p['id']}-v{p['version']}"


def change(m):
    return f"{(m['output'] / m['baseline'] - 1) * 100:+.1f}%"


def acceptance(m):
    if not m["proposed"]:
        return "No proposals"
    return f"{m['accepted']}/{m['proposed']} ({m['accepted'] / m['proposed']:.1%})"


def comparison(m):
    label = f"{m['baseline']:.2f} → {m['output']:.2f}"
    if not m["proposed"]:
        label += " (no proposals)"
    if not m["matched"]:
        label += " **output differed**"
    return label


def measure(rows, task):
    runs = [r for r in rows if r["workload"] == task]
    require(re.fullmatch("(ABBA)+", "".join(r["variant"] for r in runs)), f"Incomplete ABBA data for {task}")
    for r in runs:
        require(r["cached"] == 0 and r["output_tokens"] > 0 and r["input_tokens"] > 0
                and HEX.fullmatch(r["stdout_sha256"]) and all(math.isfinite(r[k]) and r[k] > 0
                for k in ("prefill", "decode")), "Expected uncached, timed requests with output hashes")
        if r["variant"] == "B":
            require(0 <= r["drive_accepted"] <= r["drive_proposed"], "Invalid Drive counters")
    def rate(variant, key):
        return round(median(r[key] for r in runs if r["variant"] == variant), 3)
    return dict(baseline=rate("A", "decode"), output=rate("B", "decode"),
                low=min(r["decode"] for r in runs if r["variant"] == "B"),
                high=max(r["decode"] for r in runs if r["variant"] == "B"),
                input_off=rate("A", "prefill"), input_on=rate("B", "prefill"),
                matched=len({(r["input_tokens"], r["output_tokens"], r["stdout_sha256"]) for r in runs}) == 1,
                accepted=sum(r["drive_accepted"] for r in runs if r["variant"] == "B"),
                proposed=sum(r["drive_proposed"] for r in runs if r["variant"] == "B"))


def validate_pack(pack, size):
    target = pack["target"]
    fmt = pack["version"]
    rules = pack["rules"]
    require(type(fmt) is int and fmt in (1, 2)
            and 0 < size <= 4 * 1024**2 and HEX.fullmatch(target["fingerprint"])
            and type(target["vocab"]) is int and target["vocab"] > 0
            and type(target["moe"]) is bool and 0 < len(rules) <= 24000, "Invalid pack")
    profiles, caps = pack.get("profiles", []), pack.get("caps")
    template = pack.get("template_sha256")
    require(template is None or isinstance(template, str) and HEX.fullmatch(template), "Invalid template digest")
    if fmt == 1:
        require(not profiles and caps is None, "Invalid v1 profiles")
    else:
        require(len(profiles) == len(rules)
                and all(type(p) is int and (0 <= p <= 4 or 11 <= p <= 19 or 21 <= p <= 22
                        or 31 <= p <= 36 or 41 <= p <= 42) for p in profiles)
                and isinstance(caps, list) and len(caps) == 4
                and all(type(c) is int and 1 <= c <= 5 for c in caps), "Invalid v2 profiles or caps")
    for prefix, suffix in rules:
        minimum, maximum = ((5 if target["moe"] else 3), 8) if fmt == 1 else (2, 16)
        require(minimum <= len(prefix) <= maximum and 1 <= len(suffix) <= 5
                and all(type(t) is int and 0 <= t < target["vocab"] for t in prefix + suffix), "Invalid rule")


def load(folder):
    slug, ver = folder.parent.name, folder.name
    require(re.fullmatch("[a-z0-9][a-z0-9-]{0,79}", slug), "Use a lowercase model ID")
    version(ver)
    info = json.loads((folder / "details.json").read_text(encoding="utf-8"))
    date.fromisoformat(info["tested"])
    version(info["engine"])
    version(info["min_engine"])
    require(version(info["min_engine"]) <= version(info["engine"]), "Tested engine predates minimum engine")
    require(all(info[field].strip() and not set(info[field]).intersection("|\r\n")
                for field in ("name", "notes")), "Use single-line plain text without pipes in the name and notes")
    data = (folder / "pack.raptor").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    pack = json.loads(data)
    target = pack["target"]
    validate_pack(pack, len(data))
    report_text = (folder / "runs.jsonl").read_text(encoding="utf-8")
    header, *rows = map(json.loads, report_text.splitlines())
    require(header["pack_sha256"] == digest and HEX.fullmatch(header["cli_sha256"])
            and header["candidate_sha256"] == header["cli_sha256"]
            and header["variant_a"] == {"RAPTOR_DRAFT": "off"} and header["variant_b"] == {"RAPTOR_DRAFT": "on"}
            and header["driver"] and header["seed"] == 42 and not header["common"], "Pack or test configuration mismatch")
    if target["arch"] == "qwen4exp":
        require(all(r["mtp_attached"] and not r["mtp_warnings"] and r["drafted"] for r in rows), "Native MTP missing")
        historical = (slug == "qwen4-35b-a3b" and ver == "1.0.0"
                      and hashlib.sha256(report_text.encode()).hexdigest() == LEGACY_QWEN_REPORT)
        if not historical:
            require(all(r.get("draft_sources", {}).get("native", {}).get("proposed", 0) > 0 for r in rows),
                    "Native MTP did not contribute")
    tests = {k: measure(rows, k) for k in TASKS}
    tests["copy"]["correct"] = all(r["correct_copy"] for r in rows if r["workload"] == "copy")
    return dict(id=slug, version=ver, name=info["name"], notes=info["notes"], tested=info["tested"],
                engine=info["engine"], min_engine=info["min_engine"], target=target, rules=len(pack["rules"]),
                format=pack["version"], size=len(data), sha256=digest, gpu=header["gpu"], driver=header["driver"],
                model=header["model"], context=header["context"], tokens=header["tokens"], runs=len(rows),
                cli_sha256=header["cli_sha256"], **tests)


def report(p):
    release = tag(p)
    lines = [
        f"# {p['name']} · drafter v{p['version']}", "", p["notes"], "",
        f"[Download pack]({WEB}/releases/download/{release}/{release}.raptor) · "
        f"[All versions]({WEB}/tree/main/drive/models/{p['id']}) · "
        f"[Raw measurements]({WEB}/blob/{release}/drive/models/{p['id']}/{p['version']}/runs.jsonl)", "",
        f"**{'MoE' if p['target']['moe'] else 'Dense'}** · {p['rules']:,} rules · {p['size']:,} bytes · "
        f"pack format {p['format']} · requires RaptorLLM {p['min_engine']} or newer", "",
        "## Performance", "",
        f"Tested {p['tested']} with engine {p['engine']} on {p['gpu']}, driver {p['driver']}.",
        f"Tested GGUF `{p['model']}`.", "",
        "| Workload | Input off → on (tok/s) | Output off → on (tok/s) | Pack output range | Output change | Accepted / proposed | Output hashes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for key, name in TASKS.items():
        m = p[key]
        lines.append(f"| {name} | {m['input_off']:.2f} → {m['input_on']:.2f} | "
                     f"{m['baseline']:.2f} → {m['output']:.2f} | {m['low']:.1f}–{m['high']:.1f} | {change(m)} | {acceptance(m)} | "
                     f"{'Matched' if m['matched'] else 'Differed'} |")
    lines += [
        "", f"Python copy exact-text check **{'passed' if p['copy']['correct'] else 'failed'}**. "
        "This task repeats the prompt and measures reuse. Rust and audit measure fresh generation.", "",
        f"{p['runs']} uncached requests, {p['context']:,} context, up to {p['tokens']} output tokens, "
        "temperature zero, seed 42, Vulkan. Each workload alternates Drive off, on, on, off on the same binary. "
        "Rates are medians excluding startup. Acceptance combines only Drive proposals. "
        "Native MTP and prompt lookup remain available in both modes.", "",
        "No proposals means the pack did not draft for that prompt. Rate differences on those rows do not show an acceptance benefit. "
        "Matching hashes show agreement on these samples only.", "",
        "## Identity", "",
        f"- Pack SHA-256 `{p['sha256']}`",
        f"- Target fingerprint `{p['target']['fingerprint']}`",
        f"- Tested CLI SHA-256 `{p['cli_sha256']}`",
    ]
    return "\n".join(lines) + "\n"


def render(root, check=False):
    def emit(file, text):
        if check:
            require(file.is_file() and file.read_text(encoding="utf-8") == text, f"Regenerate {file}")
        else:
            file.write_text(text, encoding="utf-8", newline="\n")
    packs = []
    index = ["# Raptor Drive catalog", "",
             "Select a model for its version history or a version for benchmarks and downloads. "
             "Open **My models → Raptor Drive → Check GitHub** on a compatible model to install a pack.", "",
             "[Manage releases](../docs/DRAFTER-RELEASES.md) · [Engine installer](https://github.com/pwoodman/RaptorLLM/releases/latest) · [Machine-readable catalog](catalog.json)", "",
             "| Model | Type | Latest | Tested | Rust off → on (tok/s) | Audit off → on (tok/s) | Python copy off → on (tok/s) | Copy acceptance |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for model in sorted((root / "models").iterdir()):
        versions = sorted((load(d) for d in model.iterdir() if d.is_dir()), key=lambda p: version(p["version"]), reverse=True)
        require(versions, f"Missing version folder under {model}")
        latest = versions[0]
        require(len({p["target"]["fingerprint"] for p in versions}) == 1, "Use a new ID for a changed target")
        history = [f"# {latest['name']}", "", "[All models](../../) · Choose a version for the detailed test report and download.", "",
                   "| Version | Tested | Engine | Rust output | Audit output | Changes |", "| --- | --- | --- | ---: | ---: | --- |"]
        for p in versions:
            require(all(prev["sha256"] != p["sha256"] and (prev["id"] == p["id"] or prev["target"] != p["target"])
                        for prev in packs), "Duplicate pack or model identity")
            validate_release(p)
            packs.append(p)
            emit(model / p["version"] / "README.md", report(p))
            history.append(f"| [v{p['version']}]({p['version']}/) | {p['tested']} | {p['engine']} | "
                           f"{change(p['code'])} | {change(p['audit'])} | {p['notes']} |")
        emit(model / "README.md", "\n".join(history) + "\n")
        p = latest
        link = f"models/{p['id']}"
        index.append(f"| [{p['name']}]({link}/) | {'MoE' if p['target']['moe'] else 'Dense'} | "
                     f"[v{p['version']}]({link}/{p['version']}/) | {p['tested']} | "
                     f"{comparison(p['code'])} | {comparison(p['audit'])} | "
                     f"{comparison(p['copy'])} | {acceptance(p['copy'])} |")
    require(packs, "Empty catalog")
    index += ["", "Rates compare the same executable with Drive disabled and enabled. Results are hardware-specific. "
              "The copy test measures repeated code and is separate from fresh generation. See each report for hardware, "
              "input rates, output agreement, full acceptance counts, and raw runs."]
    text = json.dumps(dict(schema=1, packs=packs), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    require(len(text.encode()) <= 2 * 1024**2, "Catalog exceeds Drive's download limit")
    emit(root / "catalog.json", text)
    emit(root / "README.md", "\n".join(index) + "\n")
    return packs


def validate_release(pack):
    for task in TASKS:
        require(pack[task]["matched"], f"{pack['id']}: output mismatch for {task}")
    require(pack["copy"]["correct"], f"{pack['id']}: copy check failed")


def publish(packs, commit):
    """Publish only missing tags. Never clobber an existing asset or promote a pack to Latest."""
    require(re.fullmatch("[0-9a-f]{40}", commit), "Expected a full commit SHA")
    for pack in packs:
        validate_release(pack)
    releases = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp",
                          f"repos/{REPO}/releases?per_page=100"]))
    existing = {r["tag_name"]: r for page in releases for r in page}
    for p in packs:
        name = tag(p)
        file = name + ".raptor"
        if name in existing:
            r = existing[name]
            require(not r["draft"] and any(a["name"] == file and a["digest"] == "sha256:" + p["sha256"]
                    for a in r["assets"]), f"Check existing release {name}. Never reuse a version.")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            folder = ROOT / "models" / p["id"] / p["version"]
            asset = Path(tmp) / file
            shutil.copyfile(folder / "pack.raptor", asset)
            subprocess.run(["gh", "release", "create", name, "--repo", REPO, "--target", commit,
                            "--latest=false", "--title", f"Drafter · {p['name']} v{p['version']}",
                            "--notes-file", str(folder / "README.md"), str(asset)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale or invalid records")
    parser.add_argument("--publish", metavar="COMMIT", help="Publish missing packs from verified CI checkout")
    args = parser.parse_args()
    entries = render(ROOT, args.check or bool(args.publish))
    print(f"Verified {len(entries)} pack versions")
    if args.publish:
        publish(entries, args.publish)
