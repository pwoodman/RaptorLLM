"""Reproducible per-model training and independent four-domain evaluation."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import unicodedata

if __package__:
    from .drive_curriculum import curriculum, evaluation
    from .bench_control import reservation
    from .gpu_bench import LEGACY_ENV_PREFIX
else:
    from drive_curriculum import curriculum, evaluation
    from bench_control import reservation
    from gpu_bench import LEGACY_ENV_PREFIX

DOMAINS = ("code", "agent", "cli", "website")
PARTS = ("train", "dev", "test")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def partition(rows, seed=42):
    """Split families, never individual prompts. Preserve any explicitly pinned partitions."""
    groups = {d: collections.defaultdict(list) for d in DOMAINS}
    owners, prompts, ids, pins = {}, {}, set(), {}
    # Catch simple value-only variants even when an input mislabeled their family.
    shapes = {}
    for raw in rows:
        row = dict(raw)
        for key in ("domain", "id", "family", "prompt"):
            if not isinstance(row.get(key), str) or not normalize(row[key]):
                raise ValueError(f"missing {key}")
        domain, family = row["domain"], normalize(row["family"])
        row["family"] = family
        if domain not in groups or owners.setdefault(family, domain) != domain:
            raise ValueError("unknown domain or cross-domain family")
        if row["id"] in ids:
            raise ValueError("duplicate id")
        ids.add(row["id"])
        prompt = normalize(row["prompt"])
        if prompt in prompts:
            raise ValueError(f"duplicate prompt with {prompts[prompt]}")
        prompts[prompt] = row["id"]
        shape = re.sub(r"""(['"][^'"]*['"]|\d+)""", "#", prompt)
        if shapes.setdefault(shape, family) != family:
            raise ValueError("value variants must share a family")
        pin = row.pop("split", None)
        if pin is not None and (pin not in PARTS or pins.setdefault(family, pin) != pin):
            raise ValueError("invalid or conflicting family split")
        groups[domain][family].append(row)
    result = {part: [] for part in PARTS}
    for domain, families in groups.items():
        if len(families) < 3:
            raise ValueError(f"need at least three independent families in {domain}")
        ordered = sorted(families) if pins else sorted(families, key=lambda f: sha(encode([seed, domain, f])))
        count = max(1, round(len(ordered) * .15))
        if pins and any(f not in pins for f in ordered):
            raise ValueError("pin every family or none")
        for i, family in enumerate(ordered):
            part = pins.get(family, "test" if i < count else "dev" if i < 2 * count else "train")
            result[part].extend(sorted(families[family], key=lambda row: row["id"]))
        if any(not any(r["domain"] == domain for r in part) for part in result.values()):
            raise ValueError(f"empty domain partition: {domain}")
    return result


def reject_reuse(rows, prior_tests):
    """Do not recycle exposed cases as training data or fresh evaluation."""
    blocked = {key: set() for key in ("id", "family", "prompt")}
    for path in prior_tests:
        for old in json.loads(path.read_bytes()):
            for key in blocked:
                blocked[key].add(normalize(old[key]))
    for row in rows:
        for key, seen in blocked.items():
            if normalize(row[key]) in seen:
                raise ValueError(f"retired {key} reused by {row['id']}")


def prepare(rows, root, seed):
    parts = partition(rows, seed)
    root.mkdir(parents=True)
    manifest = {"seed": seed, "sha256": {}, "families": {}}
    for name, items in parts.items():
        data = encode(items)
        (root / f"{name}.json").write_bytes(data)
        manifest["sha256"][name] = sha(data)
        manifest["families"][name] = {d: len({r["family"] for r in items if r["domain"] == d}) for d in DOMAINS}
    (root / "manifest.json").write_bytes(encode(manifest))
    return manifest


def metrics(rows):
    hits = [r for r in rows if r["proposed"]]
    proposed = sum(r["proposed"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    return dict(cases=len(rows), hits=len(hits), accepted=accepted, proposed=proposed,
                token_rate=accepted / proposed if proposed else None,
                mean_rate=sum(r["accepted"] / r["proposed"] for r in hits) / len(hits) if hits else None,
                reach=len(hits) / len(rows), output_share=accepted / sum(r["output"] for r in rows))


def bounds(rows, repeats=2000):
    """One-sided percentile bounds, keeping all variants and turns together."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["family"]].append(r)
    rng = random.Random(42)
    values = list(groups.values())
    scores = [metrics([r for group in rng.choices(values, k=len(values)) for r in group])
              for _ in range(repeats)]
    return {key: sorted(s[key] or 0 for s in scores)[int(.05 * repeats)]
            for key in ("token_rate", "mean_rate")}


def summarize(rows, test):
    expected = {r["id"]: r for r in test}
    arms = ("off", "baseline", "candidate")
    pairs = collections.defaultdict(dict)
    for r in rows:
        case, arm = r["id"], r["arm"]
        if (case not in expected or arm not in arms or arm in pairs[case]
                or any(r[k] != expected[case][k] for k in ("family", "domain"))
                or r["cache"] or r["output"] <= 0 or not 0 <= r["accepted"] <= min(r["output"], r["proposed"])
                or (arm == "off" and r["proposed"])):
            raise ValueError("invalid observation")
        pairs[case][arm] = r
    if set(pairs) != set(expected) or any(set(p) != set(arms) for p in pairs.values()):
        raise ValueError("incomplete paired run")
    result = {}
    for d in DOMAINS:
        group = [p for p in pairs.values() if p["off"]["domain"] == d]
        candidate = [p["candidate"] for p in group]
        base = metrics([p["baseline"] for p in group])
        score = metrics(candidate)
        mismatches = [p["off"]["id"] for p in group
                      if len({(r["tokens_sha256"], r["text_sha256"]) for r in p.values()}) != 1]
        failed = [r["id"] for r in candidate if r["valid"] is False]
        families = len({r["family"] for r in candidate})
        lower = bounds(candidate)
        screen = (not failed and not mismatches and score["proposed"] >= 100 and score["reach"] >= .2
                  and score["token_rate"] >= .9 and score["mean_rate"] >= .9
                  and all(score[k] >= .75 * base[k] for k in ("hits", "accepted")))
        result[d] = dict(baseline=base, candidate=score, families=families, lower95=lower,
                         families_reached=len({r["family"] for r in candidate if r["proposed"]}),
                         proposals_needed=max(0, 100 - score["proposed"]),
                         agreement_failures=mismatches, failed_checks=failed,
                         checked=sum(r["valid"] is not None for r in candidate),
                         screen=screen, sustained=screen and families >= 100 and min(lower.values()) >= .9)
    return result


def scorecard(scores):
    def pct(value):
        return f"{value:.1%}" if value is not None else "unmeasured"

    lines = [
        "# Held-out Drive results", "",
        "Each prompt ran once per arm. The percentages measure draft agreement with the target. "
        "Only tasks with explicit checks or a JSON constraint contribute to the checks column.", "",
        "| Domain | Arm | Accepted / proposed | Rate | Mean on hits | Reached | Accepted / output |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for domain, group in scores.items():
        for arm in ("baseline", "candidate"):
            r = group[arm]
            lines.append(f"| {domain} | {arm} | {r['accepted']} / {r['proposed']} | {pct(r['token_rate'])} "
                         f"| {pct(r['mean_rate'])} | {r['hits']} / {r['cases']} | {pct(r['output_share'])} |")
    lines += ["", "## Evidence for the 90% target", "",
              "| Domain | Families | Lower 95% token / mean | Checks passed / run | Different outputs | Sustained |",
              "|---|---:|---:|---:|---:|---|"]
    for domain, r in scores.items():
        lo = r["lower95"]
        checks = r["checked"]
        lines.append(f"| {domain} | {r['families']} | {pct(lo['token_rate'])} / {pct(lo['mean_rate'])} "
                     f"| {checks - len(r['failed_checks'])} / {checks} | {len(r['agreement_failures'])} "
                     f"| {'yes' if r['sustained'] else 'no'} |")
    lines += ["", "## Coverage gaps", "",
              "| Domain | Families with proposals | More proposals needed to reach 100 |",
              "|---|---:|---:|"]
    for domain, r in scores.items():
        lines.append(f"| {domain} | {r['families_reached']} / {r['families']} | {r['proposals_needed']} |")
    lines += ["", "Each domain requires 100 test families, 100 proposed tokens, 20% reach, "
              "both lower bounds at 90% or above, retained volume and reach, matching outputs and no failed checks.",
              "", "[Detailed scores and failed case IDs](scores.json) | [Frozen configuration](frozen.json) | "
              "[Per-arm observations](results.jsonl)", ""]
    return "\n".join(lines)


def report(root, split):
    meta = json.loads((root / "frozen.json").read_bytes())
    if sha((root / meta["pack"]).read_bytes()) != meta["sha256"]:
        raise ValueError("pack changed")
    for part in PARTS:
        if sha((split / f"{part}.json").read_bytes()) != meta["split"][part]:
            raise ValueError("partition changed")
    scores = summarize([json.loads(line) for line in (root / "results.jsonl").read_bytes().splitlines()],
                       json.loads((split / "test.json").read_bytes()))
    (root / "scores.json").write_bytes(encode(scores))
    (root / "report.md").write_bytes(scorecard(scores).encode())
    return scores


def expansion():
    """Each task is authored separately. Only presentation instructions are shared."""
    templates = {
        "code": "Return only concise code, no Markdown. {}.",
        "cli": "Give just one command, no fences. {}.",
        "website": "{}. Use page and return only the code.",
        "agent": "Agent task. Return just a JSON object. {}",
    }
    domain = part = None
    for line in Path(__file__).with_name("drive_families.txt").read_text(encoding="utf8").splitlines():
        if line.startswith("[") and line.endswith("]"):
            domain, part = line[1:-1].split()
            continue
        key, text, *answer = line.split("|")
        name = f"round2-{domain}-{key}"
        prompt = text if answer and domain != "agent" else templates[domain].format(text)
        row = dict(id=name, family=name, domain=domain, prompt=prompt, split=part)
        if domain == "agent":
            row["json"] = True
        if answer:
            value, = answer
            if domain == "agent":
                row["expected_json"] = json.loads(value)
            else:
                row["expected_text"] = value
        yield row


def bundled_study():
    # Retire the pilot test set. Keep the original training/development families
    # pinned across reruns regardless of changes to the command-line seed.
    pilot = partition(curriculum(), 42)
    study = [dict(r, split=part) for part in ("train", "dev") for r in pilot[part]] + list(expansion())
    retired = pilot["test"] + evaluation()
    for field in ("family", "id", "prompt"):
        blocked = {normalize(r[field]) for r in retired}
        if any(normalize(r[field]) in blocked for r in study):
            raise ValueError(f"retired {field} in bundled study")
    return study


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tasks", type=Path, help="JSON array of original, family-labelled prompts")
    ap.add_argument("--retired-test", action="append", type=Path, default=[],
                    help="previous test.json to exclude by ID, family and prompt, repeatable")
    ap.add_argument("--rescore", action="store_true", help="verify and rebuild local reports without running a model")
    ap.add_argument("--models", nargs="+", type=Path)
    ap.add_argument("--trainer", type=Path, default=Path("target/release/examples/drive_train"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--gpu")
    ap.add_argument("--reservation-timeout", type=int, default=0,
                    help="Seconds to wait for another worktree to release the local GPU")
    ap.add_argument("--driver", help="driver version to record alongside GPU results")
    ap.add_argument("--require-goal", action="store_true")
    args = ap.parse_args()
    if args.rescore:
        if args.models or args.tasks or args.retired_test:
            ap.error("--rescore uses the frozen run only")
        summary = json.loads((args.out / "summary.json").read_bytes())
        if not summary:
            ap.error("missing model records")
        for number, record in enumerate(summary):
            directory = record.get("directory", f"model-{number}")
            if not re.fullmatch(r"model-[0-9]+", directory):
                raise ValueError("invalid model directory")
            root = args.out / directory
            if sha((root / "results.jsonl").read_bytes()) != record["observations_sha256"]:
                raise ValueError("observations changed")
            meta = json.loads((root / "frozen.json").read_bytes())
            if meta["sha256"] != record["pack_sha256"]:
                raise ValueError("frozen pack changed")
            record["scores"] = report(root, args.out / "split")
        (args.out / "summary.json").write_bytes(encode(summary))
        if args.require_goal and not all(r["sustained"] for m in summary for r in m["scores"].values()):
            raise SystemExit(2)
        return
    if args.require_goal and not args.models:
        ap.error("--require-goal needs --models")
    rows = json.loads(args.tasks.read_bytes()) if args.tasks else bundled_study()
    split = args.out / "split"
    if args.out.exists():
        ap.error("choose a fresh output directory")
    if args.retired_test:
        reject_reuse(rows, args.retired_test)
    print(prepare(rows, split, args.seed), flush=True)
    ok = True
    summary = []
    trainer = args.trainer
    if os.name == "nt" and not trainer.suffix:
        trainer = trainer.with_suffix(".exe")
    for number, model in enumerate(args.models or []):
        result = args.out / f"model-{number}"
        home = args.out / f"home-{number}"
        home.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("RAPTOR_", LEGACY_ENV_PREFIX))}
        env.update(RAPTOR_DFLASH="0", RAPTOR_LIVE_STATS="0", HOME=str(home.resolve()),
                   LOCALAPPDATA=str(home.resolve()), USERPROFILE=str(home.resolve()))
        if args.gpu:
            env["RAPTOR_GPU"] = args.gpu
        if not model.is_file():
            print("Skipping missing model", model.name)
            ok = False
            continue
        with reservation(args.reservation_timeout):
            subprocess.run([str(trainer), "--model", str(model), "--split", str(split),
                            "--out", str(result), "--tokens", str(args.tokens), "--temperature", str(args.temperature)],
                           env=env, check=True)
        scores = report(result, split)
        meta = json.loads((result / "frozen.json").read_bytes())
        # This directory is local and experimental. It is never scanned by
        # the application unless the operator explicitly points it here.
        candidates = args.out / "candidates"
        candidates.mkdir(exist_ok=True)
        with (candidates / meta["pack"]).open("xb") as dest:
            dest.write((result / meta["pack"]).read_bytes())
        summary.append(dict(directory=result.name, model=model.name, model_bytes=model.stat().st_size,
                            trainer_sha256=sha(trainer.read_bytes()), gpu=args.gpu, driver=args.driver,
                            pack_sha256=meta["sha256"], observations_sha256=sha((result / "results.jsonl").read_bytes()),
                            backend=meta["backend"], temperature=args.temperature, scores=scores))
        (args.out / "summary.json").write_bytes(encode(summary))
        for domain, data in scores.items():
            print(number, domain, data["candidate"], "sustained", data["sustained"], flush=True)
            ok &= data["sustained"]
    if args.models and len(summary) != len(args.models):
        raise SystemExit("one or more model runs missing")
    if args.require_goal and not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
