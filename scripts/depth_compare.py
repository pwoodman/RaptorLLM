#!/usr/bin/env python3
"""Compare the predictions of `raptor depth-probe` runs with llama.cpp or with each other, by context depth.

  depth_compare.py ref URL probe.json ref.json     ask a running llama-server for the same positions
  depth_compare.py cmp [--blood EXE] ref.json probe.json ...     per depth: mean loss on the real next token, KL and top-1 agreement
"""
import argparse
import json
import math
from pathlib import Path
import sys
import urllib.request

if __package__:
    from .kv_blood import calculate
else:
    from kv_blood import calculate


def ref(url, probe, out):
    d = json.load(open(probe))
    probes = []
    for p in d["probes"]:
        body = {"prompt": d["tokens"][: p["pos"] + 1], "n_predict": 1, "n_probs": 200, "temperature": 0,
                "cache_prompt": True, "return_tokens": True}
        r = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"content-type": "application/json"})
        r = json.loads(urllib.request.urlopen(r, timeout=3600).read())
        if not r.get("completion_probabilities"):  # it predicts the end of the text there
            continue
        top = [(t["id"], t["logprob"]) for t in r["completion_probabilities"][0]["top_logprobs"]]
        nll = [-l for i, l in top if i == d["tokens"][p["pos"] + 1]]
        probes.append({"pos": p["pos"], "nll": nll[0] if nll else None, "top": top})
    json.dump({"tokens": d["tokens"], "probes": probes}, open(out, "w"))


def report(pos, n, kl, top1, loss, baseline):
    print(f"  {pos:>7} tokens: KL {kl:.4f}  same top-1 {top1}/{n}  loss {loss:.3f} (ref {baseline:.3f})")


def cmp(ref, others, *, blood=None):
    reference = json.loads(Path(ref).read_bytes())["probes"]
    r = {} if blood else {p["pos"]: p for p in reference}
    for o in others:
        candidate = json.loads(Path(o).read_bytes())["probes"]
        if blood:
            pair = dict(reference=dict(tokens=[], probes=reference), candidate=dict(tokens=[], probes=candidate))
            rows = calculate(blood, pair, "depths")
            print(o)
            for row in rows:
                report(**row)
            continue
        groups = []
        for p in candidate:
            if not groups or p["pos"] != groups[-1][-1]["pos"] + 1:
                groups.append([])
            groups[-1].append(p)
        print(o)
        for g in groups:
            kl, top1, nr, no, n = 0.0, 0, 0.0, 0.0, 0
            g = [p for p in g if p["pos"] in r]
            if not g:
                continue
            for p in g:
                q = r[p["pos"]]
                a, b = dict(map(tuple, q["top"])), dict(map(tuple, p["top"]))
                floor = min(b.values())
                kl += sum(math.exp(x) * (x - b.get(i, floor)) for i, x in a.items())
                top1 += q["top"][0][0] == p["top"][0][0]
                if q["nll"] is not None and p["nll"] is not None:
                    nr, no, n = nr + q["nll"], no + p["nll"], n + 1
            report(g[0]["pos"], len(g), kl / len(g), top1, no / max(n, 1), nr / max(n, 1))


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "ref":
        ref(*sys.argv[2:5])
    elif len(sys.argv) >= 2 and sys.argv[1] == "cmp":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--blood", type=Path, help="Compiled Blood KV tool for scoring probes")
        parser.add_argument("reference")
        parser.add_argument("others", nargs="+")
        args = parser.parse_args(sys.argv[2:])
        cmp(args.reference, args.others, blood=args.blood)
    else:
        sys.exit(__doc__)
