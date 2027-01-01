"""Compare fixed expert slots with Raptor's Vulkan policy on single-row Qwen4 traces."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

if __package__:
    from .expert_blood import calculate
else:
    from expert_blood import calculate


def read_trace(path, layers):
    """Each complete step has one row per layer and eight different expert IDs."""
    if not 1 <= layers <= 63:
        raise ValueError('expected 1 to 63 layers')
    rows = [[] for _ in range(layers)]
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            values = tuple(map(int, line.split()))
            ids = values[1:]
            if (len(values) != 9 or values[0] != index % layers or len(set(ids)) != 8
                    or min(ids) < 0 or max(ids) >= 256):
                raise ValueError(f"{path} line {index + 1}: invalid Qwen4 trace row")
            rows[values[0]].append(ids)
    if len(rows[0]) != len(rows[-1]) or len(rows[0]) < 32:
        raise ValueError(f"{path}: expected at least 32 complete steps")
    return rows


def replay(rows, slots, fixed=(), group_size=1):
    """Return misses per step. The caller accounts for initial fixed-slot loads."""
    if not 1 <= group_size <= 63 or not 8 <= slots <= 128 or len(fixed) > slots - 8 or len(set(fixed)) != len(fixed):
        raise ValueError("need 8 to 128 slots with at least eight dynamic slots")
    pinned = set(fixed)
    owner = [None] * (slots * group_size - len(pinned))
    stamps = [0] * len(owner)
    table = {}
    for index, ids in enumerate(rows):
        # Score all layers in one step at the same time. Each layer finishes
        # its dispatch before the following layer may reuse a victim slot.
        clock = 1 + index // group_size
        # Match moe_cache_resolve.comp. Protect all hits before replacing anything.
        protected = set()
        missing = []
        for expert in ids:
            if expert in pinned:
                continue
            if expert in table:
                slot = table[expert]
                protected.add(slot)
                stamps[slot] = min(max(stamps[slot], clock) + 4, clock + 16)
            else:
                missing.append(expert)
        if missing:
            # Stable sort breaks ties by slot number. A new slot cannot be reused this step.
            victims = sorted((i for i in range(len(owner)) if i not in protected),
                             key=stamps.__getitem__)
            for expert, slot in zip(missing, victims):
                if owner[slot] is not None:
                    del table[owner[slot]]
                owner[slot] = expert
                table[expert] = slot
                stamps[slot] = clock
        yield len(missing)


def compare(calibration, evaluation, slots, pins):
    """Model the selected layers as host-backed, with identical budgets for both policies."""
    if not calibration or len(calibration) != len(evaluation):
        raise ValueError("layer count mismatch")
    loads = misses = affected = tail = 0
    for train, test in zip(calibration, evaluation):
        counts = Counter(expert for row in train for expert in row)
        fixed = sorted(counts, key=lambda expert: (-counts[expert], expert))[:pins]
        if len(fixed) != pins:
            raise ValueError("too few observed experts for requested pins")
        loads += len(fixed)
        series = list(replay(test, slots, fixed))
        misses += sum(series)
        affected += sum(n > 0 for n in series)
        tail += sum(series[len(series) // 2:])
    return dict(slots=slots, pins=pins, steps=len(evaluation[0]), layers=len(evaluation),
                preload=loads, misses=misses, total_loads=loads + misses,
                second_half_misses=tail, layer_steps_with_misses=affected)


def shared_misses(evaluation, slots, group_size):
    """Hypothetical same-size expert banks. Tag each ID with its layer."""
    if not 1 <= group_size <= len(evaluation):
        raise ValueError("invalid group size")
    misses = 0
    for start in range(0, len(evaluation), group_size):
        group = evaluation[start:start + group_size]
        requests = (tuple((layer, expert) for expert in row)
                    for step in zip(*group) for layer, row in enumerate(step))
        misses += sum(replay(requests, slots, group_size=len(group)))
    return misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("evaluation", type=Path, nargs="+")
    parser.add_argument("--layers", type=int, choices=range(1, 64), default=40, metavar="N")
    parser.add_argument("--slots", type=int, nargs="+", default=[32, 64, 96, 128])
    parser.add_argument("--host-layers", type=int, nargs="+", help="zero-based cached layers (default all)")
    parser.add_argument("--pins", type=int, nargs="+", help="fixed slots per layer (always includes control)")
    parser.add_argument("--bank", type=int, help="also simulate this many equal-byte layers per bank")
    parser.add_argument("--blood", type=Path, help="Compiled Blood expert trace tool")
    args = parser.parse_args()
    selected = args.host_layers or list(range(args.layers))
    if len(set(selected)) != len(selected) or min(selected) < 0 or max(selected) >= args.layers:
        parser.error("expected unique, in-range layer indices")
    if args.bank is not None and not 1 <= args.bank <= len(selected):
        parser.error("bank size must be between 1 and the number of selected layers")
    if min(args.slots) < 8 or max(args.slots) > 128:
        parser.error("slots must be in [8, 128]")
    if args.pins and (min(args.pins) < 0 or max(args.pins) > min(args.slots) - 8):
        parser.error("pins must leave at least eight dynamic slots")
    train = read_trace(args.calibration, args.layers)
    writer = None
    for path in args.evaluation:
        test = read_trace(path, args.layers)
        if all(train[i] == test[i] for i in selected):
            parser.error("use a separate calibration trace")
        jobs = []
        for slots in args.slots:
            sweep = args.pins or [min(slots - 8, slots * i // 4) for i in range(1, 4)]
            jobs.extend(dict(slots=slots, pins=pins, bank=args.bank or 0) for pins in sorted({0, *sweep}))
        calibration = [train[i] for i in selected]
        evaluation = [test[i] for i in selected]
        results = calculate(args.blood, calibration, evaluation, jobs) if args.blood else None
        for index, job in enumerate(jobs):
            slots, pins = job["slots"], job["pins"]
            result = results[index] if results else compare(calibration, evaluation, slots, pins)
            shared = result.pop("shared_misses", None)
            row = dict(trace=path.name, host_layers=" ".join(map(str, selected)), **result)
            if args.bank:
                if not pins and shared is None:
                    shared = shared_misses(evaluation, slots, args.bank)
                row.update(bank=args.bank, shared_misses="" if pins else shared)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
