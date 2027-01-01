"""Estimate per-layer Qwen cache priorities from a separate routing calibration trace."""

import argparse
from collections import Counter
from pathlib import Path

if __package__:
    from .expert_blood import calculate
else:
    from expert_blood import calculate


def priorities(lines, layers, slots, span=16, *, blood=None):
    """Count reuses near the eviction boundary, discounting cold or always-hot IDs.

    LRU stack distances approximate the GPU's per-step LRU. Score whole
    steps before updating the stack so top-k order cannot inflate a hit.
    """
    if layers < 1 or not 0 < span < slots <= 128:
        raise ValueError("invalid layer count, slot count or span")
    stacks = [[] for _ in range(layers)]
    scores = Counter()
    count = width = 0
    for count, line in enumerate(lines, 1):
        layer, *ids = map(int, line.split())
        width = width or len(ids)
        if (layer != (count - 1) % layers or len(ids) != width or not ids
                or min(ids) < 0 or len(set(ids)) != width):
            raise ValueError(f"invalid layer or expert set at line {count}")
        if blood:
            stacks[layer].append(ids)
            continue
        stack = stacks[layer]
        boundary = set(stack[slots - span:slots + span])
        scores[layer] += len(boundary.intersection(ids))
        stacks[layer] = ids + [i for i in stack if i not in ids][:max(0, slots + span - width)]
    if count % layers or count < layers * 32:
        raise ValueError("expected at least 32 complete decode steps")
    if blood:
        return calculate(blood, stacks, [], [dict(slots=slots, pins=0, bank=0)], span)
    # Shrink noisy measurements toward uniform allocation.
    avg = sum(scores.values()) / layers
    return [max(50, min(150, round(100 * (scores[i] + avg + 1) / (2 * avg + 1))))
            for i in range(layers)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--slots", type=int, default=60)
    parser.add_argument("--span", type=int, default=16)
    parser.add_argument("--blood", type=Path, help="Compiled Blood expert trace tool")
    args = parser.parse_args()
    with args.trace.open(encoding="utf-8") as data:
        print(",".join(map(str, priorities(data, args.layers, args.slots, args.span, blood=args.blood))))
