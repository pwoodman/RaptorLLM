"""Rebuild the checked-in TurboQuant and FibQuant centroids. Uses NumPy for seeded random draws and float32 formatting."""
import argparse
import math
from pathlib import Path

import numpy as np

if __package__:
    from .kv_blood import calculate
else:
    from kv_blood import calculate


def lloyd_normal():
    levels = [0.2 + 0.35 * i for i in range(8)]
    for _ in range(1000):
        bounds = [0] + [(a + b) / 2 for a, b in zip(levels, levels[1:])] + [math.inf]
        levels = [(math.exp(-a*a/2) - math.exp(-b*b/2)) * math.sqrt(2/math.pi)
                  / (math.erf(b/math.sqrt(2)) - math.erf(a/math.sqrt(2)))
                  for a, b in zip(bounds, bounds[1:])]
    return np.array(levels)


def fibquant():
    # arXiv:2605.11478, Eq. 6 and Appendix A. k=2, d=32, N=64 (3 bits/component).
    rng = np.random.default_rng(20261226)
    n, d = 64, 32
    i = np.arange(n)
    radius = np.sqrt(1 - (1 - (i + .5) / n)**(4 / d))
    theta = i * np.pi * (3 - np.sqrt(5))
    samples = rng.standard_normal((30*n, d))
    x = (samples / np.linalg.norm(samples, axis=1)[:, None])[:, :2]
    best = np.inf
    for _ in range(4):
        angle = theta + rng.uniform(0, 2*np.pi)
        centers = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
        for _ in range(25):
            distances = ((x[:, None] - centers)**2).sum(axis=2)
            codes = distances.argmin(axis=1)
            errors = distances.min(axis=1)
            for j in range(n):
                group = x[codes == j]
                if len(group):
                    centers[j] = group.mean(axis=0)
                else:
                    # Split the cell contributing the most error at its worst sample.
                    cell = np.bincount(codes, weights=errors, minlength=n).argmax()
                    k = np.where(codes == cell, errors, -1).argmax()
                    centers[j] = x[k]
                    errors[k] = 0
        mse = ((x[:, None] - centers)**2).sum(axis=2).min(axis=1).mean()
        if mse < best:
            best, result = mse, centers.copy()
    return result


def blood_tables(executable):
    # Preserve the reference PCG64 stream, including the order of the draws.
    rng = np.random.default_rng(20261226)
    draws = dict(samples=rng.standard_normal((1920, 32)).tolist(),
                 rotations=rng.uniform(0, 2*np.pi, 4).tolist())
    data = calculate(executable, draws)
    return data["fib"], data["tq4"]


def literals(table, count):
    values = np.asarray(table, dtype=np.float32).reshape(count)
    if not np.isfinite(values).all():
        raise ValueError("non-finite KV centroid")
    rows = values.reshape(-1, 8)
    text = ",\n".join(", ".join(str(v) for v in row) for row in rows)
    return (text + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blood", type=Path, help="Compiled Blood codebook generator")
    parser.add_argument("--check", action="store_true", help="Compare both tables without writing shader files")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "crates/raptor-vk/shaders"
    fib, tq4 = blood_tables(args.blood) if args.blood else (fibquant(), lloyd_normal())
    # Format and validate both tables before opening either output for writing.
    outputs = {root / "fib.inc": literals(fib, 128), root / "tq4.inc": literals(tq4, 8)}
    if args.check:
        changed = [p.name for p, content in outputs.items() if p.read_bytes() != content]
        if changed:
            parser.error("KV codebooks differ: " + ", ".join(changed))
    else:
        for path, content in outputs.items():
            path.write_bytes(content)


if __name__ == "__main__":
    main()
