#!/usr/bin/env python3
"""Compare legacy and DPP-cached HiOpBBpy SE relaxations box-by-box.

Place alongside benchmark_maingo_hiop_bnb_convergence.py in an environment
with hiopbbpy, SMT, CVXPY, and Clarabel installed. Uses its frozen Branin GP.
This is a diagnostic, not a formal lower-bound certification.
"""
import argparse
import time
import numpy as np

from benchmark_maingo_hiop_bnb_convergence import make_frozen_problem
from hiopbbpy.opt.bnbalgorithm import branching_wrapper, build_mode6_pair_candidates


def boxes_for_test(lower, upper, train, count, seed):
    rng = np.random.default_rng(seed + 193)
    yield "root", lower.copy(), upper.copy()
    # Force a repeated structural signature to test an actual cache hit.
    yield "root_repeat", lower.copy(), upper.copy()
    midpoint = 0.5 * (lower + upper)
    for j in range(len(lower)):
        lo, hi = lower.copy(), upper.copy()
        hi[j] = midpoint[j]
        yield f"half_left_{j}", lo, hi
        lo, hi = lower.copy(), upper.copy()
        lo[j] = midpoint[j]
        yield f"half_right_{j}", lo, hi
    for idx in range(count):
        x = train[idx % len(train)] if idx % 2 else rng.uniform(lower, upper)
        radius = rng.uniform(0.05, 0.45) * (upper - lower)
        lo = np.maximum(lower, x - radius)
        hi = np.minimum(upper, x + radius)
        yield f"random_{idx}", lo, hi


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", type=int, choices=(5, 6), default=5)
    p.add_argument("--ntrain", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--random-boxes", type=int, default=12)
    p.add_argument("--atol", type=float, default=3e-5)
    p.add_argument("--rtol", type=float, default=3e-7)
    args = p.parse_args()

    problem, gp, xtrain, _, LCBacquisition = make_frozen_problem(
        args.ntrain, args.seed, "se")
    acqf = LCBacquisition(gp, beta=args.beta)
    legacy = branching_wrapper(acqf, opt_mode=args.mode,
                               reuse_cvxpy_relaxations=False)
    cached = branching_wrapper(acqf, opt_mode=args.mode,
                               reuse_cvxpy_relaxations=True)
    if args.mode == 6:
        pairs, pairs_dist = build_mode6_pair_candidates(
            legacy, nneighbors=3, include_mst=True)
        for worker in (legacy, cached):
            worker.nearest_neighbor_pairs = pairs
            worker.pairs_dist = pairs_dist

    lower, upper = np.asarray(problem.xlimits, dtype=float).T
    times = {"legacy": 0.0, "cached": 0.0}
    maximum_difference = 0.0
    for name, l, u in boxes_for_test(
            lower, upper, np.asarray(xtrain), args.random_boxes, args.seed):
        kL, kU = legacy.ker_bounds(l, u)
        t = time.perf_counter()
        lb_old, _ = legacy.LCB_LB(l, u, kL, kU, opt_mode=args.mode)
        times["legacy"] += time.perf_counter() - t
        t = time.perf_counter()
        lb_new, _ = cached.LCB_LB(l, u, kL, kU, opt_mode=args.mode)
        times["cached"] += time.perf_counter() - t
        diff = abs(lb_old - lb_new)
        maximum_difference = max(maximum_difference, diff)
        ok = (np.isfinite(lb_old) and np.isfinite(lb_new)
              and np.isclose(lb_old, lb_new, rtol=args.rtol, atol=args.atol))
        print(f"{name:18s} legacy={lb_old: .12e} "
              f"cached={lb_new: .12e} diff={diff:.3e} "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            raise AssertionError(f"Bound mismatch at {name}")
        if not cached.reuse_cvxpy_relaxations:
            raise AssertionError("Cache disabled itself; inspect preceding warning")
    cache = cached._mode56_se_cache
    if cache is None or cache.hits < 1:
        raise AssertionError("No cache hits: cannot establish that DPP reuse worked")
    print(f"\nmode={args.mode}, builds={cache.builds}, hits={cache.hits}, "
          f"evictions={cache.evictions}, max_abs_diff={maximum_difference:.3e}")
    print(f"Total legacy relaxation time: {times['legacy']:.4f} s")
    print(f"Total cached relaxation time: {times['cached']:.4f} s")
    print("All box-by-box numerical comparisons passed.")


if __name__ == "__main__":
    main()
