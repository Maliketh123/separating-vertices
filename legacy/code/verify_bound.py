#!/usr/bin/env python3
"""Verify the a-priori gap bound.

Claim: for all u != v and EVERY unit-modulus weight assignment,
  |R(u) - R(v)| >= max(0, (2 a_max - p) - q, (2 b_max - q) - p)
with A the monomials of walks avoiding u but not v (p walks, largest
multiplicity a_max) and B the reverse (q walks, b_max).

Tested at the designed null and over random assignments, on every family and
every pair, looking for a single violation.
"""
import sys
sys.path.insert(0, '/home/claude/bitrad')
from collections import defaultdict
import numpy as np
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, residual, design)
from wlib import nwalks, cutverts, pickL

CAP = 600000


def walks_seen(n, edges, s, t, L):
    g = [[] for _ in range(n)]
    for a, b in edges:
        g[a].append(b)
        g[b].append(a)
    out = []
    stack = [(s, 0, (), frozenset())]
    while stack:
        u, d, mono, seen = stack.pop()
        if d == L:
            if u == t:
                out.append((seen, tuple(sorted(mono))))
                if len(out) > CAP:
                    return None
            continue
        for w in g[u]:
            stack.append((w, d + 1, mono + (w,), seen | {w}))
    return out


def bnd(W, u, v):
    A, B = defaultdict(int), defaultdict(int)
    for seen, mono in W:
        au, av = (u in seen), (v in seen)
        if not au and av:
            A[mono] += 1
        elif au and not av:
            B[mono] += 1
    p, q = sum(A.values()), sum(B.values())
    am = max(A.values()) if A else 0
    bm = max(B.values()) if B else 0
    return max(0, (2 * am - p) - q, (2 * bm - q) - p), p, q, am, bm


FAMS = [("Cycle C10", cycle(10)), ("Ladder k=5", ladder(5)),
        ("Ladder k=8", ladder(8)), ("Grid 3x4", grid(3, 4)),
        ("Grid 4x4", grid(4, 4)), ("Tree depth 3", tree(3)),
        ("Barbell k=4", barbell(4)), ("Barbell k=5", barbell(5)),
        ("Complete K6", complete(6)), ("Complete K8", complete(8)),
        ("Star 10", star(10)), ("Random n=16", randg(16, 32, 1)),
        ("Random n=24", randg(24, 48, 2)), ("Dense n=16", randg(16, 80, 3))]

TRIALS = 400


def main():
    rng = np.random.default_rng(7)
    viol = []
    tested = 0
    pos_pairs = 0
    tight = [0, 0]
    print("  graph            pairs  bound>0   min slack over all assignments")
    for name, (n, edges) in FAMS:
        s, t = 0, n - 1
        cand = [v for v in range(n) if v not in (s, t)]
        L, Nw, _, _ = pickL(n, edges, s, t, cand)
        if L is None:
            continue
        W = walks_seen(n, edges, s, t, L)
        if W is None:
            continue
        A = adjacency(n, edges)
        _, _, thnull, _ = design(A, L, s, t, cand, seed=0)
        thetas = [thnull] + [rng.uniform(0, 2 * np.pi, n) for _ in range(TRIALS)]
        npos = 0
        worst = np.inf
        for i, a in enumerate(cand):
            for b in cand[i + 1:]:
                lo, p, q, am, bm = bnd(W, a, b)
                tested += 1
                if lo <= 0:
                    continue
                npos += 1
                pos_pairs += 1
                for th in thetas:
                    Ra = residual(A, th, L, s, t, [a])
                    Rb = residual(A, th, L, s, t, [b])
                    d = abs(Ra - Rb)
                    slack = d - lo
                    worst = min(worst, slack)
                    if slack < -1e-9:
                        viol.append((name, a, b, lo, d, float(slack)))
                    if abs(slack) < 1e-9:
                        tight[0] += 1
                    tight[1] += 1
        print("  %-15s %6d %8d   %s" % (name, len(cand) * (len(cand) - 1) // 2,
                                        npos,
                                        "%.2e" % worst if npos else "--"))
    print()
    print("  pairs examined                        %6d" % tested)
    print("  pairs with a positive bound           %6d" % pos_pairs)
    print("  (weights per pair: 1 null + %d random)" % TRIALS)
    print("  violations of the bound               %6d" % len(viol))
    if viol:
        for v in viol[:8]:
            print("     %-14s u=%d v=%d  bound %d  actual %.6f  slack %.2e" % v)
    else:
        print("  the bound held at every assignment tested.")
    print("  evaluations where it was exactly tight %5d of %d"
          % (tight[0], tight[1]))


if __name__ == "__main__":
    main()
