#!/usr/bin/env python3
"""Does the reverse triangle inequality certify a residual gap a priori?

For u != v in different walk-avoidance classes, R(u) - R(v) = A - B with
  A = monomials of walks avoiding u but not v   (p walks)
  B = monomials of walks avoiding v but not u   (q walks)
disjoint families.  Inside each, |A| >= 2*a_max - p where a_max is the largest
multiplicity of a single monomial.  Hence

  |R(u)-R(v)| >= max(0, (2*a_max - p) - q, (2*b_max - q) - p)

computable from exact walk counts, no optimisation.  This asks whether that
bound is ever positive on the paper's own families, and how it compares with the
gap the paper measures after the descent.
"""
import sys
sys.path.insert(0, '/home/claude/bitrad')
from collections import defaultdict
import numpy as np
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, design)
from wlib import nwalks, cutverts, classes, pickL

CAP = 600000


def walks_by_monomial(n, edges, s, t, L):
    """Every s-t walk of length L, as (vertices entered, multiset monomial).
    The monomial is over the vertices ENTERED, matching Eq. (res) in the paper:
    a walk of length L contributes prod_{j=1..L} z_{w_j}."""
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


def bound(W, u, v):
    """The a-priori bound on |R(u)-R(v)|, and the family sizes."""
    A, B = defaultdict(int), defaultdict(int)
    for seen, mono in W:
        au, av = (u in seen), (v in seen)
        if not au and av:
            A[mono] += 1
        elif au and not av:
            B[mono] += 1
    p, q = sum(A.values()), sum(B.values())
    amax = max(A.values()) if A else 0
    bmax = max(B.values()) if B else 0
    lo = max(0, (2 * amax - p) - q, (2 * bmax - q) - p)
    return lo, p, q, amax, bmax


FAMS = [
    ("Cycle C10", cycle(10)), ("Ladder k=5", ladder(5)), ("Ladder k=8", ladder(8)),
    ("Grid 3x4", grid(3, 4)), ("Grid 4x4", grid(4, 4)),
    ("Tree depth 3", tree(3)),
    ("Barbell k=4", barbell(4)), ("Barbell k=5", barbell(5)),
    ("Complete K6", complete(6)), ("Complete K8", complete(8)),
    ("Star 10", star(10)),
    ("Random n=16", randg(16, 32, 1)),
    ("Random n=24", randg(24, 48, 2)),
    ("Dense n=16", randg(16, 80, 3)),
]


def main():
    print("=" * 104)
    print(" a-priori gap bound from the reverse triangle inequality")
    print("=" * 104)
    print("  graph            L  pairs  bound>0   best bound   measured gap"
          "   |R|max   abs. measured")
    tot = [0, 0]
    for name, (n, edges) in FAMS:
        s, t = 0, n - 1
        cand = [v for v in range(n) if v not in (s, t)]
        cuts = set(cutverts(n, edges, s, t, cand))
        L, Nw, _, _ = pickL(n, edges, s, t, cand)
        if L is None:
            continue
        W = walks_by_monomial(n, edges, s, t, L)
        if W is None:
            print("  %-15s L=%d  walk cap exceeded" % (name, L))
            continue
        # pairs in different classes: exclude pairs of cut vertices (both zero)
        Nv = {v: nwalks(n, edges, s, t, L, (v,)) for v in cand}
        pairs = []
        for i, a in enumerate(cand):
            for b in cand[i + 1:]:
                if a in cuts and b in cuts:
                    continue
                if Nv[a] == Nv[b] == nwalks(n, edges, s, t, L, (a, b)):
                    continue      # same class, nothing to separate
                pairs.append((a, b))
        if not pairs:
            continue
        bs = [bound(W, a, b) for a, b in pairs]
        pos = sum(1 for b in bs if b[0] > 0)
        best = max(b[0] for b in bs)
        A = adjacency(n, edges)
        tot_, gap, th, R = design(A, L, s, t, cand, seed=0)
        Rmax = float(np.abs(R).max())
        tot[0] += len(pairs)
        tot[1] += pos
        print("  %-15s %2d %6d %8d %12d %14.3e %8.2f %12.3e"
              % (name, L, len(pairs), pos, best,
                 gap / Rmax if Rmax > 0 else float('nan'), Rmax, gap))
    print()
    print("  pairs examined %d; bound strictly positive on %d of them"
          % (tot[0], tot[1]))
    print()
    print("  why: the bound needs one monomial to dominate its own difference")
    print("  family, while a reachable null needs no monomial to dominate")
    print("  globally. The two pull against each other.")

    print()
    print("=" * 104)
    print(" how concentrated are the monomials? (c_max against the walk total)")
    print("=" * 104)
    print("  graph            L   walks  distinct monomials  c_max  c_max/walks"
          "  null possible?")
    for name, (n, edges) in FAMS:
        s, t = 0, n - 1
        cand = [v for v in range(n) if v not in (s, t)]
        L, Nw, _, _ = pickL(n, edges, s, t, cand)
        if L is None:
            continue
        W = walks_by_monomial(n, edges, s, t, L)
        if W is None:
            continue
        c = defaultdict(int)
        for _, mono in W:
            c[mono] += 1
        cs = sorted(c.values(), reverse=True)
        tot_w = sum(cs)
        print("  %-15s %2d %7d %19d %6d %12.4f  %s"
              % (name, L, tot_w, len(cs), cs[0], cs[0] / tot_w,
                 "yes" if cs[0] <= sum(cs[1:]) else "NO (c_max dominates)"))


if __name__ == "__main__":
    main()
