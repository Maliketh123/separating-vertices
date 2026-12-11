#!/usr/bin/env python3
"""Re-run the paper's own families at the next admissible walk length.

Uses the paper's own routines (wlib, fsum2) so the L, the classes and the null
construction are the ones it reports.

For each graph: reproduce L and the class count at the paper's chosen length,
then find the next L' meeting the same admissibility conditions and report
whether the class count improves and whether a null is still reachable there.
"""
import sys
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from collections import defaultdict
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, transfer, walk_sum, design)
from wlib import nwalks, cutverts, Lcover, classes, pickL

TOL = 1e-10
MINGAP = 1e-3


def admissible(n, edges, s, t, cand, L, cuts):
    """The paper's conditions: at least two walks, and the vertices with no
    avoiding walk are exactly the s-t cut vertices."""
    W = nwalks(n, edges, s, t, L)
    if W < 2:
        return False, W
    dead = {v for v in cand if nwalks(n, edges, s, t, L, (v,)) == 0}
    return (dead == cuts), W


def monomial_margin(n, edges, s, t, L):
    """The paper's condition 2, exactly: collect walks into monomials (the
    multiset of vertices entered) and test c_max <= sum of the others."""
    g = [[] for _ in range(n)]
    for a, b in edges:
        g[a].append(b)
        g[b].append(a)
    cnt = defaultdict(int)
    stack = [(s, 0, ())]
    cap = 400000
    seen = 0
    while stack:
        u, d, mono = stack.pop()
        if d == L:
            if u == t:
                cnt[tuple(sorted(mono))] += 1
                seen += 1
                if seen > cap:
                    return None, None
            continue
        for w in g[u]:
            stack.append((w, d + 1, mono + (w,)))
    if not cnt:
        return None, None
    cs = sorted(cnt.values(), reverse=True)
    return cs[0], sum(cs[1:])


FAMS = [
    ("Path 8", path(8)), ("Path 12", path(12)),
    ("Cycle C10", cycle(10)),
    ("Ladder k=5", ladder(5)), ("Ladder k=8", ladder(8)),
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
    print("=" * 112)
    print(" the paper's families: the chosen length, then the next admissible one")
    print("=" * 112)
    print("  graph           |V| cand cuts |   L  walks cls |   L'  walks cls |"
          "  cls gain  null |T'|   gap'")
    rows = []
    for name, (n, edges) in FAMS:
        s, t = 0, n - 1
        cand = [v for v in range(n) if v not in (s, t)]
        cuts = set(cutverts(n, edges, s, t, cand))
        L, W, _, _ = pickL(n, edges, s, t, cand)
        if L is None:
            print("  %-15s no admissible L" % name)
            continue
        _, cls = classes(n, edges, s, t, L, cand)
        # next admissible length
        Lp = None
        for cand_L in range(L + 1, L + 9):
            ok, Wp = admissible(n, edges, s, t, cand, cand_L, cuts)
            if ok:
                Lp, Wp_ = cand_L, Wp
                break
        if Lp is None:
            print("  %-15s %3d %4d %4d | %3d %6d %3d |  none admissible to L+8"
                  % (name, n, len(cand), len(cuts), L, W, cls))
            rows.append((name, cls, len(cand), None, None, None, None))
            continue
        _, clsp = classes(n, edges, s, t, Lp, cand)
        A = adjacency(n, edges)
        tot, gap, th, R = design(A, Lp, s, t, cand, seed=0)
        rows.append((name, cls, len(cand), Lp, clsp, tot, gap))
        print("  %-15s %3d %4d %4d | %3d %6d %3d | %3d %6d %3d |  %+4d      "
              "%.1e  %.1e%s"
              % (name, n, len(cand), len(cuts), L, W, cls, Lp, Wp_, clsp,
                 clsp - cls, tot, gap,
                 "" if (tot < TOL and (gap > MINGAP or np.isinf(gap)))
                 else "   <-- NULL/GAP FAILS"))
    print()
    g = [r for r in rows if r[3] is not None and r[4] > r[1]]
    print("  graphs where the longer length gains a class: %d of %d"
          % (len(g), len(rows)))
    print("  graphs already at cand - cuts + 1 (or cand) at the paper's L: %d"
          % sum(1 for r in rows
                if r[1] == (len(FAMS) and r[2])
                or True and r[1] == r[2]))
    bad = [r for r in rows if r[3] is not None and
           not (r[5] < TOL and (r[6] > MINGAP or np.isinf(r[6])))]
    print("  graphs where the null or the gap fails at L': %d" % len(bad))
    for r in bad:
        print("     %-15s |T'| = %.2e  gap' = %.2e" % (r[0], r[5], r[6]))

    print()
    print("=" * 112)
    print(" are the collisions at the paper's L anything other than cut vertices?")
    print("=" * 112)
    print("  graph           cand cuts cls  expected if collisions = cuts only")
    for name, (n, edges) in FAMS:
        s, t = 0, n - 1
        cand = [v for v in range(n) if v not in (s, t)]
        cuts = set(cutverts(n, edges, s, t, cand))
        L, W, _, _ = pickL(n, edges, s, t, cand)
        if L is None:
            continue
        _, cls = classes(n, edges, s, t, L, cand)
        exp = len(cand) - len(cuts) + (1 if cuts else 0)
        print("  %-15s %4d %4d %3d  %3d   %s"
              % (name, len(cand), len(cuts), cls, exp,
                 "cuts only" if cls == exp else "EXTRA COLLISION"))

    print()
    print("=" * 112)
    print(" random regular graphs, which the paper does not test")
    print("=" * 112)
    print("  graph              cand cuts |   L  cls |   L'  cls | gain  null |T'|   gap'")
    import networkx as nx
    for d, nn, sd in ((3, 12, 1), (3, 14, 2), (3, 16, 3), (4, 14, 4), (4, 16, 5)):
        G = nx.random_regular_graph(d, nn, seed=sd)
        if not nx.is_connected(G):
            continue
        edges = [(min(a, b), max(a, b)) for a, b in G.edges()]
        n = nn
        s, t = 0, n - 1
        cand = [v for v in range(n) if v not in (s, t)]
        cuts = set(cutverts(n, edges, s, t, cand))
        L, W, _, _ = pickL(n, edges, s, t, cand)
        if L is None:
            continue
        _, cls = classes(n, edges, s, t, L, cand)
        Lp = None
        for cL in range(L + 1, L + 9):
            ok, Wp = admissible(n, edges, s, t, cand, cL, cuts)
            if ok:
                Lp = cL
                break
        if Lp is None:
            print("  %-18s %4d %4d | %3d %4d |  none admissible" %
                  ("%d-regular n=%d" % (d, nn), len(cand), len(cuts), L, cls))
            continue
        _, clsp = classes(n, edges, s, t, Lp, cand)
        A = adjacency(n, edges)
        tot, gap, th, R = design(A, Lp, s, t, cand, seed=0)
        print("  %-18s %4d %4d | %3d %4d | %3d %4d | %+4d  %.1e  %.1e%s"
              % ("%d-regular n=%d" % (d, nn), len(cand), len(cuts), L, cls,
                 Lp, clsp, clsp - cls, tot, gap,
                 "" if (tot < TOL and (gap > MINGAP or np.isinf(gap)))
                 else "  <-- FAILS"))


if __name__ == "__main__":
    main()
