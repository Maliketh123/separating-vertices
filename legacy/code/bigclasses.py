#!/usr/bin/env python3
"""Does classes = cand - sep + 1 hold on the paper's larger configurations,
up to 1600 vertices?

The pairwise N_u = N_v = N_uv test is O(cand^2); but two vertices can only share
a class if N_u = N_v, so group on N_v first (cand walk-count evaluations) and do
the pairwise work only inside a group.
"""
import sys, time
sys.path.insert(0, '/home/claude/bitrad')
from collections import defaultdict
from fsum2 import grid, randg
from wlib import nwalks, cutverts, Lcover, pickL

def classes_fast(n, edges, s, t, cand, L):
    N = {v: nwalks(n, edges, s, t, L, (v,)) for v in cand}
    g = defaultdict(list)
    for v in cand:
        g[N[v]].append(v)
    par = {v: v for v in cand}
    def find(a):
        while par[a] != a: a = par[a]
        return a
    merges = 0
    for blk in g.values():
        if len(blk) < 2: continue
        for i, u in enumerate(blk):
            for v in blk[i+1:]:
                if N[u] == nwalks(n, edges, s, t, L, (u, v)):
                    ru, rv = find(u), find(v)
                    if ru != rv: par[ru] = rv; merges += 1
    return len({find(v) for v in cand}), max(len(b) for b in g.values()), merges

CASES = [("Grid 3x8", grid(3, 8)), ("Grid 3x12", grid(3, 12)),
         ("Grid 3x16", grid(3, 16)), ("Grid 3x26", grid(3, 26))]
for n in (20, 30, 40, 60, 80, 100, 150, 400, 800, 1600):
    CASES.append(("Random n=%d" % n, randg(n, 2*n, n)))

print("  graph           |V|  cand  sep   L  classes  expected  largest N-group  ok")
allok = True
for nm, (n, e) in CASES:
    s, t = 0, n - 1
    cand = [v for v in range(n) if v not in (s, t)]
    t0 = time.time()
    L, W, _, _ = pickL(n, e, s, t, cand)
    if L is None:
        print("  %-15s no admissible L" % nm); continue
    cuts = cutverts(n, e, s, t, cand)
    cls, biggest, merges = classes_fast(n, e, s, t, cand, L)
    exp = len(cand) - len(cuts) + (1 if cuts else 0)
    ok = (cls == exp)
    allok &= ok
    print("  %-15s %4d %5d %4d %3d %8d %9d %16d  %s  (%.0fs)"
          % (nm, n, len(cand), len(cuts), L, cls, exp, biggest,
             "yes" if ok else "NO", time.time()-t0), flush=True)
print("\n  characterisation holds on every configuration tested: %s" % allok)
