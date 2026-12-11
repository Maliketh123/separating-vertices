"""Final measurements for the paper, with the corrected walk-length rule."""
import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, walk_sum, transfer, design, residual, dist)
from wlib import nwalks, cutverts, Lcover, classes, pickL, dist_without

def bipartite(n, edges):
    g = [[] for _ in range(n)]
    for a, b in edges: g[a].append(b); g[b].append(a)
    col = [-1]*n
    for r in range(n):
        if col[r] >= 0: continue
        col[r] = 0; q = [r]
        while q:
            nq = []
            for u in q:
                for v in g[u]:
                    if col[v] < 0: col[v] = 1-col[u]; nq.append(v)
                    elif col[v] == col[u]: return False
            q = nq
    return True

def classmap(n, edges, s, t, L, cand):
    """partition cand into exact resolution classes"""
    N = {v: nwalks(n, edges, s, t, L, (v,)) for v in cand}
    par = {v: v for v in cand}
    def find(a):
        while par[a] != a: a = par[a]
        return a
    for i, u in enumerate(cand):
        for v in cand[i+1:]:
            if N[u] == N[v] and N[u] == nwalks(n, edges, s, t, L, (u, v)):
                ru, rv = find(u), find(v)
                if ru != rv: par[ru] = rv
    lab = {}
    for v in cand: lab.setdefault(find(v), []).append(v)
    return list(lab.values())

def run(nm, n, edges, restarts=8, seed=0):
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    Lc = Lcover(n, edges, s, t)
    L, W, cuts, dead = pickL(n, edges, s, t, cand, lo=Lc)
    if L is None: return None
    cls = classmap(n, edges, s, t, L, cand)
    A = adjacency(n, edges)
    t0 = time.time()
    tot, gap, th, R = design(A, L, s, t, cand, seed=seed, restarts=restarts)
    sec = time.time()-t0
    idx = {v: i for i, v in enumerate(cand)}
    # gap between residuals of vertices in different exact classes
    g = np.inf
    for i, ci in enumerate(cls):
        for cj in cls[i+1:]:
            for u in ci:
                for v in cj:
                    g = min(g, abs(R[idx[u]]-R[idx[v]]))
    scale = max(float(np.abs(R).max()), 1e-18)
    hit = sum(cand[int(np.argmin(np.abs(R - residual(A, th, L, s, t, k))))] == k
              for k in cand)
    return dict(nm=nm, n=n, E=len(edges), cand=len(cand), Lc=Lc, L=L, W=str(W),
                cuts=len(cuts), ncls=len(cls), bip=bipartite(n, edges),
                tot=float(tot), gap=(None if g == np.inf else float(g)),
                rel=(None if g == np.inf else float(g/scale)),
                pred=len(cls)/len(cand), meas=hit/len(cand), sec=sec,
                th=th.tolist(), R=[[float(x.real), float(x.imag)] for x in R])

T1 = [("Path 8", path(8)), ("Path 12", path(12)), ("Cycle C10", cycle(10)),
      ("Ladder k=5", ladder(5)), ("Ladder k=8", ladder(8)),
      ("Grid 3x4", grid(3, 4)), ("Grid 4x4", grid(4, 4)),
      ("Tree d=3 b=2", tree(3, 2)), ("Barbell k=4", barbell(4)),
      ("Barbell k=5", barbell(5)), ("Complete K6", complete(6)),
      ("Complete K8", complete(8)), ("Star 10", star(10)),
      ("Random n=16", randg(16, 32, 1)), ("Random n=24", randg(24, 48, 2)),
      ("Dense n=16", randg(16, 80, 3))]

print("=== Table 1 ===")
print("%-14s %4s %5s %4s %5s %4s %10s %10s %9s %6s %6s" %
      ("graph", "n", "cand", "L", "cuts", "cls", "walks", "|T|", "relgap",
       "pred", "meas"))
R1 = []
for nm, (n, e) in T1:
    r = run(nm, n, e)
    R1.append(r)
    print("%-14s %4d %5d %4d %5d %4d %10s %10.1e %9s %5.0f%% %5.0f%%" %
          (r["nm"], r["n"], r["cand"], r["L"], r["cuts"], r["ncls"], r["W"],
           r["tot"], ("--" if r["rel"] is None else "%.2e" % r["rel"]),
           100*r["pred"], 100*r["meas"]))

print()
print("=== Table 2  scaling ===")
print("%-14s %4s %4s %4s %10s %10s %9s %6s %7s" %
      ("graph", "n", "|E|", "L", "walks", "|T|", "relgap", "acc", "design"))
T2 = [("Grid 3x4", grid(3, 4)), ("Grid 3x8", grid(3, 8)),
      ("Grid 3x12", grid(3, 12)), ("Grid 3x16", grid(3, 16)),
      ("Grid 3x26", grid(3, 26))] + \
     [("Random n=%d" % k, randg(k, 2*k, k)) for k in (20, 30, 40, 60, 80, 100)]
R2 = []
for nm, (n, e) in T2:
    r = run(nm, n, e, restarts=4)
    if r is None: print("%-14s  no admissible L" % nm); continue
    R2.append(r)
    print("%-14s %4d %4d %4d %10s %10.1e %9s %5.0f%% %6.2fs" %
          (r["nm"], r["n"], r["E"], r["L"], r["W"], r["tot"],
           ("--" if r["rel"] is None else "%.2e" % r["rel"]),
           100*r["meas"], r["sec"]))

json.dump(dict(T1=R1, T2=R2), open('/home/claude/bitrad/final1.json', 'w'))
print("\nsaved final1.json")
