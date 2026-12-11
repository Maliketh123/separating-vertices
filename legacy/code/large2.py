"""Trend in the separation with size: three graphs per size, four starts each."""
import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from large import (randg, grid, spadj, adjlist, nwalks, bfs, cutverts,
                   transfer, wsum, solve, TOL, ABS, REL)

def one(n, edges, starts=4, seed=0):
    g = adjlist(n, edges); s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    ds, dt = bfs(g, n, s), bfs(g, n, t)
    Lcov = max(ds[v]+dt[v] for v in range(n) if ds[v] >= 0 and dt[v] >= 0)
    cuts = set(cutverts(g, n, s, t, cand))
    L = None
    for Ltry in range(Lcov, Lcov+6):
        W = nwalks(g, n, s, t, Ltry)
        if W < 2: continue
        Nv = {v: nwalks(g, n, s, t, Ltry, (v,)) for v in cand}
        if all(Nv[v] < W for v in cand) and all(Nv[v] > 0 for v in cand if v not in cuts):
            L = Ltry; break
    if L is None: return None
    groups = {}
    for v in cand: groups.setdefault(Nv[v], []).append(v)
    ncls = 0; ties = 0; clsid = {}
    for key, mem in groups.items():
        if len(mem) == 1: ncls += 1; clsid[mem[0]] = ('s', key, mem[0]); continue
        ties += len(mem)
        par = {v: v for v in mem}
        def find(a):
            while par[a] != a: a = par[a]
            return a
        for i, u in enumerate(mem):
            for w in mem[i+1:]:
                if nwalks(g, n, s, t, L, (u, w)) == key:
                    ru, rw = find(u), find(w)
                    if ru != rw: par[ru] = rw
        for v in mem: clsid[v] = ('g', key, find(v))
        ncls += len({find(v) for v in mem})
    A = spadj(n, edges); rg = np.random.default_rng(seed)
    rels = []; pa = pr = nulled = 0; mx = 0.0
    for r in range(starts):
        th = solve(A, L, s, t, rg.uniform(0, 2*np.pi, n))
        M = transfer(A, th)
        tot = abs(wsum(M, L, s, t)); mx = max(mx, float(tot))
        if tot >= TOL: continue
        nulled += 1
        R = np.array([wsum(M, L, s, t, block=[v]) for v in cand])
        lab = np.array([hash(clsid[v]) for v in cand])
        D = np.abs(R[:, None]-R[None, :])
        same = lab[:, None] == lab[None, :]
        D[same] = np.inf
        gmin = float(D.min()) if (~same).any() else np.inf
        scale = float(np.abs(R).max()); rel = float(gmin/scale)
        rels.append(rel)
        if gmin > ABS: pa += 1
        if rel > REL: pr += 1
    return dict(n=n, E=len(edges), L=L, cand=len(cand), ncls=ncls, ties=ties,
                cuts=len(cuts), nulled=nulled, starts=starts, maxT=mx,
                rels=rels, pass_abs=pa, pass_rel=pr, W=str(W))

print("=== random graphs, |E| = 2n, three graphs per size, four starts each ===")
print("%-8s %5s %4s %7s %8s %11s %11s %11s %7s %7s" %
      ("n", "|E|", "L", "classes", "nulled", "min relgap", "med relgap",
       "max relgap", "abs", "rel"))
R1 = []
for n in (100, 200, 400, 800, 1600):
    rows = []
    for k in range(3):
        r = one(n, randg(n, 2*n, n+k)[1], seed=k)
        if r: rows.append(r)
    if not rows: continue
    rels = sum([r["rels"] for r in rows], [])
    tot = sum(r["starts"] for r in rows)
    R1.append(dict(n=n, rows=rows))
    json.dump(R1, open('/home/claude/bitrad/large2.json', 'w'))
    print("%-8d %5d %4d %4d/%-3d %5d/%-3d %11.2e %11.2e %11.2e %4d/%-3d %4d/%-3d" %
          (n, rows[0]["E"], rows[0]["L"],
           sum(r["ncls"] for r in rows)//len(rows),
           sum(r["cand"] for r in rows)//len(rows),
           sum(r["nulled"] for r in rows), tot,
           min(rels), float(np.median(rels)), max(rels),
           sum(r["pass_abs"] for r in rows), tot,
           sum(r["pass_rel"] for r in rows), tot))

print()
print("=== 3xc grids: long walk length, few walks ===")
print("%-10s %5s %4s %7s %8s %11s %11s %7s %7s" %
      ("grid", "n", "L", "classes", "nulled", "med relgap", "max relgap", "abs", "rel"))
R2 = []
for c in (20, 40, 80):
    r = one(3*c, grid(3, c)[1], seed=0)
    if not r: continue
    R2.append(r); json.dump(dict(rand=R1, grids=R2),
                            open('/home/claude/bitrad/large2.json', 'w'))
    print("%-10s %5d %4d %4d/%-3d %5d/%-3d %11.2e %11.2e %4d/%-3d %4d/%-3d" %
          ("3x%d" % c, r["n"], r["L"], r["ncls"], r["cand"], r["nulled"],
           r["starts"], float(np.median(r["rels"])), max(r["rels"]),
           r["pass_abs"], r["starts"], r["pass_rel"], r["starts"]))
    print("           walks=%s  tied N_v=%d" % (r["W"][:14], r["ties"]))
print("\nsaved large2.json")
