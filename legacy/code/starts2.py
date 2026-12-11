"""Full start sweep over all 27 configurations, plus two checks the review asks for:
   - is the solve reported in Tables 1 and 2 the FIRST of the eight starts?
   - how many starts pass a RELATIVE threshold, beside the absolute 1e-3 used?
"""
import sys, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from scipy.optimize import minimize
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, transfer, walk_sum, residual, total_and_grad)
from wlib import nwalks, cutverts, Lcover

TOL, ABS, REL = 1e-10, 1e-3, 1e-3

def classmap(n, e, s, t, L, cand):
    N = {v: nwalks(n, e, s, t, L, (v,)) for v in cand}
    par = {v: v for v in cand}
    def find(a):
        while par[a] != a: a = par[a]
        return a
    for i, u in enumerate(cand):
        for v in cand[i+1:]:
            if N[u] == N[v] and N[u] == nwalks(n, e, s, t, L, (u, v)):
                ru, rv = find(u), find(v)
                if ru != rv: par[ru] = rv
    lab = {}
    for v in cand: lab.setdefault(find(v), []).append(v)
    return list(lab.values())

def pickL(n, e, s, t, cand):
    cuts = set(cutverts(n, e, s, t, cand))
    for L in range(Lcover(n, e, s, t), 60):
        W = nwalks(n, e, s, t, L)
        if W < 2: continue
        Nv = {v: nwalks(n, e, s, t, L, (v,)) for v in cand}
        if all(Nv[v] < W for v in cand) and all(Nv[v] > 0 for v in cand if v not in cuts):
            return L, W, cuts
    return None, None, cuts

def between(R, cand, cls):
    if len(cls) < 2: return None
    idx = {v: i for i, v in enumerate(cand)}
    g = np.inf
    for i, ci in enumerate(cls):
        for cj in cls[i+1:]:
            for u in ci:
                for v in cj: g = min(g, abs(R[idx[u]]-R[idx[v]]))
    return float(g)

def solve(A, L, s, t, th0):
    def f(th):
        tt, g = total_and_grad(A, th, L, s, t)
        return abs(tt)**2, 2*np.real(np.conj(tt)*g)
    return minimize(f, th0, jac=True, method='L-BFGS-B',
                    options=dict(maxiter=4000, ftol=1e-18, gtol=1e-14)).x

GR = [("Path 8", path(8)), ("Path 12", path(12)), ("Cycle C10", cycle(10)),
      ("Ladder k=5", ladder(5)), ("Ladder k=8", ladder(8)),
      ("Grid 3x4", grid(3, 4)), ("Grid 4x4", grid(4, 4)),
      ("Tree d=3 b=2", tree(3, 2)), ("Barbell k=4", barbell(4)),
      ("Barbell k=5", barbell(5)), ("Complete K6", complete(6)),
      ("Complete K8", complete(8)), ("Star 10", star(10)),
      ("Random n=16", randg(16, 32, 1)), ("Random n=24", randg(24, 48, 2)),
      ("Dense n=16", randg(16, 80, 3)),
      ("Grid 3x8", grid(3, 8)), ("Grid 3x12", grid(3, 12)),
      ("Grid 3x16", grid(3, 16)), ("Grid 3x26", grid(3, 26)),
      ("Random n=20", randg(20, 40, 20)), ("Random n=30", randg(30, 60, 30)),
      ("Random n=40", randg(40, 80, 40)), ("Random n=60", randg(60, 120, 60)),
      ("Random n=80", randg(80, 160, 80)), ("Random n=100", randg(100, 200, 100)),
      ("Random n=150", randg(150, 300, 150))]

S = 8
print("%-14s %4s %5s %6s %10s %10s %10s %6s %6s %5s" %
      ("graph", "L", "cls", "nulled", "smallest", "median", "largest",
       "abs", "rel", "1st"))
OUT = []
for nm, (n, e) in GR:
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W, cuts = pickL(n, e, s, t, cand)
    cls = classmap(n, e, s, t, L, cand)
    A = adjacency(n, e); rg = np.random.default_rng(0)
    nulled = 0; rels = []; pa = 0; pr = 0; first = None
    for r in range(S):
        th = solve(A, L, s, t, rg.uniform(0, 2*np.pi, n))
        tot = abs(walk_sum(transfer(A, th), L, s, t))
        if tot >= TOL: continue
        nulled += 1
        R = np.array([residual(A, th, L, s, t, k) for k in cand])
        g = between(R, cand, cls)
        if g is None:
            pa += 1; pr += 1
            if r == 0: first = None
            continue
        rel = g/max(float(np.abs(R).max()), 1e-18)
        rels.append(rel)
        if g > ABS: pa += 1
        if rel > REL: pr += 1
        if r == 0: first = rel
    rank = "--"
    if rels and first is not None:
        srt = sorted(rels)
        if abs(first-srt[0]) < 1e-12: rank = "min"
        elif abs(first-srt[-1]) < 1e-12: rank = "max"
        else: rank = str(1+sum(1 for x in srt if x < first-1e-12))
    OUT.append(dict(nm=nm, n=n, L=L, cls=len(cls), cand=len(cand), nulled=nulled,
                    pass_abs=pa, pass_rel=pr, starts=S, first=first,
                    rank=rank, rels=sorted(rels) if rels else None))
    if rels:
        print("%-14s %4d %5d %4d/%d %10.2e %10.2e %10.2e %4d/%d %4d/%d %5s" %
              (nm, L, len(cls), nulled, S, min(rels), float(np.median(rels)),
               max(rels), pa, S, pr, S, rank))
    else:
        print("%-14s %4d %5d %4d/%d %10s %10s %10s %4d/%d %4d/%d %5s" %
              (nm, L, len(cls), nulled, S, "--", "--", "--", pa, S, pr, S, rank))

tot_s = sum(x["starts"] for x in OUT)
print()
print("configurations %d, starts %d, nulled %d, pass absolute %d, pass relative %d"
      % (len(OUT), tot_s, sum(x["nulled"] for x in OUT),
         sum(x["pass_abs"] for x in OUT), sum(x["pass_rel"] for x in OUT)))
print("first-start rank among the eight:",
      {k: sum(1 for x in OUT if x["rank"] == k) for k in
       sorted({x["rank"] for x in OUT})})
json.dump(OUT, open('/home/claude/bitrad/starts2.json', 'w'))
print("saved starts2.json")
