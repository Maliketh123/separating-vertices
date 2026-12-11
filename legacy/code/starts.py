"""Two things the review asks for.

 (A) The gap distribution over several starts, rather than one accepted solve
     per graph: for each graph, eight independent starts, recording for each
     whether it reached the null and what between-class separation it gave.
 (B) An additive noise model at the scale of the largest residual, beside the
     multiplicative one.
"""
import sys, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from scipy.optimize import minimize
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, transfer, walk_sum, residual,
                   total_and_grad)
from wlib import nwalks, cutverts, Lcover

TOL, MINGAP = 1e-10, 1e-3

def classmap(n, edges, s, t, L, cand):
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

def pickL(n, edges, s, t, cand):
    cuts = set(cutverts(n, edges, s, t, cand))
    for L in range(Lcover(n, edges, s, t), 60):
        W = nwalks(n, edges, s, t, L)
        if W < 2: continue
        Nv = {v: nwalks(n, edges, s, t, L, (v,)) for v in cand}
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
      ("Grid 3x26", grid(3, 26)),
      ("Random n=40", randg(40, 80, 40)), ("Random n=80", randg(80, 160, 80)),
      ("Random n=100", randg(100, 200, 100))]

STARTS = 8
print("=== (A) eight independent starts per graph ===")
print("%-14s %4s %5s %7s %11s %11s %11s %8s" %
      ("graph", "L", "cls", "nulled", "min relgap", "med relgap", "max relgap", "pass"))
A_OUT = []
for nm, (n, e) in GR:
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W, cuts = pickL(n, e, s, t, cand)
    cls = classmap(n, e, s, t, L, cand)
    A = adjacency(n, e); rg = np.random.default_rng(0)
    nulled = 0; rels = []; passed = 0
    for r in range(STARTS):
        th = solve(A, L, s, t, rg.uniform(0, 2*np.pi, n))
        tot = abs(walk_sum(transfer(A, th), L, s, t))
        if tot >= TOL: continue
        nulled += 1
        R = np.array([residual(A, th, L, s, t, k) for k in cand])
        g = between(R, cand, cls)
        if g is None:
            passed += 1; continue           # single class: null criterion only
        rels.append(g/max(float(np.abs(R).max()), 1e-18))
        if g > MINGAP: passed += 1
    row = dict(nm=nm, n=n, L=L, cls=len(cls), cand=len(cand), nulled=nulled,
               passed=passed, starts=STARTS,
               rels=sorted(rels) if rels else None)
    A_OUT.append(row)
    if rels:
        print("%-14s %4d %5d %4d/%d %11.2e %11.2e %11.2e %6d/%d" %
              (nm, L, len(cls), nulled, STARTS, min(rels), float(np.median(rels)),
               max(rels), passed, STARTS))
    else:
        print("%-14s %4d %5d %4d/%d %11s %11s %11s %6d/%d" %
              (nm, L, len(cls), nulled, STARTS, "--", "--", "--", passed, STARTS))

print()
print("=== (B) additive noise: R -> R + eps*|R|max*(g1 + i g2), 200 trials ===")
EPS = (1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1)
print("%-14s %s" % ("graph", " ".join("%7.0e" % x for x in EPS)))
B_OUT = {}
for nm, (n, e) in [("Grid 3x6", grid(3, 6)), ("Ladder k=6", ladder(6)),
                   ("Random n=24", randg(24, 48, 24)), ("Random n=60", randg(60, 120, 60))]:
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W, cuts = pickL(n, e, s, t, cand)
    cls = classmap(n, e, s, t, L, cand)
    A = adjacency(n, e); rg = np.random.default_rng(0)
    best = None
    for r in range(6):
        th = solve(A, L, s, t, rg.uniform(0, 2*np.pi, n))
        tot = abs(walk_sum(transfer(A, th), L, s, t))
        R = np.array([residual(A, th, L, s, t, k) for k in cand])
        g = between(R, cand, cls)
        if tot < TOL and (g is None or g > MINGAP): best = R; break
    R = best
    scale = float(np.abs(R).max())
    rg = np.random.default_rng(0); row = []
    for eps in EPS:
        hit = 0
        for _ in range(200):
            for i, k in enumerate(cand):
                Ro = R[i] + eps*scale*(rg.normal()+1j*rg.normal())
                hit += (cand[int(np.argmin(np.abs(R-Ro)))] == k)
        row.append(100*hit/(200*len(cand)))
    B_OUT[nm] = row
    print("%-14s %s" % (nm, " ".join("%6.1f%%" % x for x in row)))

json.dump(dict(starts=A_OUT, additive=B_OUT, eps=list(EPS)),
          open('/home/claude/bitrad/starts.json', 'w'))
print("\nsaved starts.json")
