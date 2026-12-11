"""Items the reviewer asked to be checked numerically.

 (9)  recompute every accepted null at 50 decimal digits
 (10) absolute between-class gap and its normalising denominator, per graph
 (12) per-graph noise accuracy, with the seed and the tie rule stated
 (14) a named derivative-free baseline, run from the same starts
 (16) cost of one residual against the cost of the whole candidate table
"""
import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
import mpmath as mp
from scipy.optimize import minimize
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, transfer, walk_sum, residual,
                   total_and_grad)
from wlib import nwalks, cutverts, Lcover

TOL, MINGAP = 1e-10, 1e-3
mp.mp.dps = 50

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

def mp_walk_sum(edges, n, theta, L, s, t, block=()):
    """exact-as-wanted evaluation of the same sum at 50 decimal digits"""
    b = set(block)
    z = [mp.expjpi(mp.mpf(float(th))/mp.pi) for th in theta]   # e^{i theta}
    adj = [[] for _ in range(n)]
    for a, c in edges:
        if a in b or c in b: continue
        adj[a].append(c); adj[c].append(a)
    v = [mp.mpc(0)]*n; v[s] = mp.mpc(1)
    for _ in range(L):
        w = [mp.mpc(0)]*n
        for u in range(n):
            if v[u] != 0:
                for x in adj[u]: w[x] += v[u]*z[x]
        v = w
    return v[t]

def design(A, L, s, t, cand, cls, seed=0, restarts=8):
    n = A.shape[0]; rg = np.random.default_rng(seed)
    idx = {v: i for i, v in enumerate(cand)}
    def between(R):
        if len(cls) < 2: return np.inf
        g = np.inf
        for i, ci in enumerate(cls):
            for cj in cls[i+1:]:
                for u in ci:
                    for v in cj: g = min(g, abs(R[idx[u]]-R[idx[v]]))
        return g
    best = None
    for r in range(restarts):
        th0 = rg.uniform(0, 2*np.pi, n)
        def f(th):
            tt, g = total_and_grad(A, th, L, s, t)
            return abs(tt)**2, 2*np.real(np.conj(tt)*g)
        th = minimize(f, th0, jac=True, method='L-BFGS-B',
                      options=dict(maxiter=4000, ftol=1e-18, gtol=1e-14)).x
        tot = abs(walk_sum(transfer(A, th), L, s, t))
        R = np.array([residual(A, th, L, s, t, k) for k in cand])
        g = between(R)
        if best is None or (tot < TOL and g > best[1]) or (best[0] > TOL and tot < best[0]):
            best = (tot, g, th, R)
        if tot < TOL and (len(cls) < 2 or g > MINGAP): break
    return best

GR = [("Path 8", path(8)), ("Path 12", path(12)), ("Cycle C10", cycle(10)),
      ("Ladder k=5", ladder(5)), ("Ladder k=8", ladder(8)),
      ("Grid 3x4", grid(3, 4)), ("Grid 4x4", grid(4, 4)),
      ("Tree d=3 b=2", tree(3, 2)), ("Barbell k=4", barbell(4)),
      ("Barbell k=5", barbell(5)), ("Complete K6", complete(6)),
      ("Complete K8", complete(8)), ("Star 10", star(10)),
      ("Random n=16", randg(16, 32, 1)), ("Random n=24", randg(24, 48, 2)),
      ("Dense n=16", randg(16, 80, 3))]
SC = [("Grid 3x4", grid(3, 4)), ("Grid 3x8", grid(3, 8)), ("Grid 3x12", grid(3, 12)),
      ("Grid 3x16", grid(3, 16)), ("Grid 3x26", grid(3, 26))] + \
     [("Random n=%d" % k, randg(k, 2*k, k)) for k in (20, 30, 40, 60, 80, 100, 150)]

print("=== (9) and (10): nulls at 50 digits, absolute gap and its denominator ===")
print("%-14s %4s %12s %12s %11s %11s" %
      ("graph", "L", "|T| double", "|T| 50-dig", "abs gap", "max|R|"))
OUT = []
for tag, tab, rs in (("T1", GR, 8), ("T2", SC, 4)):
    for nm, (n, e) in tab:
        s, t = 0, n-1
        cand = [v for v in range(n) if v not in (s, t)]
        L, W, cuts = pickL(n, e, s, t, cand)
        cls = classmap(n, e, s, t, L, cand)
        A = adjacency(n, e)
        tot, g, th, R = design(A, L, s, t, cand, cls, restarts=rs)
        hp = abs(mp_walk_sum(e, n, th, L, s, t)) if n <= 100 else None
        den = float(np.abs(R).max())
        OUT.append(dict(tab=tag, nm=nm, n=n, L=L, tot=float(tot),
                        hp=(None if hp is None else float(hp)),
                        absgap=(None if g == np.inf else float(g)), den=den,
                        rel=(None if g == np.inf else float(g)/den)))
        print("%-14s %4d %12.2e %12s %11s %11.4f" %
              ("%s %s" % (tag, nm), L, tot,
               "--" if hp is None else "%.2e" % hp,
               "--" if g == np.inf else "%.3e" % g, den))

print()
print("=== (12) noise per graph: R -> R(1+eps(g1+i g2)), g ~ N(0,1), seed 0, 200 trials ===")
print("    ties: the nearest stored value is taken, and numpy argmin returns the")
print("    first index on an exact tie, so one member of a shared class is credited.")
EPS = (1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1)
print("%-14s %s" % ("graph", " ".join("%7.0e" % x for x in EPS)))
NOISE = {}
for nm, (n, e) in [("Grid 3x6", grid(3, 6)), ("Ladder k=6", ladder(6)),
                   ("Random n=24", randg(24, 48, 24)), ("Random n=60", randg(60, 120, 60))]:
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W, cuts = pickL(n, e, s, t, cand)
    cls = classmap(n, e, s, t, L, cand)
    A = adjacency(n, e)
    tot, g, th, R = design(A, L, s, t, cand, cls, restarts=6)
    rg = np.random.default_rng(0); row = []
    for eps in EPS:
        hit = 0
        for _ in range(200):
            for i, k in enumerate(cand):
                Ro = R[i]*(1+eps*(rg.normal()+1j*rg.normal()))
                hit += (cand[int(np.argmin(np.abs(R-Ro)))] == k)
        row.append(100*hit/(200*len(cand)))
    NOISE[nm] = row
    print("%-14s %s" % (nm, " ".join("%6.1f%%" % x for x in row)))

print()
print("=== (14) derivative-free baseline: Nelder-Mead, same starts, same budget ===")
print("%-14s %4s %12s %12s" % ("graph", "L", "L-BFGS-B |T|", "Nelder-Mead |T|"))
NM = []
for nm, (n, e) in GR[:8]:
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W, cuts = pickL(n, e, s, t, cand)
    A = adjacency(n, e); rg = np.random.default_rng(0)
    bg, bn = np.inf, np.inf
    for r in range(8):
        th0 = rg.uniform(0, 2*np.pi, n)
        def f0(th): return abs(walk_sum(transfer(A, th), L, s, t))**2
        def f1(th):
            tt, gg = total_and_grad(A, th, L, s, t)
            return abs(tt)**2, 2*np.real(np.conj(tt)*gg)
        g1 = minimize(f1, th0, jac=True, method='L-BFGS-B',
                      options=dict(maxiter=4000, ftol=1e-18, gtol=1e-14)).x
        g0 = minimize(f0, th0, method='Nelder-Mead',
                      options=dict(maxiter=4000, maxfev=20000,
                                   xatol=1e-12, fatol=1e-18)).x
        bg = min(bg, abs(walk_sum(transfer(A, g1), L, s, t)))
        bn = min(bn, abs(walk_sum(transfer(A, g0), L, s, t)))
    NM.append((nm, L, float(bg), float(bn)))
    print("%-14s %4d %12.2e %12.2e" % (nm, L, bg, bn))

print()
print("=== (16) one residual against the whole candidate table ===")
print("%-14s %5s %5s %4s %13s %13s %8s" %
      ("graph", "n", "|E|", "L", "one read (ms)", "table (ms)", "ratio"))
COST = []
for k in (16, 20, 40, 60, 100, 150):
    n, e = randg(k, 3*k, k)
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W, cuts = pickL(n, e, s, t, cand)
    cls = classmap(n, e, s, t, L, cand)
    A = adjacency(n, e)
    tot, g, th, R = design(A, L, s, t, cand, cls, restarts=2)
    reps = 200
    t0 = time.time()
    for _ in range(reps): residual(A, th, L, s, t, cand[0])
    tq = (time.time()-t0)/reps*1000
    t0 = time.time()
    for _ in range(5): [residual(A, th, L, s, t, v) for v in cand]
    tt = (time.time()-t0)/5*1000
    COST.append((n, len(e), L, tq, tt))
    print("%-14s %5d %5d %4d %13.4f %13.3f %8.1f" %
          ("Random n=%d" % k, n, len(e), L, tq, tt, tt/tq))

json.dump(dict(nulls=OUT, noise=NOISE, eps=list(EPS), nm=NM,
               cost=[list(c) for c in COST]),
          open('/home/claude/bitrad/extra.json', 'w'))
print("\nsaved extra.json")
