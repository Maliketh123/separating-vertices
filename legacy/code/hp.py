"""50-digit recomputation of the large-n nulls.

For each large configuration the first start is regenerated from the same seed,
and the walk sum at those exact phases is evaluated again in 50-digit arithmetic.
If the two agree, the double-precision value is a cancellation and not rounding.
The scale against which to judge it is the largest intermediate magnitude reached
during the propagation, since that is what sets the rounding floor.
"""
import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
import mpmath as mp
from large import (randg, grid, spadj, adjlist, nwalks, bfs, cutverts,
                   transfer, wsum, solve, TOL)

mp.mp.dps = 50

def pickL(g, n, s, t, cand):
    ds, dt = bfs(g, n, s), bfs(g, n, t)
    Lcov = max(ds[v]+dt[v] for v in range(n) if ds[v] >= 0 and dt[v] >= 0)
    cuts = set(cutverts(g, n, s, t, cand))
    for Ltry in range(Lcov, Lcov+6):
        W = nwalks(g, n, s, t, Ltry)
        if W < 2: continue
        Nv = {v: nwalks(g, n, s, t, Ltry, (v,)) for v in cand}
        if all(Nv[v] < W for v in cand) and all(Nv[v] > 0 for v in cand if v not in cuts):
            return Ltry, W
    return None, None

def hp_sum(g, n, theta, L, s, t):
    """exact-as-wanted walk sum, and the largest intermediate magnitude"""
    z = [mp.exp(mp.mpc(0, 1)*mp.mpf(float(th))) for th in theta]
    v = [mp.mpc(0)]*n; v[s] = mp.mpc(1)
    peak = mp.mpf(1)
    for _ in range(L):
        w = [mp.mpc(0)]*n
        for u in range(n):
            vu = v[u]
            if vu != 0:
                for x in g[u]: w[x] += vu*z[x]
        v = w
        m = max(abs(x) for x in v)
        if m > peak: peak = m
    return v[t], peak

CASES = ([("Random n=%d" % k, randg(k, 2*k, k), 0) for k in (100, 200, 400, 800, 1600)]
         + [("Grid 3x%d" % c, grid(3, c), 0) for c in (20, 40, 80)])

print("%-15s %5s %4s %12s %12s %10s %9s" %
      ("graph", "n", "L", "|T| double", "|T| 50-dig", "peak", "ratio"))
OUT = []
for nm, (n, e), sd in CASES:
    g = adjlist(n, e); s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W = pickL(g, n, s, t, cand)
    A = spadj(n, e); rg = np.random.default_rng(sd)
    th = solve(A, L, s, t, rg.uniform(0, 2*np.pi, n))
    dbl = abs(wsum(transfer(A, th), L, s, t))
    t0 = time.time(); hp, peak = hp_sum(g, n, th, L, s, t); el = time.time()-t0
    hpv = float(abs(hp)); pk = float(peak)
    OUT.append(dict(nm=nm, n=n, L=L, W=str(W), dbl=float(dbl), hp=hpv, peak=pk,
                    ratio=hpv/max(float(dbl), 1e-300), sec=el))
    json.dump(OUT, open('/home/claude/bitrad/hp.json', 'w'))
    print("%-15s %5d %4d %12.3e %12.3e %10.2e %9.2f   (%.0fs)" %
          (nm, n, L, dbl, hpv, pk, hpv/max(float(dbl), 1e-300), el))

print()
print("double-precision rounding floor is of order eps*peak =")
for r in OUT:
    print("   %-15s eps*peak = %.2e   |T| double = %.2e   |T| 50-dig = %.2e  %s"
          % (r["nm"], 2.22e-16*r["peak"], r["dbl"], r["hp"],
             "CONSISTENT" if r["hp"] <= 10*max(r["dbl"], 2.22e-16*r["peak"])
             else "MISMATCH"))
print("\nsaved hp.json")
