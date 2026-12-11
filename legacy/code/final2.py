import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, walk_sum, transfer, design, residual, dist)
from wlib import nwalks, cutverts, Lcover, pickL, dist_without

J = json.load(open('/home/claude/bitrad/final1.json'))
print("Lcover vs chosen L")
for x in J["T1"]+J["T2"]:
    print("   %-14s Lcover=%-3d L=%-3d walks=%s" % (x["nm"], x["Lc"], x["L"], x["W"]))

def prep(n, e, restarts=6, seed=0):
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W, cuts, dead = pickL(n, e, s, t, cand, lo=Lcover(n, e, s, t))
    A = adjacency(n, e)
    tot, gap, th, R = design(A, L, s, t, cand, seed=seed, restarts=restarts)
    return A, L, s, t, cand, th, R

print()
print("=== noise on the reading:  R_obs = R*(1 + eps*(g1 + i g2)), g ~ N(0,1) ===")
EPS = (1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1)
TR = 200
print("%-14s %s" % ("graph", " ".join("%7.0e" % e for e in EPS)))
NOISE = {}
for nm, (n, e) in [("Grid 3x6", grid(3, 6)), ("Ladder k=6", ladder(6)),
                   ("Random n=24", randg(24, 48, 24)), ("Random n=60", randg(60, 120, 60))]:
    A, L, s, t, cand, th, R = prep(n, e)
    rg = np.random.default_rng(0); out = []
    for eps in EPS:
        hit = 0
        for _ in range(TR):
            for i, k in enumerate(cand):
                Ro = R[i]*(1+eps*(rg.normal()+1j*rg.normal()))
                hit += (cand[int(np.argmin(np.abs(R-Ro)))] == k)
        out.append(100*hit/(TR*len(cand)))
    NOISE[nm] = out
    print("%-14s %s" % (nm, " ".join("%6.0f%%" % x for x in out)))

print()
print("=== accuracy against the walk length (L_rule + d) ===")
print("%-14s %5s %s" % ("graph", "L", " ".join("%7s" % ("%+d" % d) for d in (-4, -2, -1, 0, 1, 2, 4))))
LSENS = {}
for nm, (n, e) in [("Grid 3x5", grid(3, 5)), ("Random n=20", randg(20, 40, 20)),
                   ("Ladder k=5", ladder(5))]:
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    Lr, _, _, _ = pickL(n, e, s, t, cand, lo=Lcover(n, e, s, t))
    A = adjacency(n, e); out = []
    for d in (-4, -2, -1, 0, 1, 2, 4):
        L = Lr+d
        if L < 1 or nwalks(n, e, s, t, L) < 2: out.append(None); continue
        tot, gap, th, R = design(A, L, s, t, cand, seed=0, restarts=4)
        hit = sum(cand[int(np.argmin(np.abs(R-residual(A, th, L, s, t, k))))] == k
                  for k in cand)
        out.append(100*hit/len(cand))
    LSENS[nm] = (Lr, out)
    print("%-14s %5d %s" % (nm, Lr, " ".join("     --" if x is None else "%6.0f%%" % x
                                             for x in out)))

print()
print("=== cost ===")
print("%-14s %5s %5s %4s %12s %12s %10s" %
      ("graph", "n", "|E|", "L", "design (s)", "table (s)", "read (ms)"))
COST = []
for k in (16, 20, 40, 60, 100, 150):
    n, e = randg(k, 3*k, k)
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, _, _, _ = pickL(n, e, s, t, cand, lo=Lcover(n, e, s, t))
    A = adjacency(n, e)
    t0 = time.time(); design(A, L, s, t, cand, seed=0, restarts=2); td = time.time()-t0
    tot, gap, th, R = design(A, L, s, t, cand, seed=0, restarts=2)
    t0 = time.time(); [residual(A, th, L, s, t, v) for v in cand]; tt = time.time()-t0
    t0 = time.time()
    for _ in range(200): residual(A, th, L, s, t, cand[0])
    tq = (time.time()-t0)/200*1000
    COST.append((n, len(e), L, td, tt, tq, 2*len(e)*L/n))
    print("%-14s %5d %5d %4d %12.3f %12.3f %10.3f" %
          ("Random n=%d" % k, n, len(e), L, td, tt, tq))
print("   2|E|L/n :", " ".join("%.1f" % c[6] for c in COST))

print()
print("=== worked example: diamond  (s,u,v,t;  su sv ut vt uv) ===")
n = 4; e = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
s, t = 0, 3
for L in (2, 3, 4):
    print("   L=%d  walks=%d" % (L, nwalks(n, e, s, t, L)))
A = adjacency(n, e)
th = np.array([0.0, 0.0, np.pi, 0.0])
print("   theta = (0, 0, pi, 0):  T = %.1e" % abs(walk_sum(transfer(A, th), 2, s, t)))
for v in (1, 2):
    print("   R(%d) = %s" % (v, np.round(residual(A, th, 2, s, t, v), 12)))

print()
print("=== theta(3,8): two internally disjoint arcs, lengths 3 and 8 ===")
n = 11
e = [(0, 1), (1, 2), (2, 10)] + [(0, 3)] + [(i, i+1) for i in range(3, 9)] + [(9, 10)]
s, t = 0, 10
cand = [v for v in range(n) if v not in (s, t)]
print("   cut vertices:", cutverts(n, e, s, t, cand))
print("   d(G-v)(s,t):", {v: dist_without(n, e, s, t, v) for v in cand})
for L in range(3, 15):
    W = nwalks(n, e, s, t, L)
    dead = [v for v in cand if nwalks(n, e, s, t, L, (v,)) == 0]
    print("   L=%2d  walks=%-7d dead=%s" % (L, W, dead))

print()
print("=== bipartite sufficiency check:  L_rule >= max_{v non-cut} d_{G-v}(s,t)? ===")
for nm, (n, e) in [("Path 8", path(8)), ("Cycle C10", cycle(10)), ("Ladder k=5", ladder(5)),
                   ("Ladder k=8", ladder(8)), ("Grid 3x4", grid(3, 4)), ("Grid 4x4", grid(4, 4)),
                   ("Tree d=3 b=2", tree(3, 2)), ("Star 10", star(10)), ("Grid 3x26", grid(3, 26))]:
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, _, cuts, _ = pickL(n, e, s, t, cand, lo=Lcover(n, e, s, t))
    dd = [dist_without(n, e, s, t, v) for v in cand if v not in cuts]
    m = max(dd) if dd else 0
    print("   %-14s L=%-3d max d_{G-v}=%-3d  %s" % (nm, L, m, "ok" if L >= m else "FAILS"))

json.dump(dict(noise=NOISE, eps=list(EPS), trials=TR, lsens=LSENS,
               cost=[list(c) for c in COST]),
          open('/home/claude/bitrad/final2.json', 'w'))
print("\nsaved final2.json")
