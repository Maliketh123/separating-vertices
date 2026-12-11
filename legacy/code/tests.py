"""Full test suite for the Feynman-sum search."""
import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from fsum2 import *

RES = {}

def bench(nm, n, edges, Ltarget, s=None, t=None, seed=0, restarts=8):
    A = adjacency(n, edges)
    s = 0 if s is None else s
    t = n-1 if t is None else t
    L = pick_L(A, s, t, Ltarget)
    if L is None: return None
    nodes = [v for v in range(n) if v not in (s, t)]
    t0 = time.time()
    tot, gap, th, R = design(A, L, s, t, nodes, seed=seed, restarts=restarts)
    tdesign = time.time()-t0
    hit = sum(nodes[localise(R, residual(A, th, L, s, t, k))] == k for k in nodes)
    W = abs(walk_sum(adjacency(n, edges).astype(complex), L, s, t))
    return dict(nm=nm, n=n, E=len(edges), L=L, W=float(W), tot=float(tot),
                gap=float(gap), scale=float(np.abs(R).max()),
                rel=float(gap/max(np.abs(R).max(), 1e-18)),
                acc=hit/len(nodes), nodes=len(nodes), sec=tdesign, theta=th, R=R, A=A, s=s, t=t)

# ---------------- T1: families ----------------
print("=== T1  graph families: null quality and localisation ===")
print("%-15s %4s %4s %4s %10s %10s %9s %9s %6s %6s" %
      ("graph", "n", "|E|", "L", "walks", "|total|", "min gap", "gap/|R|", "acc", "s"))
T1 = []
cases = [("path 10", *path(10), 9), ("path 16", *path(16), 15),
         ("cycle C10", *cycle(10), 10), ("cycle C16", *cycle(16), 16),
         ("ladder k=5", *ladder(5), 9), ("ladder k=8", *ladder(8), 15),
         ("grid 3x4", *grid(3, 4), 7), ("grid 4x4", *grid(4, 4), 8),
         ("grid 3x7", *grid(3, 7), 10), ("tree d=3 b=2", *tree(3, 2), 6),
         ("star 10", *star(10), 4), ("complete K6", *complete(6), 5),
         ("complete K8", *complete(8), 5), ("barbell k=5", *barbell(5), 7),
         ("random n=14", *randg(14, 26, 1), 7), ("random n=18", *randg(18, 34, 2), 7),
         ("random n=22", *randg(22, 44, 3), 7), ("dense n=14", *randg(14, 60, 4), 5)]
for nm, n, e, Lt in cases:
    r = bench(nm, n, e, Lt)
    if r is None: print("%-15s  no valid L" % nm); continue
    T1.append({k: v for k, v in r.items() if k not in ("theta", "R", "A")})
    print("%-15s %4d %4d %4d %10.3g %10.2e %9.3f %9.2e %5.0f%% %5.1fs" %
          (r["nm"], r["n"], r["E"], r["L"], r["W"], r["tot"], r["gap"], r["rel"],
           100*r["acc"], r["sec"]))

# ---------------- T2: scaling ----------------
print()
print("=== T2  scaling in n ===")
print("%-15s %4s %4s %10s %10s %9s %6s %7s" % ("graph", "n", "L", "walks", "|total|", "gap/|R|", "acc", "design"))
T2 = []
for c in (4, 6, 8, 10, 12, 16, 20):
    n, e = grid(3, c); r = bench("grid 3x%d" % c, n, e, 3+c, restarts=5)
    if r: T2.append({k: v for k, v in r.items() if k not in ("theta","R","A")}); print(
        "%-15s %4d %4d %10.3g %10.2e %9.2e %5.0f%% %6.1fs" %
        (r["nm"], r["n"], r["L"], r["W"], r["tot"], r["rel"], 100*r["acc"], r["sec"]))
for n in (20, 30, 40, 60, 80):
    nn, e = randg(n, 2*n, n); r = bench("random n=%d" % n, nn, e, 7, restarts=5)
    if r: T2.append({k: v for k, v in r.items() if k not in ("theta","R","A")}); print(
        "%-15s %4d %4d %10.3g %10.2e %9.2e %5.0f%% %6.1fs" %
        (r["nm"], r["n"], r["L"], r["W"], r["tot"], r["rel"], 100*r["acc"], r["sec"]))

json.dump(dict(T1=T1, T2=T2), open('/home/claude/bitrad/res12.json', 'w'), default=float)
print("\nsaved T1/T2")
