import sys, json
sys.path.insert(0,'/home/claude/bitrad')
import numpy as np
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, design, residual, dist)
from wlib import nwalks, cutverts, Lcover, classes, pickL, dist_without

# ---------- the table graphs ----------
G = [("Path 8", path(8)), ("Path 12", path(12)), ("Cycle C10", cycle(10)),
     ("Ladder k=5", ladder(5)), ("Ladder k=8", ladder(8)),
     ("Grid 3x4", grid(3, 4)), ("Grid 4x4", grid(4, 4)),
     ("Tree d=3 b=2", tree(3, 2)), ("Barbell k=4", barbell(4)),
     ("Barbell k=5", barbell(5)), ("Complete K6", complete(6)),
     ("Complete K8", complete(8)), ("Star 10", star(10)),
     ("Random n=16", randg(16, 32, 1)), ("Random n=24", randg(24, 48, 2)),
     ("Dense n=16", randg(16, 80, 3))]

print("%-14s %4s %6s %5s %5s %5s %10s %5s %5s %6s" %
      ("graph", "n", "Lcover", "L", "cuts", "dead", "walks", "cls", "pred", "meas"))
rows = []
for nm, (n, e) in G:
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    Lc = Lcover(n, e, s, t)
    L, W, cuts, dead = pickL(n, e, s, t, cand, lo=Lc)
    if L is None:
        print("%-14s  no admissible L at or above Lcover=%d" % (nm, Lc)); continue
    N, ncls = classes(n, e, s, t, L, cand)
    A = adjacency(n, e)
    tot, gap, th, R = design(A, L, s, t, cand, seed=0, restarts=8)
    hit = sum(cand[int(np.argmin(np.abs(R - residual(A, th, L, s, t, k))))] == k
              for k in cand)
    pred = ncls/len(cand); meas = hit/len(cand)
    print("%-14s %4d %6d %5d %5d %5d %10.3g %5d %4.0f%% %5.0f%%" %
          (nm, n, Lc, L, len(cuts), len(dead), float(W), ncls,
           100*pred, 100*meas))
    rows.append(dict(nm=nm, n=n, Lc=Lc, L=L, W=str(W), cuts=len(cuts),
                     dead=len(dead), cls=ncls, cand=len(cand),
                     pred=pred, meas=meas, tot=float(tot), gap=float(gap),
                     rel=float(gap/max(np.abs(R).max(), 1e-18))))

json.dump(rows, open('/home/claude/bitrad/audit1.json', 'w'))

# ---------- the single-walk obstruction on paths ----------
print()
print("Walk counts on P8 (s=0,t=7) by length -- a null needs at least two walks")
for L in range(7, 16):
    print("   L=%2d   walks=%d" % (L, nwalks(8, path(8)[1], 0, 7, L)))

# ---------- a graph with no admissible L: theta(3,10) ----------
print()
print("Theta graph: two internally disjoint s-t arcs of lengths 3 and 10")
n = 11
e = [(0, 1), (1, 2), (2, 10)]            # short arc, t = 10
prev = 0
for i in range(3, 12):
    nxt = i if i < 11 else 10
    e.append((prev, nxt) if prev != 0 else (0, 3))
    prev = nxt
e = [(0, 1), (1, 2), (2, 10)] + [(0, 3)] + [(i, i+1) for i in range(3, 9)] + [(9, 10), (8, 9)]
n = 11
s, t = 0, 10
cand = [v for v in range(n) if v not in (s, t)]
print("   edges:", e)
print("   d(s,t) =", dist(adjacency(n, e), s, t))
cuts = cutverts(n, e, s, t, cand)
print("   s-t cut vertices:", cuts)
for L in range(dist(adjacency(n, e), s, t), 16):
    W = nwalks(n, e, s, t, L)
    dead = [v for v in cand if nwalks(n, e, s, t, L, (v,)) == 0]
    print("   L=%2d  walks=%-8d dead=%s" % (L, W, dead))
