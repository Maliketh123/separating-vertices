import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from fsum2 import (path, star, randg, adjacency, walk_sum, transfer, design,
                   residual)
from wlib import nwalks, cutverts, Lcover, pickL

print("=== random n=150, accuracy and separation ===")
n, e = randg(150, 300, 150)
s, t = 0, n-1
cand = [v for v in range(n) if v not in (s, t)]
L, W, cuts, dead = pickL(n, e, s, t, cand, lo=Lcover(n, e, s, t))
A = adjacency(n, e)
t0 = time.time(); tot, gap, th, R = design(A, L, s, t, cand, seed=0, restarts=4)
sec = time.time()-t0
hit = sum(cand[int(np.argmin(np.abs(R-residual(A, th, L, s, t, k))))] == k for k in cand)
print("   n=150 |E|=%d Lcover=%d L=%d walks=%s cuts=%d |T|=%.1e relgap=%.2e acc=%.0f%% design=%.2fs"
      % (len(e), Lcover(n, e, s, t), L, W, len(cuts), tot,
         gap/np.abs(R).max(), 100*hit/len(cand), sec))

print()
print("=== diamond at L=3: two walks, one monomial, no null ===")
n4 = 4; e4 = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
A4 = adjacency(n4, e4)
best = min(abs(walk_sum(transfer(A4, th), 3, 0, 3))
           for th in np.random.default_rng(0).uniform(0, 2*np.pi, (4000, 4)))
tot3, gap3, th3, R3 = design(A4, 3, 0, 3, [1, 2], seed=0, restarts=20)
print("   best |T| over 4000 random phase vectors: %.3f" % best)
print("   best |T| from the gradient design (20 restarts): %.3f" % tot3)
print("   (both walks carry the monomial z_u z_v z_t, so |T| = 2 for every choice)")

print()
print("=== the relation here against cospectral vertices ===")
def charpoly_del(n, edges, v):
    A = adjacency(n, edges)
    k = [i for i in range(n) if i != v]
    return np.round(np.sort(np.linalg.eigvalsh(A[np.ix_(k, k)])), 8)

print("   P8, interior vertices: all in one class here (all are s-t cut vertices)")
for v in (1, 2, 3):
    print("      spec(P8 - %d) = %s" % (v, charpoly_del(8, path(8)[1], v)))
print("   -> different spectra, so these vertices are not cospectral, yet the")
print("      reading cannot tell them apart.")
print()
ns, es = star(10)
s, t = 0, 9
cands = [v for v in range(ns) if v not in (s, t)]
Ls, Ws, cs, ds = pickL(ns, es, s, t, cands, lo=Lcover(ns, es, s, t))
As = adjacency(ns, es)
tots, gaps, ths, Rs = design(As, Ls, s, t, cands, seed=0, restarts=8)
hits = sum(cands[int(np.argmin(np.abs(Rs-residual(As, ths, Ls, s, t, k))))] == k
           for k in cands)
print("   Star 10, s = centre, t = one leaf: leaves 1..8 are pairwise cospectral")
print("      spec(S10 - 1) = %s" % charpoly_del(ns, es, 1))
print("      spec(S10 - 2) = %s" % charpoly_del(ns, es, 2))
print("   and interchanged by an automorphism fixing s and t, yet L=%d gives acc=%.0f%%"
      % (Ls, 100*hits/len(cands)))
