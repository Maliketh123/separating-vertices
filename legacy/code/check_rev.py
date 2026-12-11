"""Check the two new examples in the revised draft, and re-run the tables under
the acceptance rule the revised text describes:
  accept when |T| < 1e-10 and, if at least two walk-avoidance classes exist,
  the minimum residual distance BETWEEN classes exceeds 1e-3.
Also check candidate coverage (N_v < N for every candidate) explicitly.
"""
import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from scipy.optimize import minimize
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, transfer, walk_sum, residual,
                   total_and_grad)
from wlib import nwalks, cutverts, Lcover, dist_without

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
    return N, list(lab.values())

def design2(A, L, s, t, cand, cls, seed=0, restarts=8, min_gap=1e-3, tol=1e-10):
    """accept on |T| and on the between-class gap only"""
    n = A.shape[0]; rg = np.random.default_rng(seed)
    idx = {v: i for i, v in enumerate(cand)}
    def between(R):
        if len(cls) < 2: return np.inf
        g = np.inf
        for i, ci in enumerate(cls):
            for cj in cls[i+1:]:
                for u in ci:
                    for v in cj:
                        g = min(g, abs(R[idx[u]]-R[idx[v]]))
        return g
    best = None
    for r in range(restarts):
        th0 = rg.uniform(0, 2*np.pi, n)
        def f(th):
            tt, g = total_and_grad(A, th, L, s, t)
            return abs(tt)**2, 2*np.real(np.conj(tt)*g)
        res = minimize(f, th0, jac=True, method='L-BFGS-B',
                       options=dict(maxiter=4000, ftol=1e-18, gtol=1e-14))
        th = res.x
        tot = abs(walk_sum(transfer(A, th), L, s, t))
        R = np.array([residual(A, th, L, s, t, k) for k in cand])
        g = between(R)
        cand_tuple = (tot, g, th, R)
        if best is None or (tot < tol and g > best[1]) or (best[0] > tol and tot < best[0]):
            best = cand_tuple
        if tot < tol and (len(cls) < 2 or g > min_gap): break
    return best

def run(nm, n, edges, L=None, restarts=8, seed=0, verbose=True):
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    cuts = set(cutverts(n, edges, s, t, cand))
    Lc = Lcover(n, edges, s, t)
    if L is None:
        for L in range(Lc, 60):
            W = nwalks(n, edges, s, t, L)
            if W < 2: continue
            cov = all(nwalks(n, edges, s, t, L, (v,)) < W for v in cand)
            surv = all(nwalks(n, edges, s, t, L, (v,)) > 0 for v in cand if v not in cuts)
            if cov and surv: break
        else:
            return None
    W = nwalks(n, edges, s, t, L)
    N, cls = classmap(n, edges, s, t, L, cand)
    cov = all(N[v] < W for v in cand)
    surv = all(N[v] > 0 for v in cand if v not in cuts)
    A = adjacency(n, edges)
    t0 = time.time(); tot, g, th, R = design2(A, L, s, t, cand, cls, seed=seed,
                                              restarts=restarts); sec = time.time()-t0
    scale = max(float(np.abs(R).max()), 1e-18)
    hit = sum(cand[int(np.argmin(np.abs(R-residual(A, th, L, s, t, k))))] == k for k in cand)
    out = dict(nm=nm, n=n, E=len(edges), cand=len(cand), Lc=Lc, L=L, W=str(W),
               cuts=len(cuts), ncls=len(cls), cov=cov, surv=surv, tot=float(tot),
               gap=(None if g == np.inf else float(g)),
               rel=(None if g == np.inf else float(g/scale)),
               pred=len(cls)/len(cand), meas=hit/len(cand), sec=sec)
    if verbose:
        print("%-14s %4d %5d %4d %5d %4d %10s %10.1e %9s %5.0f%% %5.0f%% %s%s" %
              (nm, n, len(cand), L, len(cuts), len(cls), out["W"], tot,
               ("--" if out["rel"] is None else "%.2e" % out["rel"]),
               100*out["pred"], 100*out["meas"],
               "" if cov else " COVERAGE-FAIL", "" if surv else " SURVIVAL-FAIL"))
    return out

print("=== the two new examples in the revised draft ===")
# Example: two internally disjoint s-t paths of length 3
#   s=0, u=1, v=2, t=5 ; a=3, b=4
E1 = [(0, 1), (1, 2), (2, 5), (0, 3), (3, 4), (4, 5)]
r = run("parallel P3+P3", 6, E1, L=3, verbose=False)
print("   two disjoint length-3 paths, L=3: walks=%s sep=%d classes=%d pred=%.0f%% meas=%.0f%%"
      % (r["W"], r["cuts"], r["ncls"], 100*r["pred"], 100*r["meas"]))
_, cls1 = classmap(6, E1, 0, 5, 3, [1, 2, 3, 4])
print("   classes:", cls1, " coverage:", r["cov"], " survival:", r["surv"])

# Example: two triangles sharing x.  s=0, a=1, x=2, b=3, t=4
E2 = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)]
r2 = run("two triangles", 5, E2, L=3, verbose=False)
print("   two triangles sharing x, L=3: walks=%s sep=%d classes=%d pred=%.0f%% meas=%.0f%%"
      % (r2["W"], r2["cuts"], r2["ncls"], 100*r2["pred"], 100*r2["meas"]))
_, cls2 = classmap(5, E2, 0, 4, 3, [1, 2, 3])
print("   classes:", cls2, " coverage:", r2["cov"], " survival:", r2["surv"])
A2 = adjacency(5, E2)
th2 = np.array([0.0, 0.0, 0.0, np.pi, 0.0])     # z_a = -z_b
print("   theta=(0,0,0,pi,0): |T|=%.1e  R(a)=%s R(x)=%s R(b)=%s"
      % (abs(walk_sum(transfer(A2, th2), 3, 0, 4)),
         np.round(residual(A2, th2, 3, 0, 4, 1), 12),
         np.round(residual(A2, th2, 3, 0, 4, 2), 12),
         np.round(residual(A2, th2, 3, 0, 4, 3), 12)))

print()
print("=== Table 1 under the between-class acceptance rule, with coverage checked ===")
print("%-14s %4s %5s %4s %5s %4s %10s %10s %9s %6s %6s" %
      ("graph", "n", "cand", "L", "sep", "cls", "walks", "|T|", "relgap", "pred", "meas"))
T1 = [("Path 8", path(8)), ("Path 12", path(12)), ("Cycle C10", cycle(10)),
      ("Ladder k=5", ladder(5)), ("Ladder k=8", ladder(8)),
      ("Grid 3x4", grid(3, 4)), ("Grid 4x4", grid(4, 4)),
      ("Tree d=3 b=2", tree(3, 2)), ("Barbell k=4", barbell(4)),
      ("Barbell k=5", barbell(5)), ("Complete K6", complete(6)),
      ("Complete K8", complete(8)), ("Star 10", star(10)),
      ("Random n=16", randg(16, 32, 1)), ("Random n=24", randg(24, 48, 2)),
      ("Dense n=16", randg(16, 80, 3))]
R1 = [run(nm, n, e) for nm, (n, e) in T1]

print()
print("=== Table 2 under the same rule ===")
print("%-14s %4s %5s %4s %5s %4s %10s %10s %9s %6s %6s" %
      ("graph", "n", "cand", "L", "sep", "cls", "walks", "|T|", "relgap", "pred", "meas"))
T2 = [("Grid 3x4", grid(3, 4)), ("Grid 3x8", grid(3, 8)), ("Grid 3x12", grid(3, 12)),
      ("Grid 3x16", grid(3, 16)), ("Grid 3x26", grid(3, 26))] + \
     [("Random n=%d" % k, randg(k, 2*k, k)) for k in (20, 30, 40, 60, 80, 100, 150)]
R2 = [run(nm, n, e, restarts=4) for nm, (n, e) in T2]

json.dump(dict(T1=R1, T2=R2), open('/home/claude/bitrad/rev1.json', 'w'))
print("\nsaved rev1.json")
