"""Optimisation statistics, and an unfiltered measurement.

For each graph, every restart is recorded: whether it reached the null, the
between-class gap it produced, and the accuracy it would give.  Two numbers are
then reported.

  filtered   accuracy at the solve the acceptance rule keeps
  unfiltered accuracy at the FIRST restart that reached |T| < 1e-10, with no
             separation test applied at all

The unfiltered number does not condition on separation, so it is not circular.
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

def trial(A, L, s, t, cand, cls, th):
    idx = {v: i for i, v in enumerate(cand)}
    R = np.array([residual(A, th, L, s, t, k) for k in cand])
    g = np.inf
    for i, ci in enumerate(cls):
        for cj in cls[i+1:]:
            for u in ci:
                for v in cj:
                    g = min(g, abs(R[idx[u]]-R[idx[v]]))
    hit = sum(cand[int(np.argmin(np.abs(R-residual(A, th, L, s, t, k))))] == k
              for k in cand)
    return R, g, hit/len(cand)

def run(nm, n, edges, restarts, seed=0):
    s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    L, W, cuts = pickL(n, edges, s, t, cand)
    cls = classmap(n, edges, s, t, L, cand)
    A = adjacency(n, edges); rg = np.random.default_rng(seed)
    attempts = 0; nulls = 0; accepted = None; firstnull = None; log = []
    for r in range(restarts):
        attempts += 1
        th0 = rg.uniform(0, 2*np.pi, n)
        def f(th):
            tt, g = total_and_grad(A, th, L, s, t)
            return abs(tt)**2, 2*np.real(np.conj(tt)*g)
        th = minimize(f, th0, jac=True, method='L-BFGS-B',
                      options=dict(maxiter=4000, ftol=1e-18, gtol=1e-14)).x
        tot = abs(walk_sum(transfer(A, th), L, s, t))
        R, g, acc = trial(A, L, s, t, cand, cls, th)
        ok = tot < TOL
        if ok: nulls += 1
        if ok and firstnull is None: firstnull = (tot, g, acc)
        log.append(dict(tot=float(tot), gap=(None if g == np.inf else float(g)),
                        acc=acc, null=bool(ok)))
        if ok and (len(cls) < 2 or g > MINGAP):
            accepted = (tot, g, acc); break
    exhausted = accepted is None
    if accepted is None:               # keep the best null seen, as the code does
        best = min((x for x in log if x["null"]), key=lambda x: x["tot"], default=None)
        accepted = (best["tot"], np.inf if best["gap"] is None else best["gap"],
                    best["acc"]) if best else (None, None, None)
    return dict(nm=nm, n=n, L=L, cand=len(cand), ncls=len(cls), cuts=len(cuts),
                attempts=attempts, nulls=nulls, exhausted=exhausted,
                pred=len(cls)/len(cand),
                acc_filtered=accepted[2],
                acc_first=(None if firstnull is None else firstnull[2]),
                tot_first=(None if firstnull is None else float(firstnull[0])),
                gap_first=(None if firstnull is None or firstnull[1] == np.inf
                           else float(firstnull[1])),
                log=log)

T1 = [("Path 8", path(8)), ("Path 12", path(12)), ("Cycle C10", cycle(10)),
      ("Ladder k=5", ladder(5)), ("Ladder k=8", ladder(8)),
      ("Grid 3x4", grid(3, 4)), ("Grid 4x4", grid(4, 4)),
      ("Tree d=3 b=2", tree(3, 2)), ("Barbell k=4", barbell(4)),
      ("Barbell k=5", barbell(5)), ("Complete K6", complete(6)),
      ("Complete K8", complete(8)), ("Star 10", star(10)),
      ("Random n=16", randg(16, 32, 1)), ("Random n=24", randg(24, 48, 2)),
      ("Dense n=16", randg(16, 80, 3))]
T2 = [("Grid 3x4", grid(3, 4)), ("Grid 3x8", grid(3, 8)), ("Grid 3x12", grid(3, 12)),
      ("Grid 3x16", grid(3, 16)), ("Grid 3x26", grid(3, 26))] + \
     [("Random n=%d" % k, randg(k, 2*k, k)) for k in (20, 30, 40, 60, 80, 100, 150)]

HDR = "%-14s %4s %5s %5s %9s %7s %9s %9s %9s"
print("=== restart statistics and the unfiltered measurement ===")
print(HDR % ("graph", "L", "cls", "pred", "attempts", "nulls", "exhausted",
             "acc 1st", "acc kept"))
OUT = []
for tag, tab, rs in (("T1", T1, 8), ("T2", T2, 4)):
    for nm, (n, e) in tab:
        r = run(nm, n, e, rs); r["tab"] = tag; OUT.append(r)
        print(HDR % (("%s %s" % (tag, nm))[:14], r["L"], r["ncls"],
                     "%.0f%%" % (100*r["pred"]), "%d/%d" % (r["attempts"], rs),
                     r["nulls"], "yes" if r["exhausted"] else "no",
                     "--" if r["acc_first"] is None else "%.0f%%" % (100*r["acc_first"]),
                     "%.0f%%" % (100*r["acc_filtered"])))

A = sum(x["attempts"] for x in OUT); N = sum(x["nulls"] for x in OUT)
ex = [x["nm"] for x in OUT if x["exhausted"]]
mis1 = [x["nm"] for x in OUT if x["acc_first"] is not None
        and abs(x["acc_first"]-x["pred"]) > 1e-9]
misk = [x["nm"] for x in OUT if abs(x["acc_filtered"]-x["pred"]) > 1e-9]
nonull = [x["nm"] for x in OUT if x["acc_first"] is None]
print()
print("graphs                        : %d" % len(OUT))
print("optimisation attempts         : %d" % A)
print("attempts reaching |T| < 1e-10 : %d" % N)
print("graphs where no attempt nulled: %s" % (nonull or "none"))
print("graphs exhausting restarts    : %s" % (ex or "none"))
print("first-null acc != predicted   : %s" % (mis1 or "none"))
print("kept-solve acc != predicted   : %s" % (misk or "none"))
json.dump(OUT, open('/home/claude/bitrad/stats.json', 'w'))
print("\nsaved stats.json")
