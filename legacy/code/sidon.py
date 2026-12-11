"""His structure: each key blocks one route, so the residual is a SUM of the
blocked amplitudes.  Recovering d keys from that sum needs all d-subset sums
distinct -- a Sidon / B_d set.  Test on the graph where it applies: s and t
joined by m independent one-node routes."""
import sys, itertools; sys.path.insert(0,'/home/claude/bitrad')
import numpy as np
from scipy.optimize import minimize

def subset_sums(z, d):
    return {S: sum(z[i] for i in S) for S in itertools.combinations(range(len(z)), d)}

def min_gap(z, d):
    v = list(subset_sums(z, d).values())
    return min(abs(v[i]-v[j]) for i in range(len(v)) for j in range(i+1, len(v)))

def design_set(m, dmax=2, seed=0, restarts=40):
    """unit vectors summing to zero, with all subset sums up to size dmax distinct"""
    rg = np.random.default_rng(seed); best=None
    for _ in range(restarts):
        def f(p):
            z = np.exp(1j*p)
            pen = abs(z.sum())**2
            for d in range(1, dmax+1):
                v = np.array(list(subset_sums(z, d).values()))
                g = np.abs(v[:,None]-v[None,:]) + np.eye(len(v))*9
                pen += 6*np.sum(np.maximum(0, 0.35-g.min(axis=1))**2)
            return pen
        r = minimize(f, rg.uniform(0,2*np.pi,m), method='L-BFGS-B',
                     options=dict(maxiter=3000, ftol=1e-16))
        z = np.exp(1j*r.x)
        sc = (abs(z.sum()), min(min_gap(z,d) for d in range(1,dmax+1)))
        if best is None or (sc[0]<1e-9 and sc[1]>best[1]) or (best[0]>1e-9 and sc[0]<best[0]):
            best=(sc[0],sc[1],z)
    return best

print("unit vectors, sum zero, subset sums distinct up to size d")
print("%4s %4s %12s %10s %10s %9s"%("m","d","|sum z|","min gap","roots-gap","recovery"))
for m in (4,6,8,10):
    for d in (1,2,3):
        if d>=m: continue
        tot,gap,z = design_set(m, dmax=d, seed=m*10+d, restarts=8)
        # what plain roots of unity would give, for comparison
        w = np.exp(2j*np.pi*np.arange(m)/m)
        rg_ = min_gap(w,d)
        tab = subset_sums(z,d)
        ok = 0
        for S,val in tab.items():
            best = min(tab, key=lambda T: abs(tab[T]-val))
            ok += (best==S)
        print("%4d %4d %12.2e %10.4f %10.4f %8.0f%%"%(m,d,tot,gap,rg_,100*ok/len(tab)))
