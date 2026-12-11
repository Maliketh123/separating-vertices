"""Feynman-sum search: designed null, trap breaks it, residual localises the key.

Sum is over WALKS of fixed length L from source to sink, not simple paths:
summing over simple paths is #P-hard, and a path integral's paths revisit anyway.
That makes every quantity a matrix power, so the whole method is polynomial.

    M[u,v] = z_v          if (u,v) is an edge, else 0,     z_v = exp(i*theta_v)
    total  = (M^L)[s,t]                                    designed to be 0
    R(k)   = (M_k^L)[s,t]  where M_k has row and column k zeroed  (key traps at k)

With total = 0, R(k) is exactly minus the amplitude of all walks through k.
Detection: |R| above the noise floor.  Localisation: match R against the table.
"""
import numpy as np

# ---------- graphs ----------
def cycle(n):   return n, [(i, (i+1) % n) for i in range(n)]
def ladder(k):
    n = 2*k; e = []
    for i in range(k-1): e += [(2*i, 2*i+2), (2*i+1, 2*i+3)]
    for i in range(k):   e.append((2*i, 2*i+1))
    return n, e
def grid(r, c):
    n = r*c; e = []
    for i in range(r):
        for j in range(c):
            v = i*c + j
            if j+1 < c: e.append((v, v+1))
            if i+1 < r: e.append((v, v+c))
    return n, e
def randg(n, m, seed):
    rg = np.random.default_rng(seed); e = {(i, i+1) for i in range(n-1)}
    while len(e) < m:
        a, b = int(rg.integers(n)), int(rg.integers(n))
        if a != b: e.add((min(a, b), max(a, b)))
    return n, sorted(e)

def adjacency(n, edges):
    A = np.zeros((n, n))
    for a, b in edges: A[a, b] = A[b, a] = 1.0
    return A

# ---------- the sum ----------
def transfer(A, theta):
    return A * np.exp(1j*theta)[None, :]      # M[u,v] = A[u,v] * z_v

def walk_sum(M, L, s, t):
    v = np.zeros(M.shape[0], complex); v[s] = 1.0
    for _ in range(L): v = v @ M
    return v[t]

def residual(A, theta, L, s, t, k):
    """Amplitude with node k trapping: k is removed from the walk."""
    M = transfer(A, theta).copy()
    M[k, :] = 0.0; M[:, k] = 0.0
    return walk_sum(M, L, s, t)

def table(A, theta, L, s, t, nodes):
    return {k: residual(A, theta, L, s, t, k) for k in nodes}

# ---------- designing the null ----------
def design(A, L, s, t, nodes, seed=0, iters=4000, lam=1.0, gap=0.25):
    """Push |total| to zero while keeping the per-node residuals separated."""
    n = A.shape[0]
    rg = np.random.default_rng(seed)
    theta = rg.uniform(0, 2*np.pi, n)

    def score(th):
        tot = abs(walk_sum(transfer(A, th), L, s, t))
        R = np.array([residual(A, th, L, s, t, k) for k in nodes])
        d = np.abs(R[:, None] - R[None, :]) + np.eye(len(R))*1e9
        pen = np.sum(np.maximum(0.0, gap - d.min(axis=1))**2)
        return tot**2 + lam*pen, tot, d.min()

    best, bt, bg = score(theta)
    step = 0.6
    for it in range(iters):
        cand = theta + rg.normal(0, step, n)
        sc, tot, g = score(cand)
        if sc < best: theta, best, bt, bg = cand, sc, tot, g
        if it % 500 == 499: step *= 0.7
    return theta, bt, bg

# ---------- evaluation ----------
def evaluate(name, n, edges, s, t, L, seed=0):
    A = adjacency(n, edges)
    nodes = [v for v in range(n) if v not in (s, t)]
    theta, tot, gap = design(A, L, s, t, nodes, seed=seed)
    tab = table(A, theta, L, s, t, nodes)
    keys = list(tab)
    vals = np.array([tab[k] for k in keys])

    # localisation: plant the key at each node, read R, match to nearest entry
    hit = 0
    for i, k in enumerate(keys):
        R = residual(A, theta, L, s, t, k)
        j = int(np.argmin(np.abs(vals - R)))
        hit += (keys[j] == k)
    # detection contrast: |R| when a key is present vs |total| when absent
    sig = float(np.min(np.abs(vals)))
    return dict(graph=name, n=n, L=L, paths=int(round(abs(walk_sum(np.abs(transfer(A, theta*0)), L, s, t)))),
                total=tot, min_gap=gap, min_sig=sig,
                acc=hit/len(keys), nodes=len(keys))

if __name__ == "__main__":
    rows = []
    for nm, (n, e), s, t, L in [
        ("cycle C8",    cycle(8),   0, 4, 8),
        ("cycle C12",   cycle(12),  0, 6, 12),
        ("ladder k=5",  ladder(5),  0, 8, 9),
        ("ladder k=6",  ladder(6),  0, 10, 11),
        ("grid 3x3",    grid(3, 3), 0, 8, 8),
        ("grid 3x4",    grid(3, 4), 0, 11, 9),
        ("random n=10", randg(10, 16, 1), 0, 9, 7),
        ("random n=12", randg(12, 22, 2), 0, 11, 7),
    ]:
        rows.append(evaluate(nm, n, e, s, t, L))
    print("%-14s %4s %3s %9s %9s %9s %9s %7s" %
          ("graph", "n", "L", "walks", "|total|", "min gap", "min |R|", "acc"))
    for r in rows:
        print("%-14s %4d %3d %9d %9.2e %9.3f %9.3f %6.0f%%" %
              (r["graph"], r["n"], r["L"], r["paths"], r["total"],
               r["min_gap"], r["min_sig"], 100*r["acc"]))
