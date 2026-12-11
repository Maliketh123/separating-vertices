"""Feynman-sum search, refined.

Sum over walks of fixed length L from s to t.  M[u,v] = A[u,v]*exp(i*theta_v).
    total = (M^L)[s,t]            designed to vanish
    R(K)  = (M_K^L)[s,t]          rows/cols of K zeroed: keys trap there
With total = 0, R(K) is minus the amplitude of all walks meeting K.

The null is solved by gradient descent on |total|^2 with the analytic Jacobian,
which reaches machine precision; separation of the per-node residuals is then
checked and the solve restarted from a new seed if it fails.
"""
import numpy as np
from scipy.optimize import minimize

# ---------------- graph families ----------------
def path(n):     return n, [(i, i+1) for i in range(n-1)]
def cycle(n):    return n, [(i, (i+1) % n) for i in range(n)]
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
def tree(depth, branch=2):
    e = []; nxt = 1; frontier = [0]
    for _ in range(depth):
        nf = []
        for u in frontier:
            for _ in range(branch):
                e.append((u, nxt)); nf.append(nxt); nxt += 1
        frontier = nf
    return nxt, e
def star(n):     return n, [(0, i) for i in range(1, n)]
def complete(n): return n, [(i, j) for i in range(n) for j in range(i+1, n)]
def randg(n, m, seed):
    rg = np.random.default_rng(seed); e = {(i, i+1) for i in range(n-1)}
    while len(e) < m:
        a, b = int(rg.integers(n)), int(rg.integers(n))
        if a != b: e.add((min(a, b), max(a, b)))
    return n, sorted(e)
def barbell(k):
    n1, e1 = complete(k); e = list(e1)
    e += [(i+k, j+k) for i, j in e1]
    e.append((k-1, k))
    return 2*k, e

def adjacency(n, edges):
    A = np.zeros((n, n))
    for a, b in edges: A[a, b] = A[b, a] = 1.0
    return A

# ---------------- the sum, and its gradient ----------------
def transfer(A, theta): return A * np.exp(1j*theta)[None, :]

def walk_sum(M, L, s, t):
    v = np.zeros(M.shape[0], complex); v[s] = 1.0
    for _ in range(L): v = v @ M
    return v[t]

def total_and_grad(A, theta, L, s, t):
    """total = (M^L)[s,t] and d(total)/d(theta_v), in O(L) matvecs."""
    n = A.shape[0]; M = transfer(A, theta)
    left = [np.zeros(n, complex)]; left[0][s] = 1.0
    for _ in range(L): left.append(left[-1] @ M)
    right = [np.zeros(n, complex)]; right[0][t] = 1.0
    for _ in range(L): right.append(M @ right[-1])
    tot = left[L][t]
    z = np.exp(1j*theta)
    g = np.zeros(n, complex)
    for j in range(L):                       # edge used at step j+1
        g += (left[j] @ A) * right[L-1-j]
    return tot, 1j * z * g

def residual(A, theta, L, s, t, keys):
    M = transfer(A, theta).copy()
    for k in np.atleast_1d(keys):
        M[k, :] = 0.0; M[:, k] = 0.0
    return walk_sum(M, L, s, t)

# ---------------- choosing L ----------------
def dist(A, s, t):
    n=A.shape[0]; d=[-1]*n; d[s]=0; q=[s]
    while q:
        nq=[]
        for u in q:
            for v in np.nonzero(A[u])[0]:
                if d[v]<0: d[v]=d[u]+1; nq.append(int(v))
        q=nq
    return d[t]

def bfs(A, s):
    n=A.shape[0]; d=[-1]*n; d[s]=0; q=[s]
    while q:
        nq=[]
        for u in q:
            for v in np.nonzero(A[u])[0]:
                if d[v]<0: d[v]=d[u]+1; nq.append(int(v))
        q=nq
    return d

def L_cover(A, s, t):
    """Smallest L on which every node lies on some s-t walk: L >= d(s,v)+d(v,t)
    for all v.  Nodes outside that budget never appear in any walk, so their
    residual equals the total and they are invisible."""
    ds, dt = bfs(A, s), bfs(A, t)
    reach = [v for v in range(A.shape[0]) if ds[v] >= 0 and dt[v] >= 0]
    if not reach: return None
    need = max(ds[v]+dt[v] for v in reach)
    for L in (need, need+1, need+2):
        if abs(walk_sum(A.astype(complex), L, s, t)) > 1e-12: return L
    return None

def pick_L(A, s, t, want_walks=200, cap=60):
    """Smallest L of the right parity whose walk count reaches want_walks.

    Too few walks and the null is unreachable: with one walk the sum is a single
    unit-modulus term and cannot vanish.  L must therefore grow with d(s,t).
    """
    d0 = dist(A, s, t)
    if d0 < 0: return None
    best=None
    for L in range(d0, cap+1):
        w = abs(walk_sum(A.astype(complex), L, s, t))
        if w < 1e-12: continue
        if best is None: best = L
        if w >= want_walks: return L
    return best

# ---------------- designing the null ----------------
def design(A, L, s, t, nodes, seed=0, restarts=12, min_gap=1e-3, tol=1e-10):
    n = A.shape[0]; rg = np.random.default_rng(seed)
    best = None
    for r in range(restarts):
        th0 = rg.uniform(0, 2*np.pi, n)
        def f(th):
            tot, g = total_and_grad(A, th, L, s, t)
            return abs(tot)**2, 2*np.real(np.conj(tot)*g)
        res = minimize(f, th0, jac=True, method='L-BFGS-B',
                       options=dict(maxiter=4000, ftol=1e-18, gtol=1e-14))
        th = res.x
        tot = abs(walk_sum(transfer(A, th), L, s, t))
        R = np.array([residual(A, th, L, s, t, k) for k in nodes])
        if len(R) > 1:
            d = np.abs(R[:, None]-R[None, :]) + np.eye(len(R))*1e9
            gap = float(d.min())
        else:
            gap = np.inf
        cand = (tot, gap, th, R)
        if best is None or (tot < tol and gap > best[1]) or (best[0] > tol and tot < best[0]):
            best = cand
        if tot < tol and gap > min_gap: break
    return best            # tot, gap, theta, R

def localise(R_table, R_obs):
    return int(np.argmin(np.abs(np.asarray(R_table) - R_obs)))
