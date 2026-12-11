"""Large-n sweep.

Sparse matvecs throughout.  Classes are still exact: N_v is computed for every
candidate with Python integers, and since N_u != N_v already forces different
classes, the pairwise test N_u = N_v = N_{uv} is only run inside groups of
candidates whose N_v coincide.
"""
import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

TOL, ABS, REL = 1e-10, 1e-3, 1e-3

# ---------- graphs ----------
def randg(n, m, seed):
    rg = np.random.default_rng(seed); e = {(i, i+1) for i in range(n-1)}
    while len(e) < m:
        a, b = int(rg.integers(n)), int(rg.integers(n))
        if a != b: e.add((min(a, b), max(a, b)))
    return n, sorted(e)

def grid(r, c):
    n = r*c; e = []
    for i in range(r):
        for j in range(c):
            v = i*c + j
            if j+1 < c: e.append((v, v+1))
            if i+1 < r: e.append((v, v+c))
    return n, e

def spadj(n, edges):
    r = [a for a, b in edges]+[b for a, b in edges]
    c = [b for a, b in edges]+[a for a, b in edges]
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))

# ---------- exact integer walk counts ----------
def adjlist(n, edges):
    g = [[] for _ in range(n)]
    for a, b in edges: g[a].append(b); g[b].append(a)
    return g

def nwalks(g, n, s, t, L, block=()):
    b = set(block)
    if s in b or t in b: return 0
    v = [0]*n; v[s] = 1
    for _ in range(L):
        w = [0]*n
        for u in range(n):
            vu = v[u]
            if vu:
                for x in g[u]:
                    if x not in b: w[x] += vu
        v = w
    return v[t]

def bfs(g, n, s):
    d = [-1]*n; d[s] = 0; q = [s]
    while q:
        nq = []
        for u in q:
            for x in g[u]:
                if d[x] < 0: d[x] = d[u]+1; nq.append(x)
        q = nq
    return d

def cutverts(g, n, s, t, cand):
    out = []
    for v in cand:
        d = [-1]*n; d[s] = 0; q = [s]
        while q:
            nq = []
            for u in q:
                for x in g[u]:
                    if x != v and d[x] < 0: d[x] = d[u]+1; nq.append(x)
            q = nq
        if d[t] < 0: out.append(v)
    return out

# ---------- sparse walk sums ----------
def transfer(A, theta):
    M = A.tocsr(copy=True).astype(complex)
    z = np.exp(1j*theta)
    M.data = M.data * z[M.indices]        # column scaling
    return M

def wsum(M, L, s, t, block=None):
    v = np.zeros(M.shape[0], complex); v[s] = 1.0
    for _ in range(L):
        v = M.T @ v                        # row-vector times M
        if block is not None: v[block] = 0.0
    return v[t]

def total_and_grad(A, theta, L, s, t):
    n = A.shape[0]; M = transfer(A, theta); MT = M.T.tocsr()
    left = [np.zeros(n, complex)]; left[0][s] = 1.0
    for _ in range(L): left.append(MT @ left[-1])
    right = [np.zeros(n, complex)]; right[0][t] = 1.0
    for _ in range(L): right.append(M @ right[-1])
    tot = left[L][t]
    g = np.zeros(n, complex)
    Acsr = A.tocsr().astype(complex)
    for j in range(L):
        g += (Acsr.T @ left[j]) * right[L-1-j]
    return tot, 1j*np.exp(1j*theta)*g

def solve(A, L, s, t, th0):
    def f(th):
        tt, g = total_and_grad(A, th, L, s, t)
        return abs(tt)**2, 2*np.real(np.conj(tt)*g)
    return minimize(f, th0, jac=True, method='L-BFGS-B',
                    options=dict(maxiter=4000, ftol=1e-18, gtol=1e-14)).x

# ---------- the run ----------
def run(nm, n, edges, starts=4, seed=0, budget=900):
    t0 = time.time()
    g = adjlist(n, edges); s, t = 0, n-1
    cand = [v for v in range(n) if v not in (s, t)]
    ds, dt = bfs(g, n, s), bfs(g, n, t)
    Lcov = max(ds[v]+dt[v] for v in range(n) if ds[v] >= 0 and dt[v] >= 0)
    cuts = set(cutverts(g, n, s, t, cand))
    L = None
    for Ltry in range(Lcov, Lcov+6):
        W = nwalks(g, n, s, t, Ltry)
        if W < 2: continue
        Nv = {v: nwalks(g, n, s, t, Ltry, (v,)) for v in cand}
        if all(Nv[v] < W for v in cand) and all(Nv[v] > 0 for v in cand if v not in cuts):
            L = Ltry; break
    if L is None: return None
    tcount = time.time()-t0
    # exact classes: group by N_v, then pairwise only inside a tied group
    groups = {}
    for v in cand: groups.setdefault(Nv[v], []).append(v)
    ncls = 0; ties = 0
    for key, mem in groups.items():
        if len(mem) == 1: ncls += 1; continue
        ties += len(mem)
        par = {v: v for v in mem}
        def find(a):
            while par[a] != a: a = par[a]
            return a
        for i, u in enumerate(mem):
            for w in mem[i+1:]:
                if nwalks(g, n, s, t, L, (u, w)) == key:
                    ru, rw = find(u), find(w)
                    if ru != rw: par[ru] = rw
        ncls += len({find(v) for v in mem})
    tcls = time.time()-t0
    A = spadj(n, edges); rg = np.random.default_rng(seed)
    rels = []; tots = []; pa = pr = nulled = 0; tdes = 0.0
    for r in range(starts):
        if time.time()-t0 > budget: break
        t1 = time.time()
        th = solve(A, L, s, t, rg.uniform(0, 2*np.pi, n))
        tdes += time.time()-t1
        M = transfer(A, th)
        tot = abs(wsum(M, L, s, t)); tots.append(float(tot))
        if tot >= TOL: continue
        nulled += 1
        R = np.array([wsum(M, L, s, t, block=[v]) for v in cand])
        # separation between candidates whose N_v differ (hence different classes)
        order = np.argsort(np.abs(R))
        gmin = np.inf
        for i in range(len(order)-1):
            a, b = order[i], order[i+1]
            if Nv[cand[a]] != Nv[cand[b]]:
                gmin = min(gmin, abs(R[a]-R[b]))
        scale = float(np.abs(R).max())
        rel = float(gmin/scale)
        rels.append(rel)
        if gmin > ABS: pa += 1
        if rel > REL: pr += 1
    out = dict(nm=nm, n=n, E=len(edges), Lcov=Lcov, L=L, W=str(W),
               cand=len(cand), cuts=len(cuts), ncls=ncls, ties=ties,
               starts=len(tots), nulled=nulled, tots=tots,
               rels=sorted(rels) if rels else None, pass_abs=pa, pass_rel=pr,
               t_count=tcount, t_cls=tcls-tcount, t_design=tdes/max(len(tots), 1),
               t_total=time.time()-t0)
    return out

CASES = [("Random n=200", randg(200, 400, 200)),
         ("Random n=300", randg(300, 600, 300)),
         ("Random n=500", randg(500, 1000, 500)),
         ("Random n=800", randg(800, 1600, 800)),
         ("Grid 3x40", grid(3, 40))]

print("%-14s %5s %5s %4s %5s %6s %10s %10s %10s %5s %5s %7s" %
      ("graph", "n", "|E|", "L", "cls", "nulled", "max |T|", "min relgap",
       "med relgap", "abs", "rel", "design"))
OUT = []
for nm, (n, e) in CASES:
    r = run(nm, n, e)
    if r is None: print("%-14s  no admissible L" % nm); continue
    OUT.append(r)
    json.dump(OUT, open('/home/claude/bitrad/large.json', 'w'))
    rl = r["rels"]
    print("%-14s %5d %5d %4d %5d %4d/%d %10.1e %10s %10s %3d/%d %3d/%d %6.2fs" %
          (nm, r["n"], r["E"], r["L"], r["ncls"], r["nulled"], r["starts"],
           max(r["tots"]),
           "--" if not rl else "%.2e" % min(rl),
           "--" if not rl else "%.2e" % float(np.median(rl)),
           r["pass_abs"], r["starts"], r["pass_rel"], r["starts"], r["t_design"]))
    print("      walks=%s  cuts=%d  tied N_v=%d  count %.1fs  classes %.1fs  total %.1fs"
          % (r["W"][:12]+("..." if len(r["W"]) > 12 else ""), r["cuts"], r["ties"],
             r["t_count"], r["t_cls"], r["t_total"]))
print("\nsaved large.json")
