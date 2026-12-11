"""Full suite, with L chosen by walk count."""
import sys, time, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from fsum2 import *

def classes(A, L, s, t, nodes):
    """Resolution ceiling: distinct walk-incidence signatures, by random probing."""
    rg = np.random.default_rng(12345); sigs = {}
    probes = [rg.uniform(0, 2*np.pi, A.shape[0]) for _ in range(4)]
    for k in nodes:
        key = tuple(np.round(residual(A, th, L, s, t, k), 9) for th in probes)
        sigs.setdefault(key, []).append(k)
    return len(sigs)

def bench(nm, n, edges, s=None, t=None, seed=0, restarts=8, want=200):
    A = adjacency(n, edges); s = 0 if s is None else s; t = n-1 if t is None else t
    L = pick_L(A, s, t, want_walks=want)
    if L is None: return None
    nodes = [v for v in range(n) if v not in (s, t)]
    t0 = time.time(); tot, gap, th, R = design(A, L, s, t, nodes, seed=seed, restarts=restarts)
    sec = time.time()-t0
    hit = sum(nodes[localise(R, residual(A, th, L, s, t, k))] == k for k in nodes)
    cls = classes(A, L, s, t, nodes)
    W = abs(walk_sum(A.astype(complex), L, s, t))
    return dict(nm=nm, n=n, L=L, W=float(W), tot=float(tot), gap=float(gap),
                rel=float(gap/max(np.abs(R).max(), 1e-18)), acc=hit/len(nodes),
                nodes=len(nodes), cls=cls, ceil=cls/len(nodes), sec=sec,
                th=th, R=R, A=A, s=s, t=t)

HDR = "%-15s %4s %4s %10s %10s %9s %9s %8s %6s %6s"
ROW = "%-15s %4d %4d %10.3g %10.2e %9.3f %9.2e %7.0f%% %5.0f%% %5.1fs"
def show(r): print(ROW % (r["nm"], r["n"], r["L"], r["W"], r["tot"], r["gap"],
                          r["rel"], 100*r["ceil"], 100*r["acc"], r["sec"]))

print("=== T1  families (ceiling = share of nodes that are distinguishable at all) ===")
print(HDR % ("graph","n","L","walks","|total|","min gap","gap/|R|","ceiling","acc","design"))
T1=[]
for nm,(n,e) in [("path 12",path(12)),("cycle C12",cycle(12)),("ladder k=6",ladder(6)),
                 ("grid 3x5",grid(3,5)),("grid 4x4",grid(4,4)),("tree d=3 b=2",tree(3,2)),
                 ("star 12",star(12)),("complete K8",complete(8)),("barbell k=5",barbell(5)),
                 ("random n=16",randg(16,32,1)),("random n=24",randg(24,48,2)),
                 ("dense n=16",randg(16,80,3))]:
    r=bench(nm,n,e)
    if r: show(r); T1.append({k:v for k,v in r.items() if k not in ("th","R","A")})

print()
print("=== T2  scaling ===")
print(HDR % ("graph","n","L","walks","|total|","min gap","gap/|R|","ceiling","acc","design"))
T2=[]
for c in (4,8,12,16,20,26):
    n,e=grid(3,c); r=bench("grid 3x%d"%c,n,e,restarts=4)
    if r: show(r); T2.append({k:v for k,v in r.items() if k not in ("th","R","A")})
for n in (20,30,40,60,80,100):
    nn,e=randg(n,2*n,n); r=bench("random n=%d"%n,nn,e,restarts=4)
    if r: show(r); T2.append({k:v for k,v in r.items() if k not in ("th","R","A")})

json.dump(dict(T1=T1,T2=T2), open('/home/claude/bitrad/r12.json','w'), default=float)
print("\nsaved")
