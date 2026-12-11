import sys, time, json
sys.path.insert(0,'/home/claude/bitrad')
import numpy as np
from fsum2 import *

def setup(n, edges, s=0, t=None, restarts=5, seed=0):
    A=adjacency(n,edges); t=n-1 if t is None else t
    L=L_cover(A,s,t)
    nodes=[v for v in range(n) if v not in (s,t)]
    tot,gap,th,R=design(A,L,s,t,nodes,seed=seed,restarts=restarts)
    return A,L,s,t,nodes,th,R,tot,gap

print("=== T3  noise on the readout ===")
print("%-14s %s"%("graph"," ".join("%7s"%e for e in ["1e-6","1e-4","1e-3","1e-2","3e-2","1e-1","3e-1"])))
for nm,(n,e) in [("grid 3x6",grid(3,6)),("ladder k=6",ladder(6)),("random n=24",randg(24,48,2)),
                 ("random n=60",randg(60,120,60))]:
    A,L,s,t,nodes,th,R,tot,gap=setup(n,e)
    rg=np.random.default_rng(0); out=[]
    for eps in (1e-6,1e-4,1e-3,1e-2,3e-2,1e-1,3e-1):
        hit=0; T=30
        for _ in range(T):
            for i,k in enumerate(nodes):
                Ro=R[i]*(1+eps*(rg.normal()+1j*rg.normal()))
                hit+=(nodes[localise(R,Ro)]==k)
        out.append("%6.0f%%"%(100*hit/(T*len(nodes))))
    print("%-14s %s"%(nm," ".join(out)))

print()
print("=== T4  sensitivity to L ===")
print("%-14s %5s %s"%("graph","L_cov"," ".join("%12s"%("L=%+d"%d) for d in (-2,-1,0,1,2,4))))
for nm,(n,e) in [("grid 3x5",grid(3,5)),("random n=20",randg(20,40,20)),("ladder k=5",ladder(5))]:
    A=adjacency(n,e); s,t=0,n-1; Lc=L_cover(A,s,t)
    nodes=[v for v in range(n) if v not in (s,t)]; out=[]
    for d in (-2,-1,0,1,2,4):
        L=Lc+d
        if L<1 or abs(walk_sum(A.astype(complex),L,s,t))<1e-12: out.append("%12s"%"--"); continue
        tot,gap,th,R=design(A,L,s,t,nodes,seed=0,restarts=3)
        hit=sum(nodes[localise(R,residual(A,th,L,s,t,k))]==k for k in nodes)
        out.append("%11.0f%%"%(100*hit/len(nodes)))
    print("%-14s %5d %s"%(nm,Lc," ".join(out)))

print()
print("=== T5  two keys from two independent phase assignments ===")
print("%-14s %6s %8s %8s"%("graph","pairs","1 design","2 designs"))
for nm,(n,e) in [("grid 3x4",grid(3,4)),("ladder k=5",ladder(5)),("random n=16",randg(16,32,1))]:
    A=adjacency(n,e); s,t=0,n-1; L=L_cover(A,s,t)
    nodes=[v for v in range(n) if v not in (s,t)]
    des=[design(A,L,s,t,nodes,seed=q,restarts=4) for q in (0,1)]
    pairs=[(a,b) for ii,a in enumerate(nodes) for b in nodes[ii+1:]]
    tabs=[{p:residual(A,d[2],L,s,t,list(p)) for p in pairs} for d in des]
    def acc(k):
        ok=0
        for p in pairs:
            obs=[tabs[q][p] for q in range(k)]
            best=min(pairs,key=lambda q:sum(abs(tabs[i][q]-obs[i]) for i in range(k)))
            ok+= (best==p)
        return 100*ok/len(pairs)
    print("%-14s %6d %7.0f%% %7.0f%%"%(nm,len(pairs),acc(1),acc(2)))

print()
print("=== T6  symmetry is the cause: break it and the ceiling rises ===")
print("%-20s %8s %8s"%("graph","ceiling","acc"))
def ceiling(A,L,s,t,nodes,seed=7):
    rg=np.random.default_rng(seed); sig={}
    for k in nodes:
        key=tuple(np.round(residual(A,p,L,s,t,k),9) for p in [rg.uniform(0,2*np.pi,A.shape[0]) for _ in range(3)])
        sig.setdefault(key,[]).append(k)
    return len(sig)/len(nodes)
for nm,(n,e) in [("tree d=3 b=2",tree(3,2)),("tree + 1 edge",(tree(3,2)[0],tree(3,2)[1]+[(3,10)])),
                 ("tree + 2 edges",(tree(3,2)[0],tree(3,2)[1]+[(3,10),(5,12)])),
                 ("barbell k=5",barbell(5)),("barbell + 1 edge",(barbell(5)[0],barbell(5)[1]+[(1,7)])),
                 ("path 12",path(12)),("path + 2 chords",(12,path(12)[1]+[(2,7),(4,10)]))]:
    A=adjacency(n,e); s,t=0,n-1; L=L_cover(A,s,t)
    if L is None: print("%-20s  unreachable"%nm); continue
    nodes=[v for v in range(n) if v not in (s,t)]
    tot,gap,th,R=design(A,L,s,t,nodes,seed=0,restarts=4)
    hit=sum(nodes[localise(R,residual(A,th,L,s,t,k))]==k for k in nodes)
    print("%-20s %7.0f%% %7.0f%%"%(nm,100*ceiling(A,L,s,t,nodes),100*hit/len(nodes)))

print()
print("=== T7  cost: design time and query cost ===")
print("%-14s %5s %5s %5s %10s %10s"%("graph","n","|E|","L","design s","query ms"))
for n in (20,40,60,100,150):
    nn,e=randg(n,3*n,n); A=adjacency(nn,e); s,t=0,n-1; L=L_cover(A,s,t)
    nodes=[v for v in range(nn) if v not in (s,t)]
    t0=time.time(); tot,gap,th,R=design(A,L,s,t,nodes,seed=0,restarts=2); td=time.time()-t0
    t0=time.time()
    for _ in range(20): residual(A,th,L,s,t,nodes[0])
    tq=(time.time()-t0)/20*1000
    print("%-14s %5d %5d %5d %10.2f %10.3f"%("random n=%d"%n,nn,len(e),L,td,tq))
