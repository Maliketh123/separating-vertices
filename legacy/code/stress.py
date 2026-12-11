import sys; sys.path.insert(0,'/home/claude/bitrad')
import numpy as np
from fsum import *
from scale import good_L, run

print("=== A. noise robustness: how much relative error can the readout take? ===")
for nm,(n,e),s,t,Lt in [("grid 3x4",grid(3,4),0,11,7),("ladder k=6",ladder(6),0,10,11),
                        ("random n=12",randg(12,24,12),0,11,7)]:
    A=adjacency(n,e); L=good_L(A,s,t,Lt)
    nodes=[v for v in range(n) if v not in (s,t)]
    th,tot,_=design(A,L,s,t,nodes,seed=0,iters=3000)
    vals=np.array([residual(A,th,L,s,t,k) for k in nodes])
    rg=np.random.default_rng(0); out=[]
    for eps in (1e-6,1e-4,1e-3,1e-2,3e-2,1e-1):
        hit=0; T=40
        for _ in range(T):
            for i,k in enumerate(nodes):
                R=vals[i]*(1+eps*(rg.normal()+1j*rg.normal()))
                hit+=(nodes[int(np.argmin(np.abs(vals-R)))]==k)
        out.append("%.0e:%3.0f%%"%(eps,100*hit/(T*len(nodes))))
    print("  %-12s %s"%(nm," ".join(out)))

print()
print("=== B. does it hold up as n grows? ===")
print("%-13s %3s %3s %12s %9s %10s %6s"%("graph","n","L","walks","|total|","gap/|R|","acc"))
for c in (4,6,8,10,12):
    n,e=grid(3,c); r=run("grid 3x%d"%c,n,e,0,n-1,3+c)
    print("%-13s %3d %3d %12.3g %9.2e %10.2e %5.0f%%"%(r["nm"],r["n"],r["L"],r["W"],r["tot"],r["rel"],100*r["acc"]))
for n in (20,24,28):
    nn,e=randg(n,2*n,n); r=run("random n=%d"%n,nn,e,0,n-1,7)
    print("%-13s %3d %3d %12.3g %9.2e %10.2e %5.0f%%"%(r["nm"],r["n"],r["L"],r["W"],r["tot"],r["rel"],100*r["acc"]))
