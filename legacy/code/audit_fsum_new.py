#!/usr/bin/env python3
"""Audit of the three claims inserted into fsum.tex."""
import sys, re
sys.path.insert(0, '/home/claude/bitrad')
from collections import defaultdict
import numpy as np
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, residual, design)
from wlib import pickL, cutverts, nwalks

TEX = open('/home/claude/bitrad/paper/fsum.tex').read()
bad = []
def chk(lab, ok, detail=""):
    print("   %-54s %s %s" % (lab, "ok" if ok else "MISMATCH", detail))
    if not ok: bad.append(lab)

F = [("Path 8",path(8)),("Path 12",path(12)),("Cycle C10",cycle(10)),
     ("Ladder k=5",ladder(5)),("Ladder k=8",ladder(8)),("Grid 3x4",grid(3,4)),
     ("Grid 4x4",grid(4,4)),("Tree depth 3",tree(3)),("Barbell k=4",barbell(4)),
     ("Barbell k=5",barbell(5)),("Complete K6",complete(6)),
     ("Complete K8",complete(8)),("Star 10",star(10)),
     ("Random n=16",randg(16,32,1)),("Random n=24",randg(24,48,2)),
     ("Dense n=16",randg(16,80,3))]

def walks(n,e,s,t,L):
    g=[[] for _ in range(n)]
    for a,b in e: g[a].append(b); g[b].append(a)
    out=[]; st=[(s,0,(),frozenset())]
    while st:
        u,d,m,sn=st.pop()
        if d==L:
            if u==t: out.append((sn,tuple(sorted(m))))
            continue
        for w in g[u]: st.append((w,d+1,m+(w,),sn|{w}))
    return out

print("=== Eq (noself): dR(v)/dtheta_v == 0 ===")
rng=np.random.default_rng(11); worst=0.0; cnt=0
for nm,(n,e) in F:
    s,t=0,n-1; cand=[v for v in range(n) if v not in (s,t)]
    L,_,_,_=pickL(n,e,s,t,cand); A=adjacency(n,e)
    th=rng.uniform(0,2*np.pi,n)
    for v in cand:
        base=residual(A,th,L,s,t,[v])
        for x in (0.0,1.0,np.pi,4.2):
            th2=th.copy(); th2[v]=x
            worst=max(worst,abs(residual(A,th2,L,s,t,[v])-base)); cnt+=1
chk("max |R(v)| change over theta_v, %d evaluations"%cnt, worst==0.0, "%.1e"%worst)

print("\n=== Cor (gap): one family empty, one monomial => |R(u)-R(v)| = k ===")
hits=0; tight=0; viol=0
for nm,(n,e) in F:
    s,t=0,n-1; cand=[v for v in range(n) if v not in (s,t)]
    L,_,_,_=pickL(n,e,s,t,cand); W=walks(n,e,s,t,L); A=adjacency(n,e)
    ths=[rng.uniform(0,2*np.pi,n) for _ in range(60)]
    for i,u in enumerate(cand):
        for v in cand[i+1:]:
            Au,Bv=defaultdict(int),defaultdict(int)
            for sn,mo in W:
                if u not in sn and v in sn: Au[mo]+=1
                elif v not in sn and u in sn: Bv[mo]+=1
            p,q=sum(Au.values()),sum(Bv.values())
            if (p==0)==(q==0): continue
            fam=Au if q==0 else Bv
            if len(fam)!=1: continue
            k=p+q; hits+=1
            for th in ths:
                d=abs(residual(A,th,L,s,t,[u])-residual(A,th,L,s,t,[v]))
                if abs(d-k)<1e-9: tight+=1
                else: viol+=1
chk("pairs meeting the hypothesis", hits>0, "%d"%hits)
chk("evaluations equal to k exactly", viol==0, "%d tight, %d off"%(tight,viol))

print("\n=== Results: classes = cand - sep + 1, and condition 2 slack ===")
okc=0; distinct=0; ratios=[]
for nm,(n,e) in F:
    s,t=0,n-1; cand=[v for v in range(n) if v not in (s,t)]
    L,_,_,_=pickL(n,e,s,t,cand); cuts=cutverts(n,e,s,t,cand)
    N={v:nwalks(n,e,s,t,L,(v,)) for v in cand}
    par={v:v for v in cand}
    def find(a):
        while par[a]!=a: a=par[a]
        return a
    for i,u in enumerate(cand):
        for v in cand[i+1:]:
            if N[u]==N[v]==nwalks(n,e,s,t,L,(u,v)):
                ru,rv=find(u),find(v)
                if ru!=rv: par[ru]=rv
    cls=len({find(v) for v in cand})
    exp=len(cand)-len(cuts)+(1 if cuts else 0)
    okc+= (cls==exp)
    c=defaultdict(int)
    for _,mo in walks(n,e,s,t,L): c[mo]+=1
    cs=sorted(c.values(),reverse=True); tot=sum(cs)
    if len(cs)==tot: distinct+=1
    else: ratios.append(cs[0]/tot)
chk("rows with classes = cand - sep + 1", okc==16, "%d of 16"%okc)
chk("families with every walk a distinct monomial", distinct==11, "%d"%distinct)
chk("c_max/N on the other five in [0.006,0.071]",
    min(ratios)>=0.006 and max(ratios)<=0.0711,
    "%.4f to %.4f"%(min(ratios),max(ratios)))
chk("all c_max/N below the 0.5 null threshold",
    max(ratios+[0.25])<0.5, "max %.4f"%max(ratios+[0.25]))

print("\n=== prose in the tex ===")
for pat,lab in [(r"\\frac\{\\partial R\(v\)\}\{\\partial \\theta_v\}","the derivative equation"),
                (r"label\{cor:gap\}","cor:gap present"),
                (r"eleven\nof the sixteen|eleven of the sixteen","the eleven-of-sixteen claim"),
                (r"\$0\.6\$ and \$7\.1\$","the 0.6-7.1 per cent range"),
                (r"\$50\$ per cent","the 50 per cent threshold"),
                (r"sixteen\nhundred|to sixteen hundred","the 1600-vertex scope"),
                (r"rather than a theorem","the scope caveat"),
                (r"Example~\\ref\{ex:parallel\} has four","the ex:parallel counterexample")]:
    chk(lab, re.search(pat,TEX) is not None)

print("\n%d checks, %d mismatches"%(16,len(bad)))
for b in bad: print("  FAILED:",b)
