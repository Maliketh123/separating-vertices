"""50-digit check on the WORST start at the largest sizes."""
import sys, time, json
sys.path.insert(0,'/home/claude/bitrad')
import numpy as np, mpmath as mp
from large import randg, spadj, adjlist, nwalks, bfs, cutverts, transfer, wsum, solve
from hp import pickL, hp_sum
mp.mp.dps = 50
print("%-16s %5s %4s %6s %13s %13s %7s" % ("graph","n","L","start","|T| double","|T| 50-dig","ratio"))
OUT=[]
for n in (800, 1600):
    for k in range(3):
        e = randg(n, 2*n, n+k)[1]
        g = adjlist(n, e); s, t = 0, n-1
        cand = [v for v in range(n) if v not in (s, t)]
        L, W = pickL(g, n, s, t, cand)
        A = spadj(n, e); rg = np.random.default_rng(k)
        ths=[]; dbls=[]
        for r in range(4):
            th = solve(A, L, s, t, rg.uniform(0, 2*np.pi, n))
            ths.append(th); dbls.append(float(abs(wsum(transfer(A, th), L, s, t))))
        j = int(np.argmax(dbls))
        hp,_ = hp_sum(g, n, ths[j], L, s, t); hpv=float(abs(hp))
        OUT.append(dict(n=n, seed=n+k, L=L, start=j, dbl=dbls[j], hp=hpv,
                        all_dbl=dbls, ratio=hpv/dbls[j]))
        json.dump(OUT, open('/home/claude/bitrad/hp2.json','w'))
        print("%-16s %5d %4d %4d/4 %13.3e %13.3e %7.2f" %
              ("Random seed %d"%(n+k), n, L, j+1, dbls[j], hpv, hpv/dbls[j]))
print()
print("worst double |T| seen: %.2e ; worst 50-digit |T|: %.2e"
      % (max(x["dbl"] for x in OUT), max(x["hp"] for x in OUT)))
print("max ratio 50-digit/double: %.2f" % max(x["ratio"] for x in OUT))
