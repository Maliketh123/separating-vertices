"""Cross-check every numerical claim in the text against the tables."""
import re, math

s = open('/home/claude/fsum/main.tex').read()

def table(label):
    i = s.index('\\label{%s}' % label); j = s.index('\\end{table*}', i)
    rows = []
    for line in s[i:j].split('\\\\'):
        line = line.strip()
        while line.startswith('\\hline'):
            line = line[len('\\hline'):].strip()
        if '&' not in line or 'multicolumn' in line or line.startswith('\\'):
            continue
        cells = [c.replace('\\hline','').strip() for c in line.split('&')]
        if cells[0] in ('graph','') or not cells[0]: continue
        rows.append(cells)
    return rows

def num(x):
    x = x.strip()
    if x in ('---','—',''): return None
    m = re.match(r'^\$?([0-9.]+)\\times10\^\{(-?[0-9]+)\}\$?$', x)
    if m: return float(m.group(1)) * 10**int(m.group(2))
    x = x.replace('\\%','').replace('%','').replace('$','')
    try: return float(x)
    except: return None

t1, t2, t3, t4 = table('tab:main'), table('tab:size'), table('tab:margin'), table('tab:starts')
ok, bad = [], []
def chk(claim, cond, detail=''):
    (ok if cond else bad).append(f"{claim}{(' -- ' + detail) if detail else ''}")

# --- Table 1: accuracy = classes / candidates
for r in t1:
    cand, cls, meas = num(r[2]), num(r[5]), num(r[10])
    chk(f"T1 {r[0]}: accuracy = classes/cand", abs(round(100*cls/cand) - meas) <= 1,
        f"{cls}/{cand} = {100*cls/cand:.1f}% vs printed {meas}%")

# --- five graphs with sep>0 are exactly the five below 100%
sep_pos = {r[0] for r in t1 if num(r[4]) > 0}
below   = {r[0] for r in t1 if num(r[10]) < 100}
chk("T1: graphs with a separating candidate == graphs below 100%", sep_pos == below,
    f"sep>0 {sorted(sep_pos)} vs <100% {sorted(below)}")

# --- |T| range claim
alls = [num(r[7]) for r in t1] + [num(r[6]) for r in t2]
chk("text: cancellation ranges 8.9e-16 to 5.2e-12",
    abs(min(alls)-8.9e-16) < 1e-17 and abs(max(alls)-5.2e-12) < 1e-13,
    f"min {min(alls):.1e} max {max(alls):.1e}")

# --- Table 3 margin claims
mins = [num(r[4]) for r in t3]; meds = [num(r[5]) for r in t3]
chk("text: every margin at least 3.0e11", abs(min(mins)-3.0e11) < 1e10, f"min {min(mins):.1e}")
chk("text: median margin at least 1.4e13", abs(min(meds)-1.4e13) < 1e12, f"min {min(meds):.1e}")
chk("text: 14 graphs in Table 3", len(t3) == 14, f"{len(t3)} rows")

# --- Table 4 counting claims
cut = [k for k,r in enumerate(t4) if r[0]=='Random $n{=}100$'][1]
upper, lower = t4[:cut], t4[cut:]
chk("text: 27 configurations x 8 starts = 216 runs", len(upper)*8 == 216, f"{len(upper)} rows")
absn = [num(r[7]) for r in upper]; reln = [num(r[8]) for r in upper]
chk("text: 215 of 216 meet the absolute threshold", sum(absn) == 215, f"sum {sum(absn)}")
chk("text: 205 meet the normalised threshold", sum(reln) == 205, f"sum {sum(reln)}")
chk("text: the 10 extra failures are on 3 graphs",
    sum(1 for a,r in zip(absn,reln) if a!=r) == 3 and sum(absn)-sum(reln) == 10,
    f"{sum(1 for a,r in zip(absn,reln) if a!=r)} graphs, {sum(absn)-sum(reln)} runs")
star = [r for r in upper if r[0].startswith('Star')][0]
chk("text: the one absolute failure is the star at 5.7e-4",
    num(star[7]) == 7 and abs(num(star[4])-5.7e-4) < 1e-5, f"abs {star[7]}, smallest {star[4]}")
chk("text: 72 starts in the lower block", sum(num(r[3]) for r in lower) == 72,
    f"{sum(num(r[3]) for r in lower)}")
chk("text: none beyond 400 vertices met the normalised threshold",
    all(num(r[8]) == 0 for r in lower if r[0] in ('Random $n{=}400$','Random $n{=}800$','Random $n{=}1600$')))
chk("text: median falls 1.0 (K6) to 8.1e-4 (n=100)",
    abs(num([r for r in upper if 'K_6' in r[0]][0][5]) - 1.0) < 1e-9 and
    abs(num([r for r in upper if r[0]=='Random $n{=}100$'][0][5]) - 8.1e-4) < 1e-5)
g380 = [r for r in lower if '3\\times80' in r[0]][0]
chk("text: at 240 vertices the median gap is 9.0e-4", abs(num(g380[5])-9.0e-4) < 1e-5, g380[5])

# --- the n^-1.4 fit
sizes = [100,200,400,800,1600]
med = []
for n in sizes:
    row = [r for r in lower if r[0] == 'Random $n{=}%d$' % n][0]
    med.append(num(row[5]))
X = [math.log(n) for n in sizes]; Y = [math.log(m) for m in med]
mx, my = sum(X)/5, sum(Y)/5
slope = sum((x-mx)*(y-my) for x,y in zip(X,Y)) / sum((x-mx)**2 for x in X)
chk("text: a fit across the five random sizes gives about n^-1.4",
    abs(slope + 1.4) < 0.1, f"least-squares slope is {slope:.2f}, i.e. n^{slope:.2f}")
chk("text: median fell from 8.1e-4 to 2.5e-5", abs(med[0]-8.1e-4)<1e-5 and abs(med[-1]-2.5e-5)<1e-6)

# --- 28 rows / 27 configurations
names1 = {r[0] for r in t1}; names2 = {r[0] for r in t2}
chk("text: 28 rows from 27 distinct configurations",
    len(t1)+len(t2) == 28 and len(names1 | names2) == 27,
    f"{len(t1)}+{len(t2)}={len(t1)+len(t2)} rows, {len(names1|names2)} distinct, shared {names1 & names2}")

print("PASSED (%d):" % len(ok))
for c in ok: print("  ok  ", c)
print("\nFAILED (%d):" % len(bad))
for c in bad: print("  !!  ", c)
