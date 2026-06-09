import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

FOLDX=Path("/home/psh/FoldX"); MAP=FOLDX/"data"/"affinity_cluster_map.csv"

def dg(cid):
    p=FOLDX/"results"/cid/"foldx"/"wt_bind.json"
    if not p.exists(): return None
    try: return float(json.loads(p.read_text())["wt_bind_dG"])
    except Exception: return None

kd=[]; fx=[]
with open(MAP) as f:
    for r in csv.DictReader(f):
        d=dg(r["complex_id"])
        if d is None: continue
        kd.append(float(r["affinity_M"])); fx.append(d)
kd=np.array(kd); fx=np.array(fx); lnkd=np.log(kd); n=len(fx)
print(f"n={n}")

def classify(v, lo, hi):
    c=np.zeros(len(v),int); c[v>lo]=1; c[v>hi]=2; return c    # low value -> class0 (strong)

def balance(c):
    return min((c==k).mean() for k in (0,1,2))

qlos=np.round(np.arange(0.15,0.46,0.025),4)
qhis=np.round(np.arange(0.55,0.86,0.025),4)

recs=[]
for qfl in qlos:
  for qfh in qhis:
    fl,fh=np.quantile(fx,[qfl,qfh]); fc=classify(fx,fl,fh)
    for qsl in qlos:
      for qsh in qhis:
        sl,sh=np.quantile(lnkd,[qsl,qsh]); sc=classify(lnkd,sl,sh)
        agree=(fc==sc).mean(); bal=min(balance(fc),balance(sc)); rho=spearmanr(fc,sc).correlation
        recs.append(dict(agree=agree,rho=rho,bal=bal,qfl=qfl,qfh=qfh,qsl=qsl,qsh=qsh,
                         fl=fl,fh=fh,sl=sl,sh=sh))

def show(r,tag):
    print(f"[{tag}] agree={r['agree']:.3f} catSpearman={r['rho']:+.3f} minClassFrac={r['bal']:.3f}")
    print(f"      FoldX dG cuts : {r['fl']:.2f}, {r['fh']:.2f}   (q {r['qfl']:.3f},{r['qfh']:.3f})")
    print(f"      SAbDab dG cuts: {r['sl']:.2f}, {r['sh']:.2f}   Kd {np.exp(r['sl']):.2e},{np.exp(r['sh']):.2e} M  (q {r['qsl']:.3f},{r['qsh']:.3f})")

fl,fh=np.quantile(fx,[1/3,2/3]); sl,sh=np.quantile(lnkd,[1/3,2/3])
fc=classify(fx,fl,fh); sc=classify(lnkd,sl,sh)
print(f"[true tertile 33/33/33] agree={(fc==sc).mean():.3f} catSpearman={spearmanr(fc,sc).correlation:+.3f}")
print(f"      FoldX dG cuts {fl:.2f},{fh:.2f} | SAbDab dG cuts {sl:.2f},{sh:.2f} (Kd {np.exp(sl):.2e},{np.exp(sh):.2e})")
print(f"      raw continuous Spearman(fx,lnkd)={spearmanr(fx,lnkd).correlation:+.3f}")

for thr in (0.30,0.28,0.25,0.20,0.15,0.0):
    cand=[r for r in recs if r['bal']>=thr]
    if not cand: continue
    best=max(cand,key=lambda r:(r['agree']+r['rho']))
    show(best,f"balance>={thr:.2f}  max(agree+catSpearman)")
