from __future__ import annotations
import csv, json
from itertools import combinations
from pathlib import Path
import numpy as np

FOLDX = Path("/home/psh/FoldX"); MAP = FOLDX/"data"/"affinity_cluster_map.csv"; RATIO=10.0

def dg(cid):
    p = FOLDX/"results"/cid/"foldx"/"wt_bind.json"
    if not p.exists(): return None
    try: return float(json.loads(p.read_text())["wt_bind_dG"])
    except Exception: return None

def auc_of(sc, lb):
    sc=np.array(sc); lb=np.array(lb)
    order=np.argsort(-sc,kind="mergesort"); s,y=sc[order],lb[order]
    P,N=int(y.sum()),int((1-y).sum())
    if P==0 or N==0: return float("nan")
    tp=fp=0; fpr=[0.];tpr=[0.];i=0;n=len(s)
    while i<n:
        j=i
        while j<n and s[j]==s[i]:
            if y[j]==1: tp+=1
            else: fp+=1
            j+=1
        tpr.append(tp/P);fpr.append(fp/N);i=j
    trap=np.trapezoid
    return float(trap(np.array(tpr),np.array(fpr)))

comps=[]
with open(MAP,newline="") as f:
    for r in csv.DictReader(f):
        d=dg(r["complex_id"])
        if d is None: continue
        ag=set(r["ag_cluster_seqid40"].split(";")) if r["ag_cluster_seqid40"]!="NA" else set()
        comps.append((float(r["affinity_M"]),d,ag,r["ab_cluster_cdr90"]))

S={k:([],[]) for k in ("all","same_ag","same_ab","diff_both")}
absdg_correct={"diff_both":[],"same_ag":[],"same_ab":[]}
for i,j in combinations(range(len(comps)),2):
    kdi,dgi,agi,abi=comps[i]; kdj,dgj,agj,abj=comps[j]
    hi,lo=(kdi,kdj) if kdi>=kdj else (kdj,kdi)
    if hi/lo<RATIO: continue
    same_ag=bool(agi&agj); same_ab=(abi==abj and abi!="NA")
    keys=["all"]
    if same_ag: keys.append("same_ag")
    if same_ab: keys.append("same_ab")
    if not same_ag and not same_ab: keys.append("diff_both")
    for k in keys:
        sc,lb=S[k]
        sc.append(dgj-dgi); lb.append(1 if kdi<kdj else 0)
        sc.append(dgi-dgj); lb.append(1 if kdj<kdi else 0)
    grp = "diff_both" if (not same_ag and not same_ab) else ("same_ag" if same_ag else "same_ab")
    absdg_correct[grp].append(abs(dgi-dgj))

print("=== same 438-complex universe ===")
for k in ("all","same_ag","same_ab","diff_both"):
    print(f"{k:10s} pairs={len(S[k][0])//2:6d}  AUC={auc_of(*S[k]):.4f}")
print("\n=== mean |ΔdG| per group (confidence magnitude) ===")
for g in ("diff_both","same_ag","same_ab"):
    a=np.array(absdg_correct[g]); print(f"{g:10s} mean|ΔdG|={a.mean():.2f}  median={np.median(a):.2f}")
