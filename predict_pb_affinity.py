#!/usr/bin/env python3
"""Predict graph-level dG (relative affinity) with a trained DGNet on Proteinbase
binder-target COMPLEX structures, for the antibody-class subset (Nanobody + scFv).

For each qualifying record:
  - locate its boltz2 complex .cif (downloaded under --cif-dir, named <ULID>.cif)
  - identify the binder chain (best sequence match to the record's `sequence`) -> ab side;
    all remaining protein chains -> ag (target) side
  - build the interface graph with build_complex.build_from_cif (same featurization the
    model was trained on) and run DGNet -> one dG scalar

Saves predictions for ALL antibody-class complex records, and a scatter of predicted dG
vs experimental KD for the subset that has an experimental KD (with Spearman/Pearson).

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=48G -t 300 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u predict_pb_affinity.py \
      --ckpt runs/dg_v1_20260608_151129/best.pt \
      --cif-dir data_proteinbase/cif_complex \
      --csv data_proteinbase/proteinbase_all_data_28_01_2026.csv \
      --out-dir data_proteinbase/affinity_pred
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from dataset import collate, to_device
from egnn import DGNet
from data_prep.build_complex import build_from_cif, chain_seq

import gemmi

AB_CLASSES = {"Nanobody", "scFv"}


def parse_record(row: dict):
    """-> dict(id, seq, design_class, cif_ulid, kd, kd_unit, target) or None if not an
    antibody-class record with a complex structure."""
    try:
        evals = json.loads(row["evaluations"]) if row["evaluations"] else []
    except Exception:
        return None
    dclass = cif_ulid = kd = kd_unit = target = None
    for e in evals:
        m = e.get("metric")
        if m == "design_class":
            dclass = e.get("value")
        elif m == "boltz2_structure_prediction":
            v = e.get("value") or {}
            url = v.get("url", "") if isinstance(v, dict) else ""
            if url.endswith(".cif"):
                cif_ulid = url.rsplit("/", 1)[-1][:-4]
        elif m == "kd" and e.get("type") == "experimental" and kd is None:
            try:
                kd = float(e.get("value"))
                kd_unit = e.get("unit")
                target = e.get("target")
            except (TypeError, ValueError):
                pass
        elif m == "binding" and target is None:
            target = e.get("target")
    if dclass not in AB_CLASSES or not cif_ulid:
        return None
    # primary target = first target seen on any metric if not set by kd
    if target is None:
        for e in evals:
            if e.get("target"):
                target = e["target"]; break
    return {"id": row["id"], "seq": (row["sequence"] or "").upper(),
            "design_class": dclass, "cif_ulid": cif_ulid,
            "kd": kd, "kd_unit": kd_unit, "target": target}


def pick_binder_chain(model, binder_seq: str):
    """Return (binder_chain_name, [target_chain_names]) by best seq match to binder_seq."""
    names, seqs = [], {}
    for ch in model:
        s = chain_seq(model, ch.name)
        if len(s) >= 3:                      # ignore ligands / tiny chains
            names.append(ch.name); seqs[ch.name] = s
    if not names:
        return None, []
    def score(s):
        if not binder_seq:
            return 0.0
        return SequenceMatcher(None, s, binder_seq).ratio()
    binder = max(names, key=lambda n: score(seqs[n]))
    targets = [n for n in names if n != binder]
    return binder, targets, score(seqs[binder])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cif-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cif_dir = Path(a.cif_dir)
    device = a.device
    print(f"[pred] device={device} ckpt={a.ckpt}", flush=True)

    # --- model ---
    ckpt = torch.load(a.ckpt, map_location=device)
    model = DGNet(ckpt["model_kwargs"], pool=ckpt.get("pool", "attn"),
                  att_dim=ckpt.get("att_dim", 64))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"[pred] DGNet loaded ({sum(p.numel() for p in model.parameters()):,} params)", flush=True)

    # --- gather antibody-class complex records ---
    csv.field_size_limit(10**8)
    recs = []
    with open(a.csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            r = parse_record(row)
            if r is not None:
                recs.append(r)
    print(f"[pred] antibody-class complex records: {len(recs)}", flush=True)

    # --- build graphs ---
    graphs, metas, skipped = [], [], []
    for r in recs:
        cif = cif_dir / f"{r['cif_ulid']}.cif"
        if not cif.exists():
            skipped.append((r["id"], "cif_missing")); continue
        try:
            st = gemmi.read_structure(str(cif)); st.setup_entities()
            mdl = st[0]
            binder, targets, sim = pick_binder_chain(mdl, r["seq"])
            if binder is None or not targets:
                skipped.append((r["id"], "chain_pick")); continue
            g = build_from_cif(mdl, [binder], targets, r["id"])
        except Exception as ex:
            skipped.append((r["id"], f"build:{type(ex).__name__}")); continue
        graphs.append(g)
        metas.append({**r, "binder_chain": binder, "target_chains": ",".join(targets),
                      "binder_sim": round(sim, 3), "n_nodes": g["num_nodes"],
                      "n_ab": g["n_ab"], "n_ag": g["n_ag"]})
    print(f"[pred] graphs built: {len(graphs)}  skipped: {len(skipped)}", flush=True)
    if skipped:
        from collections import Counter
        print("[pred] skip reasons:", dict(Counter(r for _, r in skipped)), flush=True)

    # --- predict dG in batches ---
    preds = []
    with torch.no_grad():
        for i in range(0, len(graphs), a.batch):
            batch = to_device(collate(graphs[i:i + a.batch]), device)
            dG = model(batch).cpu().numpy().tolist()
            preds.extend(dG)
    for m, p in zip(metas, preds):
        m["pred_dG"] = float(p)

    # --- save predictions ---
    res_csv = out / "predictions.csv"
    cols = ["id", "design_class", "target", "kd", "kd_unit", "pred_dG",
            "binder_chain", "target_chains", "binder_sim", "n_nodes", "n_ab", "n_ag"]
    with open(res_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for m in metas:
            w.writerow({k: m.get(k) for k in cols})
    print(f"[pred] wrote {res_csv} ({len(metas)} rows)", flush=True)

    # --- scatter: predicted dG vs experimental KD ---
    kd_rows = [m for m in metas if m.get("kd") and m["kd"] > 0]
    print(f"[pred] records with experimental KD: {len(kd_rows)}", flush=True)
    if kd_rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.stats import spearmanr, pearsonr

        x = np.array([np.log10(m["kd"]) for m in kd_rows])   # log10 KD (M); lower KD = tighter
        y = np.array([m["pred_dG"] for m in kd_rows])
        tgts = [m["target"] or "?" for m in kd_rows]
        uniq = sorted(set(tgts))
        cmap = plt.get_cmap("tab10")
        color = {t: cmap(i % 10) for i, t in enumerate(uniq)}

        sp, sp_p = spearmanr(x, y)
        pe, pe_p = pearsonr(x, y)

        fig, ax = plt.subplots(figsize=(7, 6))
        for t in uniq:
            idx = [i for i, tt in enumerate(tgts) if tt == t]
            ax.scatter(x[idx], y[idx], s=70, alpha=0.85, color=color[t],
                       edgecolor="k", linewidth=0.5, label=f"{t} (n={len(idx)})")
        ax.set_xlabel("log10 experimental KD (M)  — lower = tighter binding")
        ax.set_ylabel("predicted dG (DGNet, relative)")
        ax.set_title(f"Proteinbase antibody-class complexes: predicted dG vs experimental KD\n"
                     f"n={len(kd_rows)}  Spearman={sp:.3f} (p={sp_p:.2g})  "
                     f"Pearson={pe:.3f} (p={pe_p:.2g})")
        ax.legend(fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        png = out / "pred_dG_vs_KD.png"
        fig.savefig(png, dpi=150)
        print(f"[pred] wrote {png}", flush=True)
        print(f"[pred] Spearman={sp:.4f} (p={sp_p:.3g})  Pearson={pe:.4f} (p={pe_p:.3g})  n={len(kd_rows)}", flush=True)
    else:
        print("[pred] no records with experimental KD -> no scatter", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
