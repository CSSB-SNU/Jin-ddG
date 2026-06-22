#!/usr/bin/env python3
"""ProteinMPNN on the SKEMPI AB/AG leak-free benchmark (unsupervised; reuses the DMS driver).

Scores each SKEMPI complex PDB (/home/psh/skempi_overlap_check/PDBs/<PDBID>.pdb, author
numbering) and for each benchmark mutation takes ddG = logP(wt)-logP(mt) at the position.
Mutations are addressed by author numbering parsed from the row's mutstr ('{wt}{chain}{auth}{mt}').
leak=False (no training set).

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    /home/psh/.conda/envs/ligandmpnn_env/bin/python -m bench.predict_proteinmpnn_skempi \
    --out bench/skempi/per_model/proteinmpnn.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import torch

import config as C
from bench.predict_proteinmpnn import A2I, ALPHABET, load_model, score_complex

PDB_DIR = C.SKEMPI_PDB_DIR
_MUT = re.compile(r"^([A-Z])([A-Za-z0-9])(-?\d+)([A-Z])$")


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="bench/skempi/rows.csv")
    ap.add_argument("--model", default="v_48_020")
    ap.add_argument("--out", default="bench/skempi/per_model/proteinmpnn.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    rows = pd.read_csv(a.rows)
    model = load_model(a.model, a.device)
    out_rows = []
    for cid, grp in rows.groupby("cid"):
        pdbid = cid.split("_")[0].upper()
        log_p, S0, key2pos = score_complex(model, PDB_DIR / f"{pdbid}.pdb", a.device)
        for r in grp.itertuples(index=False):
            m = _MUT.match(str(r.mutstr))
            ddg = float("nan")
            if m:
                wt, ch, auth, mt = m.group(1), m.group(2), int(m.group(3)), m.group(4)
                p = key2pos.get((ch, auth))
                if p is not None and ALPHABET[S0[p]] == wt:
                    ddg = float(log_p[p, A2I[wt]] - log_p[p, A2I[mt]])
            out_rows.append({"cid": cid, "node_idx": int(r.node_idx), "aa_idx": int(r.aa_idx),
                             "ddg": ddg, "leak": False, "ckpt": f"proteinmpnn_{a.model}"})
        print(f"[mpnn-skempi] {cid}: {len(grp)} muts", flush=True)
    out = pd.DataFrame(out_rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    from scipy.stats import spearmanr, pearsonr
    mm = rows.merge(out, on=["cid", "node_idx", "aa_idx"])
    mm = mm[(mm.exp_status == "measured") & mm.ddg.notna()]
    print(f"[mpnn-skempi] wrote {len(out)} ({out.ddg.notna().sum()} scored); pooled n={len(mm)} "
          f"Spearman={spearmanr(mm.ddg, mm.exp_ddg).correlation:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
