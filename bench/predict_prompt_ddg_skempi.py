#!/usr/bin/env python3
"""Prompt-DDG on the SKEMPI AB/AG leak-free benchmark, LEAK-FREE via held-out CV fold.

Prompt-DDG trained on SKEMPI with a 3-fold CV (seed 3745754758). For each benchmark complex
we predict with ONLY the fold model whose held-out test chunk contains that complex -- i.e.
the model that never trained on it. Bypasses the repo's train.py (which pretrains a Codebook);
loads ddg_model.ckpt straight into the CV manager and scores via a point-mutation dataset on
the SKEMPI PDB (author numbering), patched to 128 around the mutation.

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    /home/psh/mambaforge/envs/Prompt-DDG/bin/python -m bench.predict_prompt_ddg_skempi \
    --ckpt bench/repos/prompt-ddg/trained_models/ddg_model.ckpt --out bench/skempi/per_model/prompt_ddg.csv
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BAP_SEED, NFOLDS = 3745754758, 3
SKEMPI_CSV = "/home/psh/skempi_v2.csv"


def skempi_held_out_folds():
    """{#Pdb: held-out fold} reproducing the BA-DDG/Prompt-DDG 3-fold split (seed 3745754758):
    sorted unique #Pdb (PDB present, finite ddG, not 1KBH) -> seeded shuffle -> 3 chunks."""
    df = pd.read_csv(SKEMPI_CSV, sep=";")
    aw = pd.to_numeric(df["Affinity_wt_parsed"], errors="coerce")
    am = pd.to_numeric(df["Affinity_mut_parsed"], errors="coerce")
    ddg = (8.314 / 4184) * (273.15 + 25.0) * (np.log(am) - np.log(aw))
    keep = set()
    for pf, dg in zip(df["#Pdb"], ddg):
        pc = str(pf).split("_")[0]
        if np.isfinite(dg) and pc != "1KBH" and \
                Path(f"/home/psh/skempi_overlap_check/PDBs/{pc.upper()}.pdb").exists():
            keep.add(str(pf))
    cl = sorted(keep)
    random.Random(BAP_SEED).shuffle(cl)
    size = math.ceil(len(cl) / NFOLDS)
    return {cx: f for f in range(NFOLDS) for cx in cl[f * size:(f + 1) * size]}


REPO = Path(__file__).resolve().parent / "repos" / "prompt-ddg"
sys.path.insert(0, str(REPO / "code"))
PDB_DIR = Path("/home/psh/skempi_overlap_check/PDBs")
_MUT = re.compile(r"^([A-Z])([A-Za-z0-9])(-?\d+)([A-Z])$")

from Bio.PDB.PDBParser import PDBParser                       # noqa: E402
from Bio.PDB.Polypeptide import one_to_index                 # noqa: E402
from common_utils.protein.parsers import parse_biopython_structure  # noqa: E402
from common_utils.transforms import get_transform            # noqa: E402
from dataset import PaddingCollate                           # noqa: E402
from model import DDG_RDE_Network                            # noqa: E402
from trainer import CrossValidation, recursive_to            # noqa: E402

PARAM = json.loads((REPO / "configs" / "param_configs.json").read_text())
TFM = get_transform([{"type": "select_atom", "resolution": "backbone+CB"},
                     {"type": "selected_region_fixed_size_patch", "select_attr": "mut_flag",
                      "patch_size": 128}])


class MutDataset(torch.utils.data.Dataset):
    """Point-mutation dataset for one SKEMPI complex PDB (author numbering)."""

    def __init__(self, pdb_path, grp):
        structure = PDBParser(QUIET=True).get_structure(None, str(pdb_path))
        self.data, self.seq_map = parse_biopython_structure(structure[0])
        self.items = []
        for r in grp.itertuples(index=False):
            m = _MUT.match(str(r.mutstr))
            if not m:
                continue
            wt, ch, auth, mt = m.group(1), m.group(2), int(m.group(3)), m.group(4)
            if (ch, auth) in self.seq_map:
                self.items.append((ch, auth, mt, int(r.node_idx), int(r.aa_idx)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ch, auth, mt, ni, aa = self.items[i]
        d = copy.deepcopy(self.data)
        idx = self.seq_map[(ch, auth)]
        d["mut_flag"] = torch.zeros(size=d["aa"].shape, dtype=torch.bool)
        d["mut_flag"][idx] = True
        d["aa_mut"] = d["aa"].clone()
        d["aa_mut"][idx] = one_to_index(mt)
        d = TFM(d)
        d["ddG"] = 0
        d["node_idx"] = ni
        d["aa_idx"] = aa
        return d


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rows", default="bench/skempi/rows.csv")
    ap.add_argument("--out", default="bench/skempi/per_model/prompt_ddg.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    args = Namespace(**PARAM)
    nf = args.num_cvfolds
    rows = pd.read_csv(a.rows)
    held = skempi_held_out_folds()                            # cid -> held-out fold

    cv = CrossValidation(config=args, num_cvfolds=nf, model_factory=DDG_RDE_Network).to(a.device)
    cv.load_state_dict(torch.load(a.ckpt, map_location=a.device))
    print(f"[prompt-skempi] model loaded ({nf} folds) on {a.device}", flush=True)
    collate = PaddingCollate()
    from torch.utils.data import DataLoader

    out_rows = []
    for cid, grp in rows.groupby("cid"):
        f = held.get(cid)
        if f is None:                          # complex not in SKEMPI fold map -> skip (shouldn't happen)
            for r in grp.itertuples(index=False):
                out_rows.append({"cid": cid, "node_idx": int(r.node_idx), "aa_idx": int(r.aa_idx),
                                 "ddg": float("nan"), "leak": False, "ckpt": "prompt_ddg_nofold"})
            continue
        model, _, _ = cv.get(f); model.eval()
        ds = MutDataset(PDB_DIR / f"{cid.split('_')[0].upper()}.pdb", grp)
        acc = {}
        for batch in DataLoader(ds, batch_size=a.batch, shuffle=False, collate_fn=collate):
            nis, aas = batch["node_idx"], batch["aa_idx"]
            batch = recursive_to(batch, a.device)
            _, od = model(batch)
            for j, dd in enumerate(od["ddG_pred"].cpu().tolist()):
                acc[(int(nis[j]), int(aas[j]))] = dd
        for r in grp.itertuples(index=False):
            out_rows.append({"cid": cid, "node_idx": int(r.node_idx), "aa_idx": int(r.aa_idx),
                             "ddg": acc.get((int(r.node_idx), int(r.aa_idx)), float("nan")),
                             "leak": False, "ckpt": f"prompt_ddg_heldout_f{f}"})
        print(f"[prompt-skempi] {cid}: {len(ds)}/{len(grp)} muts, held-out fold={f}", flush=True)
    out = pd.DataFrame(out_rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    from scipy.stats import spearmanr, pearsonr
    mm = rows.merge(out, on=["cid", "node_idx", "aa_idx"])
    mm = mm[(mm.exp_status == "measured") & mm.ddg.notna()]
    print(f"[prompt-skempi] wrote {len(out)} ({out.ddg.notna().sum()} scored); pooled n={len(mm)} "
          f"Spearman={spearmanr(mm.ddg, mm.exp_ddg).correlation:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
