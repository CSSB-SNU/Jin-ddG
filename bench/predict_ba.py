#!/usr/bin/env python3
"""BA-DDG (aim-uofa/BA-DDG) ddG predictions on the DMS benchmark.

Boltzmann-aligned inverse folding (ProteinMPNN-based) with a thermodynamic cycle:
  ddG = boltzmann_scalar * [(mut_complex - sum mut_single_chain) - (wt_complex - sum wt_single_chain)]
  --mode ba_cycle : UNSUPERVISED. Pretrained ProteinMPNN (soluble v_48_020) only,
                    boltzmann_scalar=1. leak=False. (All 3 CV slots are identical -> fold 0.)
  --mode ba_ddg   : SUPERVISED. ProteinMPNN base + SKEMPI-fine-tuned weights (3-fold CV,
                    ckpt/ddg_model.ckpt). Leak-aware folds from bench/leakage/leak_matrix.json
                    (ba_ddg uses the BA/Prompt split seed 3745754758).

We reuse BA-DDG's own featurization (parse_biopython_structure -> set aa_mut/mut_flag like
SkempiDataset.__getitem__ -> select_atom transform -> MPNNPaddingCollate -> DDGPredictor),
addressing each mutation by (chain, label_seq, wt, mt). ddG sign = mut-wt (higher =
destabilizing) -> matches exp_ddg.

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    /home/psh/mambaforge/envs/BA-DDG/bin/python -m bench.predict_ba --mode ba_ddg \
    --out bench/per_model/ba_ddg.csv
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from easydict import EasyDict

import config as C
from bench.lib.build_extra_pdb import resolve_pdb
from bench.lib.chains import ab_ag_chains
from bench.lib.pred_io import pred_ab_ag, pred_pdb, pred_rows
from bench.lib.rows import build_rows

_AB2CID = None


def _leak_key(cid):
    global _AB2CID
    if _AB2CID is None:
        _AB2CID = C.dms_antibody_cids()
    return _AB2CID.get(cid, cid)

REPO = Path(__file__).resolve().parent / "repos" / "BA-DDG"
TRAIN = REPO / "training"
sys.path.insert(0, str(TRAIN))

from Bio.PDB.PDBParser import PDBParser                       # noqa: E402
from Bio.PDB.Polypeptide import one_to_index                  # noqa: E402
from common_utils.protein.parsers import parse_biopython_structure  # noqa: E402
from common_utils.transforms import get_transform             # noqa: E402
from dataset import MPNNPaddingCollate                        # noqa: E402
from ddg_predictor import DDGPredictor                        # noqa: E402
from trainer import CrossValidation, recursive_to             # noqa: E402

CONFIG = {"ba_cycle": REPO / "config" / "inference_ba-cycle_skempi.json",
          "ba_ddg": REPO / "config" / "inference_ba-ddg_skempi.json"}
TFM = get_transform([{"type": "select_atom", "resolution": "backbone+CB"}])


def load_cv(mode, device):
    cfg = EasyDict(json.loads(CONFIG[mode].read_text()))
    # absolute weight paths (configs use ../ckpt/... relative to training/)
    cfg.ckpt_path = str((TRAIN / cfg.ckpt_path).resolve())
    cv = CrossValidation(config=cfg, num_cvfolds=cfg.num_cvfolds, model_factory=DDGPredictor).to(device)
    cv.load_mpnn_state_dict(torch.load(cfg.ckpt_path, map_location="cpu"))
    if "sft_ckpt_path" in cfg:
        sft = str((TRAIN / cfg.sft_ckpt_path).resolve())
        cv.load_state_dict_inference(torch.load(sft, map_location="cpu"))
    return cv, cfg.num_cvfolds


@torch.no_grad()
def parse_structure(cid, df, pred=False):
    ab, ag = (pred_ab_ag(cid, df) if pred else ab_ag_chains(cid, df))
    pdb = pred_pdb(cid) if pred else resolve_pdb(cid)
    model = PDBParser(QUIET=True).get_structure(cid, str(pdb))[0]
    data, seq_map = parse_biopython_structure(model, antibody_chain_id=ab, antigen_chain_id=ag)
    return data, seq_map


def make_entry(data, seq_map, r):
    """One DMS mutation -> a transformed BA-DDG data dict (mirrors SkempiDataset.__getitem__)."""
    d = copy.deepcopy(data)
    aa_mut = d["aa"].clone()
    key = (r.chain, int(r.label_seq))
    if key not in seq_map:
        return None
    aa_mut[seq_map[key]] = one_to_index(r.mt_aa)
    d["aa_mut"] = aa_mut
    d["mut_flag"] = (d["aa"] != d["aa_mut"])
    if not bool(d["mut_flag"].any()):
        return None
    import numpy as np
    d["ddG"] = np.float32(0.0)            # scalar (not a 0-dim tensor) -> collate-safe
    d["dG_wt"] = np.float32(0.0)
    d["dG_mut"] = np.float32(0.0)
    d["id"] = 0
    d["complex"] = r.cid
    d["num_muts"] = 1
    d["mutstr"] = f"{r.wt_aa}{r.chain}{int(r.label_seq)}{r.mt_aa}"
    return TFM(d)


def leak_folds(cid, leak_json, nfolds):
    if not leak_json:
        return list(range(nfolds)), False
    info = leak_json.get("ba_ddg", {}).get(_leak_key(cid))
    if info is None:
        return list(range(nfolds)), False
    if info.get("safe_folds"):
        return info["safe_folds"], False
    return list(range(nfolds)), True


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ba_cycle", "ba_ddg"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--leak-json", default="bench/leakage/leak_matrix.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pred", action="store_true", help="predicted-structure benchmark")
    a = ap.parse_args()
    df = pred_rows() if a.pred else build_rows()
    leak_json = None
    if a.mode == "ba_ddg" and Path(a.leak_json).exists():
        leak_json = json.loads(Path(a.leak_json).read_text())
    cv, nfolds = load_cv(a.mode, a.device)
    collate = MPNNPaddingCollate()
    print(f"[{a.mode}] model loaded ({nfolds} folds) on {a.device}", flush=True)

    import time as _time
    _score_t0 = _time.time()                         # inference-only (struct parse + forwards)
    out_rows = []
    for cid, grp in df.groupby("cid"):
        data, seq_map = parse_structure(cid, df, pred=a.pred)
        print(f"[{a.mode}] {cid}: parsed structure, scoring {len(grp)} muts...", flush=True)
        folds, is_leak = (list(range(nfolds)), False) if a.mode == "ba_cycle" \
            else leak_folds(cid, leak_json, nfolds)
        if a.mode == "ba_cycle":
            folds = [0]                          # all CV slots identical (mpnn-only)
        rows = list(grp.itertuples(index=False))
        n_scored = 0
        for i in range(0, len(rows), a.batch):
            # build entries for THIS chunk only (don't hold all of a cid's structures in RAM)
            chunk_entries, kchunk = [], []
            for r in rows[i:i + a.batch]:
                e = make_entry(data, seq_map, r)
                if e is not None:
                    chunk_entries.append(e)
                    kchunk.append((int(r.node_idx), int(r.aa_idx)))
            if not chunk_entries:
                continue
            batch = recursive_to(collate(chunk_entries), a.device)
            fold_preds = []
            for f in folds:
                model, _, _ = cv.get(f)
                model.eval()
                _, od, _ = model(batch)
                fold_preds.append(od["ddG_pred"].cpu().tolist())
            del batch
            for j, (ni, aa) in enumerate(kchunk):
                vals = [fp[j] for fp in fold_preds]
                out_rows.append({"cid": cid, "node_idx": ni, "aa_idx": aa,
                                 "ddg": (sum(vals) / len(vals)) if vals else float("nan"),
                                 "leak": bool(is_leak),
                                 "ckpt": f"{a.mode}[folds={'+'.join(map(str, folds))}]"})
                n_scored += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{a.mode}] {cid}: {n_scored}/{len(rows)} muts, folds={folds}, leak={is_leak}",
              flush=True)
    print(f"[SCORE_SEC] {a.mode} {_time.time() - _score_t0:.4f}", flush=True)
    out = pd.DataFrame(out_rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    from scipy.stats import spearmanr, pearsonr
    m = df.merge(out, on=["cid", "node_idx", "aa_idx"])
    meas = m[(m.exp_status == "measured") & m.ddg.notna()]
    print(f"[{a.mode}] wrote {len(out)} rows ({out.ddg.notna().sum()} scored) -> {a.out}")
    if len(meas) > 3:
        print(f"[{a.mode}] pooled (measured n={len(meas)}): "
              f"Spearman={spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f}  "
              f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
