#!/usr/bin/env python3
"""Prompt-DDG (lirongwu/prompt-ddg) ddG predictions on the DMS benchmark.

Supervised on SKEMPI v2 with the SAME 3-fold CV split as BA-DDG (seed 3745754758). The
released ddg_model.ckpt holds all 3 fold models (microenvironment-aware prompt model =
model.DDG_RDE_Network). We bypass the repo's train.py (which pretrains a Codebook first)
and load the checkpoint directly into a CrossValidation manager, then score each DMS
mutation with a point-mutation dataset mirroring the repo's SARSDataset (parse structure ->
set aa_mut/mut_flag -> select_atom + 128-residue patch around the mutation).

Leak-aware folds from bench/leakage/leak_matrix.json (prompt_ddg). ddG sign = mut-wt
(higher = destabilizing) -> matches exp_ddg.

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    /home/psh/mambaforge/envs/Prompt-DDG/bin/python -m bench.predict_prompt_ddg \
    --ckpt bench/repos/prompt-ddg/trained_models/ddg_model.ckpt --out bench/per_model/prompt_ddg.csv
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd
import torch

import config as C
from bench.lib.build_extra_pdb import resolve_pdb
from bench.lib.pred_io import pred_pdb, pred_rows
from bench.lib.rows import build_rows

_AB2CID = None


def _leak_key(cid):
    global _AB2CID
    if _AB2CID is None:
        _AB2CID = C.dms_antibody_cids()
    return _AB2CID.get(cid, cid)

REPO = Path(__file__).resolve().parent / "repos" / "prompt-ddg"
CODE = REPO / "code"
sys.path.insert(0, str(CODE))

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
    """Point-mutation dataset for one complex (mirrors prompt-ddg SARSDataset)."""

    def __init__(self, pdb_path, rows):
        structure = PDBParser(QUIET=True).get_structure(None, str(pdb_path))
        self.data, self.seq_map = parse_biopython_structure(structure[0])
        self.items = []
        for r in rows:
            key = (r.chain, int(r.label_seq))
            if key in self.seq_map:
                self.items.append((key, r.wt_aa, r.mt_aa, int(r.node_idx), int(r.aa_idx)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        key, wt, mt, ni, aa = self.items[i]
        d = copy.deepcopy(self.data)
        idx = self.seq_map[key]
        d["mut_flag"] = torch.zeros(size=d["aa"].shape, dtype=torch.bool)
        d["mut_flag"][idx] = True
        d["aa_mut"] = d["aa"].clone()
        d["aa_mut"][idx] = one_to_index(mt)
        d = TFM(d)
        d["ddG"] = 0
        d["mutstr"] = f"{wt}{key[0]}{key[1]}{mt}"
        d["node_idx"] = ni
        d["aa_idx"] = aa
        return d


def leak_folds(cid, leak_json, nfolds):
    if not leak_json:
        return list(range(nfolds)), False
    info = leak_json.get("prompt_ddg", {}).get(_leak_key(cid))
    if info is None:
        return list(range(nfolds)), False
    if info.get("safe_folds"):
        return info["safe_folds"], False
    return list(range(nfolds)), True


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leak-json", default="bench/leakage/leak_matrix.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pred", action="store_true", help="predicted-structure benchmark")
    a = ap.parse_args()
    args = Namespace(**PARAM)
    nfolds = args.num_cvfolds
    df = pred_rows() if a.pred else build_rows()
    leak_json = json.loads(Path(a.leak_json).read_text()) if Path(a.leak_json).exists() else None

    cv = CrossValidation(config=args, num_cvfolds=nfolds, model_factory=DDG_RDE_Network).to(a.device)
    cv.load_state_dict(torch.load(a.ckpt, map_location=a.device))
    print(f"[prompt_ddg] model loaded ({nfolds} folds) on {a.device}", flush=True)
    collate = PaddingCollate()
    from torch.utils.data import DataLoader

    import time as _time
    _score_t0 = _time.time()                         # inference-only (struct parse + forwards)
    out_rows = []
    for cid, grp in df.groupby("cid"):
        rows = list(grp.itertuples(index=False))
        ds = MutDataset(pred_pdb(cid) if a.pred else resolve_pdb(cid), rows)
        folds, is_leak = leak_folds(cid, leak_json, nfolds)
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, collate_fn=collate)
        acc = {}                              # (ni,aa) -> [preds]
        for batch in loader:
            nis = batch["node_idx"]; aas = batch["aa_idx"]
            batch = recursive_to(batch, a.device)
            for f in folds:
                model, _, _ = cv.get(f)
                model.eval()
                _, od = model(batch)
                for j, dd in enumerate(od["ddG_pred"].cpu().tolist()):
                    k = (int(nis[j]), int(aas[j]))
                    acc.setdefault(k, []).append(dd)
        for (ni, aa), vals in acc.items():
            out_rows.append({"cid": cid, "node_idx": ni, "aa_idx": aa,
                             "ddg": sum(vals) / len(vals), "leak": bool(is_leak),
                             "ckpt": f"prompt_ddg[folds={'+'.join(map(str, folds))}]"})
        print(f"[prompt_ddg] {cid}: {len(ds)}/{len(rows)} muts, folds={folds}, leak={is_leak}",
              flush=True)
    print(f"[SCORE_SEC] prompt_ddg {_time.time() - _score_t0:.4f}", flush=True)
    out = pd.DataFrame(out_rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    from scipy.stats import spearmanr, pearsonr
    m = df.merge(out, on=["cid", "node_idx", "aa_idx"])
    meas = m[(m.exp_status == "measured") & m.ddg.notna()]
    print(f"[prompt_ddg] wrote {len(out)} rows -> {a.out}")
    if len(meas) > 3:
        print(f"[prompt_ddg] pooled (measured n={len(meas)}): "
              f"Spearman={spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f}  "
              f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
