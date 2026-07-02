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
from bench.lib.rows_foldx import build_foldx_reg_rows, foldx_ab_ag, foldx_reg_cids
from bench.lib.rows_allnode import build_allnode_rows, allnode_ab_ag, foldx_all_cids, dms_all_cids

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
def parse_structure(cid, df, pred=False, foldx=False, allnode_cache=None):
    if allnode_cache is not None:
        ab, ag, pdb = *allnode_ab_ag(cid, allnode_cache), resolve_pdb(cid)  # ab/ag from graph node_side
    elif pred:
        ab, ag, pdb = *pred_ab_ag(cid, df), pred_pdb(cid)
    elif foldx:
        ab, ag, pdb = *foldx_ab_ag(cid), resolve_pdb(cid)   # ab/ag from graph node_side
    else:
        ab, ag, pdb = *ab_ag_chains(cid, df), resolve_pdb(cid)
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


def score_chunk(cv, folds, collate, entries, device):
    """Forward `entries` through each fold; return [per-entry [fold0,fold1,...]].
    On CUDA OOM, recursively halve the chunk (down to 1) so a single huge complex never
    kills a shard. batch size is thus only an upper bound."""
    try:
        batch = recursive_to(collate(entries), device)
        fold_preds = []
        for f in folds:
            model, _, _ = cv.get(f)
            model.eval()
            _, od, _ = model(batch)
            fold_preds.append(od["ddG_pred"].cpu().tolist())
        del batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return [[fp[j] for fp in fold_preds] for j in range(len(entries))]
    except RuntimeError as e:
        if "out of memory" not in str(e).lower() or len(entries) <= 1:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mid = len(entries) // 2
        print(f"[oom] split chunk {len(entries)} -> {mid}+{len(entries)-mid}", flush=True)
        return (score_chunk(cv, folds, collate, entries[:mid], device)
                + score_chunk(cv, folds, collate, entries[mid:], device))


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
    ap.add_argument("--rows", choices=["dms", "foldx_reg", "foldx_all", "dms_all"], default="dms",
                    help="row universe: dms benchmark (default) | foldx_reg (cache/graphs_reg "
                         "FoldX-labelled cells, BA-DDG pseudo-labelling) | foldx_all (ALL "
                         "cache/graphs_reg nodes x non-WT AA) | dms_all (ALL cache/dms_graphs nodes "
                         "x non-WT AA). foldx_all/dms_all = BA-cycle input-FEATURE universe; "
                         "leakage ignored")
    ap.add_argument("--cid-shard", default=None,
                    help="'i/N' (foldx_reg/foldx_all/dms_all): score cids[i::N] for multi-GPU sharding")
    ap.add_argument("--max-new-cids", type=int, default=0,
                    help=">0: process at most this many NEW cids then exit non-zero, so a retry "
                         "wrapper restarts a FRESH process (resets accumulated GPU memory — lets "
                         "24GB A5000 handle big complexes that OOM after accumulation)")
    ap.add_argument("--seed", type=int, default=2022,
                    help="torch seed -> reproducible decoding-order draws. ba_cycle/ba_ddg use a "
                         "RANDOM autoregressive decoding order each forward (deterministic_forward "
                         "draws torch.randn); fixing the seed makes the single-sample output "
                         "reproducible. 2022 = the BA-DDG config seed")
    a = ap.parse_args()
    torch.manual_seed(a.seed)            # reproducible decoding-order draws (single-sample BA-cycle)
    foldx = a.rows == "foldx_reg"
    allnode = a.rows in ("foldx_all", "dms_all")      # BA-cycle input-feature universe (ALL nodes)
    allnode_cache = None
    if foldx:
        cids = foldx_reg_cids()
        if a.cid_shard:
            si, sn = (int(x) for x in a.cid_shard.split("/"))
            cids = cids[si::sn]
        df = build_foldx_reg_rows(cids)
        print(f"[{a.mode}] foldx_reg universe: {df.cid.nunique()} cids, {len(df)} cells"
              f"{f' (shard {a.cid_shard})' if a.cid_shard else ''}", flush=True)
    elif allnode:
        allnode_cache = C.REG_GRAPH_CACHE if a.rows == "foldx_all" else C.DMS_GRAPH_CACHE
        cids = foldx_all_cids() if a.rows == "foldx_all" else dms_all_cids()
        if a.cid_shard:
            si, sn = (int(x) for x in a.cid_shard.split("/"))
            cids = cids[si::sn]
        df = build_allnode_rows(cids, allnode_cache)
        print(f"[{a.mode}] {a.rows} universe: {df.cid.nunique()} cids, {len(df)} cells "
              f"(ALL nodes x non-WT AA){f' (shard {a.cid_shard})' if a.cid_shard else ''}", flush=True)
    else:
        df = pred_rows() if a.pred else build_rows()
    leak_json = None
    if a.mode == "ba_ddg" and not foldx and not allnode and Path(a.leak_json).exists():  # foldx/allnode ignore leakage
        leak_json = json.loads(Path(a.leak_json).read_text())
    cv, nfolds = load_cv(a.mode, a.device)
    collate = MPNNPaddingCollate()
    print(f"[{a.mode}] model loaded ({nfolds} folds) on {a.device}", flush=True)

    import csv as _csv
    import time as _time
    # Incremental, resumable output: append each cid's rows as soon as it finishes (so a crash /
    # OOM / time-limit never loses scored work), and skip cids already present on resume.
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            done = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
            print(f"[{a.mode}] resume: {len(done)} cids already in {out_path}, skipping", flush=True)
        except Exception as e:
            print(f"[{a.mode}] resume read failed ({e}); appending fresh", flush=True)
    fh = open(out_path, "a", newline="")
    writer = _csv.writer(fh)
    if out_path.stat().st_size == 0:
        writer.writerow(["cid", "node_idx", "aa_idx", "ddg", "leak", "ckpt"]); fh.flush()

    target = set(str(c) for c in df.cid.unique())
    _score_t0 = _time.time()                         # inference-only (struct parse + forwards)
    n_total = new_done = n_skip = 0
    stopped_early = False
    for cid, grp in df.groupby("cid"):
        if str(cid) in done:
            continue
        if a.max_new_cids and new_done >= a.max_new_cids:
            stopped_early = True
            print(f"[{a.mode}] reached --max-new-cids={a.max_new_cids}; exit for fresh restart "
                  f"(resets accumulated GPU memory)", flush=True)
            break
        try:
            data, seq_map = parse_structure(cid, df, pred=a.pred, foldx=foldx,
                                            allnode_cache=allnode_cache)
            print(f"[{a.mode}] {cid}: parsed structure, scoring {len(grp)} muts...", flush=True)
            folds, is_leak = (list(range(nfolds)), False) if a.mode == "ba_cycle" \
                else leak_folds(cid, leak_json, nfolds)
            if a.mode == "ba_cycle":
                folds = [0]                          # all CV slots identical (mpnn-only)
            ckpt = f"{a.mode}[folds={'+'.join(map(str, folds))}]"
            rows = list(grp.itertuples(index=False))
            cid_rows = []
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
                preds = score_chunk(cv, folds, collate, chunk_entries, a.device)
                for (ni, aa), vals in zip(kchunk, preds):
                    cid_rows.append([cid, ni, aa, (sum(vals) / len(vals)) if vals else float("nan"),
                                     bool(is_leak), ckpt])
        except RuntimeError as e:                    # OOM even after batch-splitting -> skip this cid
            if "out of memory" not in str(e).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            n_skip += 1
            print(f"[{a.mode}] {cid}: OOM after full split -> SKIP this pass (retried on fresh "
                  f"resume / larger GPU)", flush=True)
            continue
        writer.writerows(cid_rows); fh.flush()           # persist this cid before moving on
        del data, seq_map
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        n_total += len(cid_rows); new_done += 1
        print(f"[{a.mode}] {cid}: {len(cid_rows)}/{len(rows)} muts, folds={folds}, leak={is_leak}",
              flush=True)
    fh.close()
    print(f"[SCORE_SEC] {a.mode} {_time.time() - _score_t0:.4f}", flush=True)
    print(f"[{a.mode}] this run: {new_done} new cids ({n_total} rows), {n_skip} skipped -> {out_path}",
          flush=True)
    if not foldx and "exp_status" in df.columns:        # DMS benchmark only: report vs measured
        from scipy.stats import spearmanr, pearsonr
        out = pd.read_csv(out_path)
        m = df.merge(out, on=["cid", "node_idx", "aa_idx"])
        meas = m[(m.exp_status == "measured") & m.ddg.notna()]
        if len(meas) > 3:
            print(f"[{a.mode}] pooled (measured n={len(meas)}): "
                  f"Spearman={spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f}  "
                  f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}")
        return 0
    # foldx_reg: exit non-zero if any cids remain (stopped early or skipped) so the retry wrapper
    # resumes a FRESH process (memory reset). Exit 0 only when the whole shard is complete.
    try:
        done_now = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
    except Exception:
        done_now = done
    remaining = target - done_now
    if remaining:
        print(f"[{a.mode}] {len(remaining)}/{len(target)} cids remaining "
              f"(stopped_early={stopped_early}, skipped_this_pass={n_skip}) -> exit 3 (fresh resume)",
              flush=True)
        return 3
    print(f"[{a.mode}] shard COMPLETE: all {len(target)} cids done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
