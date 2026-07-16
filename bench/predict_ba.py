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
          "ba_ddg": REPO / "config" / "inference_ba-ddg_skempi.json",
          # BA-DDG re-trained on CATH-ddG's CATH-superfamily hold-out split (num_cvfolds=1,
          # single model). Leak profile = cath_ddg (same held-out CATH-test antibodies).
          "ba_ddg_cath": REPO / "config" / "inference_ba-ddg_cath.json"}
# mode -> leak_matrix.json key
_LEAK_KEY = {"ba_ddg": "ba_ddg", "ba_ddg_cath": "cath_ddg"}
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


def make_entry_multi(data, seq_map, muts, cid):
    """A MULTI-point-mutation combo -> a transformed BA-DDG data dict (mirrors make_entry, but sets
    several positions in aa_mut at once; BA-DDG's mut_flag=(aa!=aa_mut) already supports >1 mutation,
    as trained on SKEMPI multi-mutations). Returns None if any mut is unmappable or the resulting
    mut_flag count != len(muts) (a mt that equals the structure WT, or two muts on one residue)."""
    d = copy.deepcopy(data)
    aa_mut = d["aa"].clone()
    for m in muts:
        key = (m["chain"], int(m["label_seq"]))
        if key not in seq_map:
            return None
        aa_mut[seq_map[key]] = one_to_index(m["mt_aa"])
    d["aa_mut"] = aa_mut
    d["mut_flag"] = (d["aa"] != d["aa_mut"])
    if int(d["mut_flag"].sum().item()) != len(muts):
        return None
    import numpy as np
    d["ddG"] = np.float32(0.0)
    d["dG_wt"] = np.float32(0.0)
    d["dG_mut"] = np.float32(0.0)
    d["id"] = 0
    d["complex"] = cid
    d["num_muts"] = len(muts)
    d["mutstr"] = ";".join(f"{m['chain']}{int(m['label_seq'])}{m['mt_aa']}" for m in muts)
    return TFM(d)


def load_multimut_candidates(path):
    """cache/multimut_candidates.jsonl -> {cid: [combo, ...]} (combo = {combo_id, n_mut, muts, ...})."""
    cands = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                cands[str(rec["cid"])] = rec["combos"]
    return cands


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


def leak_folds(cid, leak_json, nfolds, mode="ba_ddg"):
    if not leak_json:
        return list(range(nfolds)), False
    info = leak_json.get(_LEAK_KEY.get(mode, "ba_ddg"), {}).get(_leak_key(cid))
    if info is None:
        return list(range(nfolds)), False
    if mode == "ba_ddg_cath":
        # CATH-split ensemble: no per-fold CV to pick; always use the single model, carry leak flag
        return list(range(nfolds)), bool(info.get("leak", False))
    if info.get("safe_folds"):
        return info["safe_folds"], False
    return list(range(nfolds)), True


@torch.no_grad()
def _run_multimut(a):
    """Score the SHARED multi-mutation candidate list (cache/multimut_candidates.jsonl) with BA-DDG.
    Incremental / resumable / sharded like the foldx_reg path; leakage ignored (training pseudo-labels).
    Output CSV columns: cid, combo_id, n_mut, ddg, ckpt."""
    import csv as _csv
    import time as _time
    cands = load_multimut_candidates(a.candidates)
    cids = sorted(cands.keys())
    if a.cid_shard:
        si, sn = (int(x) for x in a.cid_shard.split("/"))
        cids = cids[si::sn]
    n_combo = sum(len(cands[c]) for c in cids)
    print(f"[{a.mode}] multimut universe: {len(cids)} cids, {n_combo} combos"
          f"{f' (shard {a.cid_shard})' if a.cid_shard else ''}", flush=True)

    cv, nfolds = load_cv(a.mode, a.device)
    collate = MPNNPaddingCollate()
    folds = list(range(nfolds))
    ckpt = f"{a.mode}[folds={'+'.join(map(str, folds))}]"
    print(f"[{a.mode}] model loaded ({nfolds} folds) on {a.device}", flush=True)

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
        writer.writerow(["cid", "combo_id", "n_mut", "ddg", "ckpt"]); fh.flush()

    target = set(cids)
    _score_t0 = _time.time()
    n_total = new_done = n_skip = n_drop = 0
    stopped_early = False
    for cid in cids:
        if cid in done:
            continue
        if a.max_new_cids and new_done >= a.max_new_cids:
            stopped_early = True
            print(f"[{a.mode}] reached --max-new-cids={a.max_new_cids}; exit for fresh restart "
                  f"(resets accumulated GPU memory)", flush=True)
            break
        combos = cands[cid]
        try:
            data, seq_map = parse_structure(cid, None, foldx=True)   # ab/ag from graph node_side
            cid_rows = []
            for i in range(0, len(combos), a.batch):
                chunk = combos[i:i + a.batch]
                entries, meta = [], []
                for c in chunk:
                    e = make_entry_multi(data, seq_map, c["muts"], cid)
                    if e is None:
                        n_drop += 1
                        continue
                    entries.append(e); meta.append((c["combo_id"], c["n_mut"]))
                if not entries:
                    continue
                preds = score_chunk(cv, folds, collate, entries, a.device)
                for (cbid, nm), vals in zip(meta, preds):
                    cid_rows.append([cid, cbid, nm,
                                     (sum(vals) / len(vals)) if vals else float("nan"), ckpt])
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            n_skip += 1
            print(f"[{a.mode}] {cid}: OOM after full split -> SKIP this pass", flush=True)
            continue
        writer.writerows(cid_rows); fh.flush()
        del data, seq_map
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        n_total += len(cid_rows); new_done += 1
        print(f"[{a.mode}] {cid}: {len(cid_rows)}/{len(combos)} combos scored", flush=True)
    fh.close()
    print(f"[SCORE_SEC] {a.mode} {_time.time() - _score_t0:.4f}", flush=True)
    print(f"[{a.mode}] this run: {new_done} new cids ({n_total} rows), {n_skip} OOM-skipped, "
          f"{n_drop} combos dropped (unmappable) -> {out_path}", flush=True)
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


@torch.no_grad()
def _run_epistasis(a):
    """Score the EXPERIMENTAL epistasis eval variants (adali_landscape / DMS-multi / de-novo design;
    cache/epistasis_labels.json) with BA-DDG, LEAK-AWARE: each cid is scored only by its safe SKEMPI
    CV folds (bench/leakage/leak_matrix.json -> ba_ddg); fully-leaking cids (safe_folds==[]) fall back
    to all folds but are flagged leak=True so downstream plotting can exclude them.
    Output CSV: cid, combo_id, src, ab, n_mut, binding, ddg, ddg_exp, leak, folds."""
    import csv as _csv
    import time as _time
    from bench.lib.epistasis_rows import build_epistasis_combos

    by_cid, n_drop = build_epistasis_combos(a.epi_labels)
    cids = sorted(by_cid.keys())
    if a.cid_shard:
        si, sn = (int(x) for x in a.cid_shard.split("/"))
        cids = cids[si::sn]
    n_combo = sum(len(by_cid[c]) for c in cids)
    print(f"[{a.mode}] epistasis universe: {len(cids)} cids, {n_combo} variants "
          f"({n_drop} dropped unmappable){f' (shard {a.cid_shard})' if a.cid_shard else ''}", flush=True)

    leak_json = json.loads(Path(a.leak_json).read_text()) if Path(a.leak_json).exists() else None
    cv, nfolds = load_cv(a.mode, a.device)
    collate = MPNNPaddingCollate()
    print(f"[{a.mode}] model loaded ({nfolds} folds) on {a.device}", flush=True)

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
        writer.writerow(["cid", "combo_id", "src", "ab", "n_mut", "binding",
                         "ddg", "ddg_exp", "leak", "folds"]); fh.flush()

    _score_t0 = _time.time()
    n_total = new_done = n_dropm = 0
    for cid in cids:
        if str(cid) in done:
            continue
        combos = by_cid[cid]
        ab, ag = ab_ag_chains(cid)                       # authoritative ab/ag from complex JSON
        model = PDBParser(QUIET=True).get_structure(cid, str(resolve_pdb(cid)))[0]
        data, seq_map = parse_biopython_structure(model, antibody_chain_id=ab, antigen_chain_id=ag)
        folds, is_leak = leak_folds(cid, leak_json, nfolds, a.mode)   # safe_folds only (leak-minimised)
        cid_rows = []
        for i in range(0, len(combos), a.batch):
            chunk = combos[i:i + a.batch]
            entries, meta = [], []
            for c in chunk:
                e = make_entry_multi(data, seq_map, c["muts"], cid)
                if e is None:
                    n_dropm += 1
                    continue
                entries.append(e); meta.append(c)
            if not entries:
                continue
            preds = score_chunk(cv, folds, collate, entries, a.device)
            for c, vals in zip(meta, preds):
                cid_rows.append([cid, c["combo_id"], c["src"], c["ab"], c["n_mut"], c["binding"],
                                 (sum(vals) / len(vals)) if vals else float("nan"),
                                 c["ddg_exp"], bool(is_leak), "+".join(map(str, folds))])
        writer.writerows(cid_rows); fh.flush()
        del data, seq_map
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        n_total += len(cid_rows); new_done += 1
        print(f"[{a.mode}] {cid}: {len(cid_rows)}/{len(combos)} variants, folds={folds}, "
              f"leak={is_leak}", flush=True)
    fh.close()
    print(f"[SCORE_SEC] {a.mode} {_time.time() - _score_t0:.4f}", flush=True)
    print(f"[{a.mode}] epistasis: {new_done} new cids ({n_total} rows), {n_dropm} unmappable "
          f"-> {out_path}", flush=True)
    return 0


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ba_cycle", "ba_ddg", "ba_ddg_cath"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--leak-json", default="bench/leakage/leak_matrix.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pred", action="store_true", help="predicted-structure benchmark")
    ap.add_argument("--rows", choices=["dms", "foldx_reg", "foldx_all", "dms_all", "multimut",
                                       "epistasis"],
                    default="dms",
                    help="row universe: dms benchmark (default) | foldx_reg (cache/graphs_reg "
                         "FoldX-labelled cells, BA-DDG pseudo-labelling) | foldx_all (ALL "
                         "cache/graphs_reg nodes x non-WT AA) | dms_all (ALL cache/dms_graphs nodes "
                         "x non-WT AA) | multimut (double/triple combos from --candidates jsonl) | "
                         "epistasis (experimental adali/DMS-multi/design variants from --epi-labels, "
                         "LEAK-AWARE). foldx_all/dms_all/multimut = leakage ignored")
    ap.add_argument("--candidates", default=str(C.CACHE_DIR / "multimut_candidates.jsonl"),
                    help="multimut: shared candidate-combo jsonl (build_multimut_candidates.py)")
    ap.add_argument("--epi-labels", default=str(C.CACHE_DIR / "epistasis_labels.json"),
                    help="epistasis: experimental multi-mutation label cache (build_epistasis_labels.py)")
    ap.add_argument("--cid-shard", default=None,
                    help="'i/N' (foldx_reg/foldx_all/dms_all/multimut): score cids[i::N] for multi-GPU sharding")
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
    if a.rows == "multimut":
        return _run_multimut(a)
    if a.rows == "epistasis":
        return _run_epistasis(a)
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
    if a.mode in ("ba_ddg", "ba_ddg_cath") and not foldx and not allnode and Path(a.leak_json).exists():  # foldx/allnode ignore leakage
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
                else leak_folds(cid, leak_json, nfolds, a.mode)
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
