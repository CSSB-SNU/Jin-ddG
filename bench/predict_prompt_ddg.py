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


class MultiMutDataset(torch.utils.data.Dataset):
    """One item per MULTI-point-mutation combo for one complex. Mirrors SkempiDataset multi-mut
    handling: sets several mut_flag/aa_mut positions at once (Prompt-DDG's DDG_RDE_Network was trained
    on SKEMPI multi-mutations, and selected_region_fixed_size_patch centres the 128-residue patch on
    the whole mutated set). combo_id/n_mut are recovered after collate via the int `item_idx`."""

    def __init__(self, pdb_path, combos):
        structure = PDBParser(QUIET=True).get_structure(None, str(pdb_path))
        self.data, self.seq_map = parse_biopython_structure(structure[0])
        self.items = []
        for c in combos:
            keys = [(m["chain"], int(m["label_seq"])) for m in c["muts"]]
            if all(k in self.seq_map for k in keys):
                self.items.append((c["combo_id"], int(c["n_mut"]), c["muts"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _combo_id, _n_mut, muts = self.items[i]
        d = copy.deepcopy(self.data)
        d["mut_flag"] = torch.zeros(size=d["aa"].shape, dtype=torch.bool)
        d["aa_mut"] = d["aa"].clone()
        for m in muts:
            idx = self.seq_map[(m["chain"], int(m["label_seq"]))]
            d["aa_mut"][idx] = one_to_index(m["mt_aa"])
            d["mut_flag"][idx] = True
        d = TFM(d)
        d["ddG"] = 0
        d["item_idx"] = i
        return d


class EpiMutDataset(torch.utils.data.Dataset):
    """One item per EXPERIMENTAL epistasis eval variant (adali/DMS-multi/design) for one complex.
    Mirrors MultiMutDataset but carries the combo metadata (src/ab/n_mut/binding/ddg_exp) recovered
    after collate via the int `item_idx`."""

    def __init__(self, pdb_path, combos):
        structure = PDBParser(QUIET=True).get_structure(None, str(pdb_path))
        self.data, self.seq_map = parse_biopython_structure(structure[0])
        self.items = []
        for c in combos:
            keys = [(m["chain"], int(m["label_seq"])) for m in c["muts"]]
            if all(k in self.seq_map for k in keys):
                self.items.append(c)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c = self.items[i]
        d = copy.deepcopy(self.data)
        d["mut_flag"] = torch.zeros(size=d["aa"].shape, dtype=torch.bool)
        d["aa_mut"] = d["aa"].clone()
        for m in c["muts"]:
            idx = self.seq_map[(m["chain"], int(m["label_seq"]))]
            d["aa_mut"][idx] = one_to_index(m["mt_aa"])
            d["mut_flag"][idx] = True
        d = TFM(d)
        d["ddG"] = 0
        d["item_idx"] = i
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


def _run_foldx(a, df, cv, nfolds, collate, DataLoader, _time):
    """foldx_reg pseudo-labelling: incremental, resumable, sharded CSV (mirrors predict_ba).

    leakage is ignored (every cid scored by all `nfolds`). Output is appended per-cid so a crash /
    OOM / time-limit never loses scored work; on resume cids already in the CSV are skipped. Exit 3
    (non-zero) while any cid remains so a retry wrapper restarts a FRESH process (memory reset)."""
    import csv as _csv

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            done = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
            print(f"[prompt_ddg] resume: {len(done)} cids already in {out_path}, skipping", flush=True)
        except Exception as e:
            print(f"[prompt_ddg] resume read failed ({e}); appending fresh", flush=True)
    fh = open(out_path, "a", newline="")
    writer = _csv.writer(fh)
    if out_path.stat().st_size == 0:
        writer.writerow(["cid", "node_idx", "aa_idx", "ddg", "leak", "ckpt"]); fh.flush()

    ckpt_tag = f"prompt_ddg[folds={'+'.join(map(str, range(nfolds)))}]"
    target = set(str(c) for c in df.cid.unique())
    _score_t0 = _time.time()
    n_total = new_done = n_skip = 0
    stopped_early = False
    for cid, grp in df.groupby("cid"):
        if str(cid) in done:
            continue
        if a.max_new_cids and new_done >= a.max_new_cids:
            stopped_early = True
            print(f"[prompt_ddg] reached --max-new-cids={a.max_new_cids}; exit for fresh restart "
                  f"(resets accumulated GPU memory)", flush=True)
            break
        rows = list(grp.itertuples(index=False))
        try:
            ds = MutDataset(resolve_pdb(cid), rows)
            loader = DataLoader(ds, batch_size=a.batch, shuffle=False, collate_fn=collate)
            acc = {}                              # (ni,aa) -> [per-fold preds]
            for batch in loader:
                nis = batch["node_idx"]; aas = batch["aa_idx"]
                batch = recursive_to(batch, a.device)
                for f in range(nfolds):
                    model, _, _ = cv.get(f)
                    model.eval()
                    _, od = model(batch)
                    for j, dd in enumerate(od["ddG_pred"].cpu().tolist()):
                        acc.setdefault((int(nis[j]), int(aas[j])), []).append(dd)
        except RuntimeError as e:                # OOM -> skip this cid this pass (retry on resume)
            if "out of memory" not in str(e).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            n_skip += 1
            print(f"[prompt_ddg] {cid}: OOM -> SKIP this pass (retried on fresh resume)", flush=True)
            continue
        cid_rows = [[cid, ni, aa, sum(vals) / len(vals), False, ckpt_tag]
                    for (ni, aa), vals in acc.items()]
        writer.writerows(cid_rows); fh.flush()       # persist this cid before moving on
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        n_total += len(cid_rows); new_done += 1
        print(f"[prompt_ddg] {cid}: {len(acc)}/{len(rows)} muts scored", flush=True)
    fh.close()
    print(f"[SCORE_SEC] prompt_ddg {_time.time() - _score_t0:.4f}", flush=True)
    print(f"[prompt_ddg] this run: {new_done} new cids ({n_total} rows), {n_skip} skipped -> {out_path}",
          flush=True)
    try:
        done_now = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
    except Exception:
        done_now = done
    remaining = target - done_now
    if remaining:
        print(f"[prompt_ddg] {len(remaining)}/{len(target)} cids remaining "
              f"(stopped_early={stopped_early}, skipped_this_pass={n_skip}) -> exit 3 (fresh resume)",
              flush=True)
        return 3
    print(f"[prompt_ddg] shard COMPLETE: all {len(target)} cids done", flush=True)
    return 0


def _run_multimut(a, cv, nfolds, collate, DataLoader, _time):
    """Score the SHARED multi-mutation candidate list (cache/multimut_candidates.jsonl) with Prompt-DDG.
    Incremental / resumable / sharded like _run_foldx; leakage ignored (training pseudo-labels).
    Output CSV columns: cid, combo_id, n_mut, ddg, ckpt."""
    import csv as _csv
    import json as _json

    cands = {}
    with open(a.candidates) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = _json.loads(line)
                cands[str(rec["cid"])] = rec["combos"]
    cids = sorted(cands.keys())
    if a.cid_shard:
        si, sn = (int(x) for x in a.cid_shard.split("/"))
        cids = cids[si::sn]
    n_combo = sum(len(cands[c]) for c in cids)
    print(f"[prompt_ddg] multimut universe: {len(cids)} cids, {n_combo} combos"
          f"{f' (shard {a.cid_shard})' if a.cid_shard else ''}", flush=True)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            done = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
            print(f"[prompt_ddg] resume: {len(done)} cids already in {out_path}, skipping", flush=True)
        except Exception as e:
            print(f"[prompt_ddg] resume read failed ({e}); appending fresh", flush=True)
    fh = open(out_path, "a", newline="")
    writer = _csv.writer(fh)
    if out_path.stat().st_size == 0:
        writer.writerow(["cid", "combo_id", "n_mut", "ddg", "ckpt"]); fh.flush()

    ckpt_tag = f"prompt_ddg[folds={'+'.join(map(str, range(nfolds)))}]"
    target = set(cids)
    _score_t0 = _time.time()
    n_total = new_done = n_skip = 0
    stopped_early = False
    for cid in cids:
        if cid in done:
            continue
        if a.max_new_cids and new_done >= a.max_new_cids:
            stopped_early = True
            print(f"[prompt_ddg] reached --max-new-cids={a.max_new_cids}; exit for fresh restart",
                  flush=True)
            break
        combos = cands[cid]
        try:
            ds = MultiMutDataset(resolve_pdb(cid), combos)
            loader = DataLoader(ds, batch_size=a.batch, shuffle=False, collate_fn=collate)
            acc = {}                              # item_idx -> [per-fold preds]
            for batch in loader:
                iidx = batch["item_idx"]
                batch = recursive_to(batch, a.device)
                for f in range(nfolds):
                    model, _, _ = cv.get(f)
                    model.eval()
                    _, od = model(batch)
                    for j, dd in enumerate(od["ddG_pred"].cpu().tolist()):
                        acc.setdefault(int(iidx[j]), []).append(dd)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            n_skip += 1
            print(f"[prompt_ddg] {cid}: OOM -> SKIP this pass (retried on fresh resume)", flush=True)
            continue
        cid_rows = []
        for ii, vals in acc.items():
            combo_id, n_mut, _ = ds.items[ii]
            cid_rows.append([cid, combo_id, n_mut, sum(vals) / len(vals), ckpt_tag])
        writer.writerows(cid_rows); fh.flush()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        n_total += len(cid_rows); new_done += 1
        print(f"[prompt_ddg] {cid}: {len(cid_rows)}/{len(combos)} combos scored", flush=True)
    fh.close()
    print(f"[SCORE_SEC] prompt_ddg {_time.time() - _score_t0:.4f}", flush=True)
    print(f"[prompt_ddg] this run: {new_done} new cids ({n_total} rows), {n_skip} skipped -> {out_path}",
          flush=True)
    try:
        done_now = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
    except Exception:
        done_now = done
    remaining = target - done_now
    if remaining:
        print(f"[prompt_ddg] {len(remaining)}/{len(target)} cids remaining "
              f"(stopped_early={stopped_early}, skipped_this_pass={n_skip}) -> exit 3 (fresh resume)",
              flush=True)
        return 3
    print(f"[prompt_ddg] shard COMPLETE: all {len(target)} cids done", flush=True)
    return 0


def _run_epistasis(a, cv, nfolds, collate, DataLoader, _time):
    """Score the EXPERIMENTAL epistasis eval variants (adali_landscape / DMS-multi / de-novo design;
    cache/epistasis_labels.json) with Prompt-DDG, LEAK-AWARE: each cid is scored only by its safe
    SKEMPI CV folds (bench/leakage/leak_matrix.json -> prompt_ddg); fully-leaking cids (safe_folds==[])
    fall back to all folds but are flagged leak=True so downstream plotting can exclude them.
    Output CSV: cid, combo_id, src, ab, n_mut, binding, ddg, ddg_exp, leak, folds."""
    import csv as _csv
    from bench.lib.epistasis_rows import build_epistasis_combos

    by_cid, n_drop = build_epistasis_combos(a.epi_labels)
    cids = sorted(by_cid.keys())
    if a.cid_shard:
        si, sn = (int(x) for x in a.cid_shard.split("/"))
        cids = cids[si::sn]
    n_combo = sum(len(by_cid[c]) for c in cids)
    print(f"[prompt_ddg] epistasis universe: {len(cids)} cids, {n_combo} variants "
          f"({n_drop} dropped unmappable){f' (shard {a.cid_shard})' if a.cid_shard else ''}", flush=True)

    leak_json = json.loads(Path(a.leak_json).read_text()) if Path(a.leak_json).exists() else None

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            done = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
            print(f"[prompt_ddg] resume: {len(done)} cids already in {out_path}, skipping", flush=True)
        except Exception as e:
            print(f"[prompt_ddg] resume read failed ({e}); appending fresh", flush=True)
    fh = open(out_path, "a", newline="")
    writer = _csv.writer(fh)
    if out_path.stat().st_size == 0:
        writer.writerow(["cid", "combo_id", "src", "ab", "n_mut", "binding",
                         "ddg", "ddg_exp", "leak", "folds"]); fh.flush()

    _score_t0 = _time.time()
    n_total = new_done = 0
    for cid in cids:
        if str(cid) in done:
            continue
        ds = EpiMutDataset(resolve_pdb(cid), by_cid[cid])
        folds, is_leak = leak_folds(cid, leak_json, nfolds)     # safe_folds only (leak-minimised)
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, collate_fn=collate)
        acc = {}                              # item_idx -> [per-fold preds]
        for batch in loader:
            iidx = batch["item_idx"]
            batch = recursive_to(batch, a.device)
            for f in folds:
                model, _, _ = cv.get(f)
                model.eval()
                _, od = model(batch)
                for j, dd in enumerate(od["ddG_pred"].cpu().tolist()):
                    acc.setdefault(int(iidx[j]), []).append(dd)
        cid_rows = []
        for ii, vals in acc.items():
            c = ds.items[ii]
            cid_rows.append([cid, c["combo_id"], c["src"], c["ab"], c["n_mut"], c["binding"],
                             sum(vals) / len(vals), c["ddg_exp"], bool(is_leak),
                             "+".join(map(str, folds))])
        writer.writerows(cid_rows); fh.flush()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        n_total += len(cid_rows); new_done += 1
        print(f"[prompt_ddg] {cid}: {len(cid_rows)}/{len(by_cid[cid])} variants, folds={folds}, "
              f"leak={is_leak}", flush=True)
    fh.close()
    print(f"[SCORE_SEC] prompt_ddg {_time.time() - _score_t0:.4f}", flush=True)
    print(f"[prompt_ddg] epistasis: {new_done} new cids ({n_total} rows) -> {out_path}", flush=True)
    return 0


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leak-json", default="bench/leakage/leak_matrix.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pred", action="store_true", help="predicted-structure benchmark")
    ap.add_argument("--rows", choices=["dms", "foldx_reg", "multimut", "epistasis"], default="dms",
                    help="row universe: dms benchmark (default) | foldx_reg (ALL cache/graphs_reg "
                         "FoldX-labelled cells, Prompt-DDG pseudo-labelling) | multimut (double/triple "
                         "combos from --candidates jsonl) | epistasis (experimental adali/DMS-multi/"
                         "design variants from --epi-labels, LEAK-AWARE). foldx_reg/multimut = leakage "
                         "ignored")
    ap.add_argument("--candidates", default=str(C.CACHE_DIR / "multimut_candidates.jsonl"),
                    help="multimut: shared candidate-combo jsonl (build_multimut_candidates.py)")
    ap.add_argument("--epi-labels", default=str(C.CACHE_DIR / "epistasis_labels.json"),
                    help="epistasis: experimental multi-mutation label cache (build_epistasis_labels.py)")
    ap.add_argument("--cid-shard", default=None,
                    help="'i/N' (foldx_reg/multimut): score cids[i::N] for multi-GPU sharding")
    ap.add_argument("--max-new-cids", type=int, default=0,
                    help=">0: process at most this many NEW cids then exit non-zero, so a retry "
                         "wrapper restarts a FRESH process (resets accumulated GPU memory)")
    a = ap.parse_args()
    args = Namespace(**PARAM)
    nfolds = args.num_cvfolds

    foldx = a.rows == "foldx_reg"
    multimut = a.rows == "multimut"
    epistasis = a.rows == "epistasis"
    if epistasis:
        df = None
        leak_json = None
    elif foldx:
        from bench.lib.rows_foldx import build_foldx_reg_rows, foldx_reg_cids
        cids = foldx_reg_cids()
        if a.cid_shard:
            si, sn = (int(x) for x in a.cid_shard.split("/"))
            cids = cids[si::sn]
        df = build_foldx_reg_rows(cids)
        print(f"[prompt_ddg] foldx_reg universe: {df.cid.nunique()} cids, {len(df)} cells"
              f"{f' (shard {a.cid_shard})' if a.cid_shard else ''}", flush=True)
        leak_json = None
    elif multimut:
        df = None
        leak_json = None
    else:
        df = pred_rows() if a.pred else build_rows()
        leak_json = json.loads(Path(a.leak_json).read_text()) if Path(a.leak_json).exists() else None

    cv = CrossValidation(config=args, num_cvfolds=nfolds, model_factory=DDG_RDE_Network).to(a.device)
    cv.load_state_dict(torch.load(a.ckpt, map_location=a.device))
    print(f"[prompt_ddg] model loaded ({nfolds} folds) on {a.device}", flush=True)
    collate = PaddingCollate()
    from torch.utils.data import DataLoader

    import time as _time

    if epistasis:
        return _run_epistasis(a, cv, nfolds, collate, DataLoader, _time)
    if multimut:
        return _run_multimut(a, cv, nfolds, collate, DataLoader, _time)
    if foldx:
        return _run_foldx(a, df, cv, nfolds, collate, DataLoader, _time)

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
