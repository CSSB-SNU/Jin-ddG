#!/usr/bin/env python3
"""RDE-PPI (luost26/RDE-PPI) ddG predictions on the DMS benchmark.

Two models from one repo:
  --mode rdenet    : RDE-Network, SUPERVISED on SKEMPI v2 (3-fold CV). The released
                     DDG_RDE_Network_30k.pt holds all 3 fold models. Leak-aware: per DMS
                     cid we average only the fold model(s) that did NOT train on a >=40%
                     antigen match (from bench/leakage/leak_matrix.json); if none is safe we
                     average all 3 and mark leak=True. (Driven directly via PMDataset.)
  --mode rdelinear : RDE-Linear, UNSUPERVISED entropy + shipped linear coefficients
                     (data/rdelinear_params.csv). leak=False. Shells out per cid to the
                     repo's tested pointmut_analysis_entropy.py and parses its CSV.

Mutation string = '{wt}{chain}{label_seq}{mt}' (the resolved PDB is label_seq-numbered);
receptor = antigen chains, ligand = antibody chains. RDE ddG sign is SKEMPI convention
(mut-wt, higher = destabilizing) -> matches exp_ddg; verified post-hoc by correlation sign.

  srun -p gpu --gres=gpu:A6000:1 -c 4 --mem=24G \
    /home/psh/mambaforge/envs/RDE/bin/python -m bench.predict_rde --mode rdenet \
    --ckpt bench/weights/rde/DDG_RDE_Network_30k.pt --out bench/per_model/rde_network.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

import config as C
from bench.lib.build_extra_pdb import resolve_pdb
from bench.lib.chains import ab_ag_chains
from bench.lib.pred_io import pred_ab_ag, pred_pdb, pred_rows
from bench.lib.rows import build_rows

_AB2CID = None


def _leak_key(cid):
    """pred rows use antibody-name cids (ABC103_...); leak_matrix is keyed by crystal cid."""
    global _AB2CID
    if _AB2CID is None:
        _AB2CID = C.dms_antibody_cids()
    return _AB2CID.get(cid, cid)

REPO = Path(__file__).resolve().parent / "repos" / "RDE-PPI"
sys.path.insert(0, str(REPO))


def cid_mutations(grp):
    """benchmark rows of one cid -> (mutstr_list, {mutstr:(node_idx,aa_idx)})."""
    muts, m2k = [], {}
    for r in grp.itertuples(index=False):
        ms = f"{r.wt_aa}{r.chain}{int(r.label_seq)}{r.mt_aa}"
        muts.append(ms)
        m2k[ms] = (int(r.node_idx), int(r.aa_idx))
    return muts, m2k


def leak_folds(cid: str, leak_json, num_folds: int):
    """(folds_to_use, is_leak) for a cid. Default (no leak info) -> all folds, leak=False."""
    if not leak_json:
        return list(range(num_folds)), False
    info = leak_json.get("rde_network", {}).get(_leak_key(cid))
    if info is None:
        return list(range(num_folds)), False
    safe = info.get("safe_folds")
    if safe:
        return safe, False
    return list(range(num_folds)), True   # all folds leak -> use all, flag


# --------------------------------------------------------------------------- #
# RDE-Network (supervised), fold-aware
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_rdenet(df, ckpt_path, leak_json, device, batch_size=16, pred=False):
    from torch.utils.data import DataLoader
    from rde.datasets.pointmut import PMDataset
    from rde.utils.data import PaddingCollate
    from rde.utils.train import CrossValidation, recursive_to
    from rde.utils.transforms import SelectedRegionFixedSizePatch
    from rde.models.rde_ddg import DDG_RDE_Network

    ckpt = torch.load(ckpt_path, map_location="cpu")
    num_folds = len(ckpt["model"]["models"])
    # the DDG model loads its RDE base checkpoint from cfg.model.rde_checkpoint (a path
    # relative to the repo cwd); point it at the RDE.pt sitting beside the DDG ckpt.
    ckpt["config"].model.rde_checkpoint = str(Path(ckpt_path).resolve().parent / "RDE.pt")
    cv_mgr = CrossValidation(model_factory=DDG_RDE_Network, config=ckpt["config"],
                             num_cvfolds=num_folds).to(device)
    cv_mgr.load_state_dict(ckpt["model"])

    import time as _time
    _score_t0 = _time.time()                         # inference-only (struct parse + forwards)
    out_rows = []
    for cid, grp in df.groupby("cid"):
        ab, ag = (pred_ab_ag(cid, df) if pred else ab_ag_chains(cid, df))
        muts, m2k = cid_mutations(grp)
        folds, is_leak = leak_folds(cid, leak_json, num_folds)
        ds = PMDataset(pdb_path=str(pred_pdb(cid) if pred else resolve_pdb(cid)), mutations=muts,
                       receptor_chains=ag, ligand_chains=ab,
                       extra_transform_list=[SelectedRegionFixedSizePatch("mut_flag", 128)])
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=PaddingCollate())
        acc = {}                       # mutstr -> [preds over folds]
        for batch in loader:
            batch = recursive_to(batch, device)
            for f in folds:
                model, _, _ = cv_mgr.get(f)
                model.eval()
                _, od = model(batch)
                for ms, dd in zip(batch["mutstr"], od["ddG_pred"].cpu().tolist()):
                    acc.setdefault(ms, []).append(dd)
        for ms, (ni, aa) in m2k.items():
            vals = acc.get(ms, [])
            out_rows.append({"cid": cid, "node_idx": ni, "aa_idx": aa,
                             "ddg": (sum(vals) / len(vals)) if vals else float("nan"),
                             "leak": bool(is_leak),
                             "ckpt": f"rde_network[folds={'+'.join(map(str, folds))}]"})
        print(f"[rde-net] {cid}: {len(grp)} muts, folds={folds}, leak={is_leak}", flush=True)
    print(f"[SCORE_SEC] rde_network {_time.time() - _score_t0:.4f}", flush=True)
    return pd.DataFrame(out_rows)


# --------------------------------------------------------------------------- #
# RDE-Network PSEUDO-LABELLING over FoldX/SKEMPI cells (incremental, resumable, sharded)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_rdenet_pseudo(cids, rows_fn, ab_ag_fn, pdb_fn, ckpt_path, device, out_path,
                      batch_size=16, max_new_cids=0):
    """Score every (node, target-AA) cell of each cid with RDE-Network (ALL folds averaged,
    leak=False) and append per-cid to a resumable CSV. rows_fn(cid)->DataFrame[cid,chain,
    label_seq,wt_aa,mt_aa,node_idx,aa_idx]; ab_ag_fn(cid)->(ab_chains, ag_chains); pdb_fn(cid)->path.
    Mirrors predict_prompt_ddg's foldx_reg writer so a crash/OOM/time-limit never loses work."""
    import csv as _csv
    import time as _time
    from torch.utils.data import DataLoader
    from rde.datasets.pointmut import PMDataset
    from rde.utils.data import PaddingCollate
    from rde.utils.train import CrossValidation, recursive_to
    from rde.utils.transforms import SelectedRegionFixedSizePatch
    from rde.models.rde_ddg import DDG_RDE_Network

    ckpt = torch.load(ckpt_path, map_location="cpu")
    num_folds = len(ckpt["model"]["models"])
    ckpt["config"].model.rde_checkpoint = str(Path(ckpt_path).resolve().parent / "RDE.pt")
    cv_mgr = CrossValidation(model_factory=DDG_RDE_Network, config=ckpt["config"],
                             num_cvfolds=num_folds).to(device)
    cv_mgr.load_state_dict(ckpt["model"])
    tag = f"rde_network[folds={'+'.join(map(str, range(num_folds)))}]"

    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            done = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
            print(f"[rde-pseudo] resume: {len(done)} cids already in {out_path}", flush=True)
        except Exception as e:
            print(f"[rde-pseudo] resume read failed ({e}); appending fresh", flush=True)
    fh = open(out_path, "a", newline=""); writer = _csv.writer(fh)
    if out_path.stat().st_size == 0:
        writer.writerow(["cid", "node_idx", "aa_idx", "ddg", "leak", "ckpt"]); fh.flush()

    t0 = _time.time(); new_done = n_skip = n_total = 0
    for cid in cids:
        if str(cid) in done:
            continue
        if max_new_cids and new_done >= max_new_cids:
            print(f"[rde-pseudo] reached --max-new-cids={max_new_cids}; exit for fresh restart",
                  flush=True)
            break
        grp = rows_fn(cid)
        if grp is None or len(grp) == 0:
            n_skip += 1; continue
        muts, m2k = cid_mutations(grp)
        ab, ag = ab_ag_fn(cid)
        try:
            ds = PMDataset(pdb_path=str(pdb_fn(cid)), mutations=muts,
                           receptor_chains=ag, ligand_chains=ab,
                           extra_transform_list=[SelectedRegionFixedSizePatch("mut_flag", 128)])
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=PaddingCollate())
            acc = {}
            for batch in loader:
                batch = recursive_to(batch, device)
                for f in range(num_folds):
                    model, _, _ = cv_mgr.get(f); model.eval()
                    _, od = model(batch)
                    for ms, dd in zip(batch["mutstr"], od["ddG_pred"].cpu().tolist()):
                        acc.setdefault(ms, []).append(dd)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            n_skip += 1
            print(f"[rde-pseudo] {cid}: OOM -> SKIP this pass (retry on resume)", flush=True)
            continue
        cid_rows = [[cid, ni, aa, (sum(acc[ms]) / len(acc[ms])) if acc.get(ms) else float("nan"),
                     False, tag] for ms, (ni, aa) in m2k.items()]
        writer.writerows(cid_rows); fh.flush()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        new_done += 1; n_total += len(cid_rows)
        print(f"[rde-pseudo] {cid}: {len(acc)}/{len(muts)} muts scored ({new_done} cids this run)",
              flush=True)
    fh.close()
    print(f"[SCORE_SEC] rde_pseudo {_time.time() - t0:.4f}", flush=True)
    try:
        done_now = set(pd.read_csv(out_path, usecols=["cid"]).cid.astype(str))
    except Exception:
        done_now = done
    remaining = [c for c in cids if str(c) not in done_now]
    print(f"[rde-pseudo] this run: {new_done} new cids ({n_total} rows), {n_skip} skipped; "
          f"{len(remaining)} of {len(cids)} still TODO -> {out_path}", flush=True)
    return len(remaining)


# --------------------------------------------------------------------------- #
# RDE-Linear (unsupervised) -- shell out to the repo's entropy script per cid
# --------------------------------------------------------------------------- #
def run_rdelinear(df, ckpt_path, device, work_tag="rde_linear", pred=False):
    import yaml
    work = C.HERE / "bench" / "inputs" / "rde_linear" / work_tag
    work.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for cid, grp in df.groupby("cid"):
        ab, ag = (pred_ab_ag(cid, df) if pred else ab_ag_chains(cid, df))
        muts, m2k = cid_mutations(grp)
        cfg = {"checkpoint": str(Path(ckpt_path).resolve()),
               "pdb": str(pred_pdb(cid) if pred else resolve_pdb(cid)),
               "receptor_chains": ag, "ligand_chains": ab, "mutations": muts}
        cfg_p = work / f"{cid}.yml"
        cfg_p.write_text(yaml.safe_dump(cfg))
        out_csv = work / f"{cid}.csv"
        cmd = [sys.executable, str(REPO / "pointmut_analysis_entropy.py"), str(cfg_p),
               "-o", str(out_csv), "--device", device]
        subprocess.run(cmd, cwd=str(REPO), check=True)
        res = pd.read_csv(out_csv)
        pred = dict(zip(res["mutstr"], res["ddG_pred"]))
        for ms, (ni, aa) in m2k.items():
            out_rows.append({"cid": cid, "node_idx": ni, "aa_idx": aa,
                             "ddg": float(pred.get(ms, float("nan"))),
                             "leak": False, "ckpt": "rde_linear"})
        print(f"[rde-lin] {cid}: {len(grp)} muts scored", flush=True)
    return pd.DataFrame(out_rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["rdenet", "rdelinear"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leak-json", default="bench/leakage/leak_matrix.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1,
                    help="split mutations (dms) or cids (foldx_reg/skempi_reg) into N shards; one per GPU")
    ap.add_argument("--pred", action="store_true", help="predicted-structure benchmark")
    ap.add_argument("--rows", choices=["dms", "foldx_reg", "skempi_reg"], default="dms",
                    help="dms benchmark (default) | foldx_reg (ALL graphs_reg SAbDab cells, pseudo-label) "
                         "| skempi_reg (ALL skempi/graphs_reg cells, pseudo-label)")
    ap.add_argument("--max-new-cids", type=int, default=0,
                    help="(pseudo) stop after N new cids -> exit so a wrapper restarts fresh (mem reset)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--swap", action="store_true",
                    help="(pseudo) swap ligand<->receptor so RDE mutates the OTHER partner "
                         "(antigen side); merge with the default pass for full both-sides coverage")
    a = ap.parse_args()

    # ---- RDE-Network pseudo-labelling over FoldX (SAbDab) or SKEMPI cells (sharded by cid) ---- #
    if a.rows in ("foldx_reg", "skempi_reg"):
        assert a.mode == "rdenet", "pseudo-labelling is RDE-Network only"
        if a.rows == "foldx_reg":
            from bench.lib.rows_foldx import build_foldx_reg_rows, foldx_reg_cids, foldx_ab_ag
            cids = foldx_reg_cids()
            rows_fn = lambda c: build_foldx_reg_rows([c])
            ab_ag_fn = foldx_ab_ag
            pdb_fn = resolve_pdb
        else:
            from bench.lib.rows_skempi_reg import (build_skempi_reg_rows, skempi_reg_cids,
                                                   skempi_ab_ag, skempi_pdb)
            cids = skempi_reg_cids()
            rows_fn = build_skempi_reg_rows
            ab_ag_fn = skempi_ab_ag
            pdb_fn = skempi_pdb
        if a.swap:                              # mutate the OTHER partner (antigen side)
            _base = ab_ag_fn
            ab_ag_fn = lambda c: (_base(c)[1], _base(c)[0])   # (ab,ag)->(ag,ab): ligand becomes antigen
        if a.nshards > 1:
            cids = cids[a.shard::a.nshards]
        print(f"[rde-pseudo] {a.rows} shard {a.shard}/{a.nshards} swap={a.swap}: {len(cids)} cids",
              flush=True)
        rem = run_rdenet_pseudo(cids, rows_fn, ab_ag_fn, pdb_fn, a.ckpt, a.device, a.out,
                                batch_size=a.batch, max_new_cids=a.max_new_cids)
        return 3 if rem > 0 else 0      # nonzero while work remains -> retry wrapper restarts fresh

    df = pred_rows() if a.pred else build_rows()
    if a.nshards > 1:
        df = df.iloc[a.shard::a.nshards].reset_index(drop=True)
        print(f"[{a.mode}] shard {a.shard}/{a.nshards}: {len(df)} mutations", flush=True)
    leak_json = None
    if a.mode == "rdenet" and Path(a.leak_json).exists():
        leak_json = json.loads(Path(a.leak_json).read_text())

    if a.mode == "rdenet":
        out = run_rdenet(df, a.ckpt, leak_json, a.device, pred=a.pred)
    else:
        out = run_rdelinear(df, a.ckpt, a.device, work_tag=Path(a.out).stem, pred=a.pred)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    n_hit = out.ddg.notna().sum()
    print(f"[{a.mode}] wrote {len(out)} rows ({n_hit} scored) -> {a.out}")
    from scipy.stats import spearmanr, pearsonr
    m = df.merge(out, on=["cid", "node_idx", "aa_idx"])
    meas = m[(m.exp_status == "measured") & m.ddg.notna()]
    if len(meas) > 3:
        print(f"[{a.mode}] pooled (measured n={len(meas)}): "
              f"Spearman={spearmanr(meas.ddg, meas.exp_ddg).correlation:+.3f}  "
              f"Pearson={pearsonr(meas.ddg, meas.exp_ddg)[0]:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
