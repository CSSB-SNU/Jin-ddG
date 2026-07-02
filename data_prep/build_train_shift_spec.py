#!/usr/bin/env python3
"""Precompute the TRAINING-side reference-shift selection spec.

For every FoldX-saturation training complex (cache/graphs_reg), select the antibody-side
interface residues to re-reference each step: among nodes with side==0 (antibody) that carry
saturation labels, greedily pick (widest mutant-ddG spread first) up to a per-complex cap,
requiring mutual side-chain min-atom distance >= 4.5A. Cap by antibody type:
  paired (2 ab_chains) -> 6 ; scFv -> 6 ; nanobody (1 ab_chain, not scFv) -> 3.
The reference AA itself is drawn at train time (top-30%-ddG + BLOSUM), so the spec stores only
which nodes are selected. Output: cache/train_shift_spec.json = {cid: {"cap":k,"type":t,"sel":[node_idx...]}}.

  srun -p cpu -c 16 --mem=48G -t 40 pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u -m data_prep.build_train_shift_spec [--procs 16]
"""
from __future__ import annotations
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
from Bio.PDB import PDBParser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

DCUT = 4.5
BACKBONE = {"N", "CA", "C", "O", "OXT"}
_parser = PDBParser(QUIET=True)


def min_sc_dist(a, b):
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return float(d.min())


def cap_for(meta) -> int:
    ab = meta.get("ab_chains", [])
    scfv = bool(meta.get("scfv", False))
    return 3 if (len(ab) == 1 and not scfv) else 6


def type_of(meta) -> str:
    ab = meta.get("ab_chains", [])
    if bool(meta.get("scfv", False)):
        return "scfv"
    return "paired" if len(ab) >= 2 else "nanobody"


def process(cid: str):
    try:
        if cid in C.EXCLUDE_CIDS:
            return cid, None
        gp = C.REG_GRAPH_CACHE / f"{cid}.pt"
        d = torch.load(gp, map_location="cpu", weights_only=False)
        jp = C.complex_json_path(cid)
        if not jp.exists():
            return cid, None
        meta = json.loads(jp.read_text())
        cap = cap_for(meta); typ = type_of(meta)
        side = d["side"].tolist()
        nc = d["node_chain"]; nls = d["node_label_seq"]
        y = d["y"].numpy(); mask = d["mask"].numpy()
        # antibody nodes with >=1 saturation label
        ab_nodes = [i for i in range(int(d["num_nodes"]))
                    if side[i] == 0 and mask[i].sum() > 0]
        if len(ab_nodes) < 1:
            return cid, None
        # side-chain coords per antibody node from the complex PDB
        pdb = C.complex_pdb_path(cid)
        if not pdb.exists():
            return cid, None
        model = _parser.get_structure(cid, str(pdb))[0]
        coords = {}
        for i in ab_nodes:
            ch, ls = nc[i], int(nls[i])
            try:
                res = next((r for r in model[ch] if r.id[1] == ls and r.id[0] == " "), None)
            except KeyError:
                res = None
            if res is None:
                continue
            sc = [a.coord for a in res if a.get_name() not in BACKBONE] or \
                 [a.coord for a in res if a.get_name() == "CA"]
            if sc:
                coords[i] = np.asarray(sc, dtype=np.float32)
        cand = [i for i in ab_nodes if i in coords]
        if not cand:
            return cid, None
        # spread per node (max-min of labeled ddG)
        spread = {i: float(y[i][mask[i] > 0].max() - y[i][mask[i] > 0].min())
                  if mask[i].sum() > 1 else 0.0 for i in cand}
        cand.sort(key=lambda i: -spread[i])
        sel = []
        for i in cand:
            if len(sel) >= cap:
                break
            if all(min_sc_dist(coords[i], coords[j]) >= DCUT for j in sel):
                sel.append(i)
        return cid, dict(cap=cap, type=typ, sel=sel, n_ab=len(ab_nodes))
    except Exception as e:
        return cid, {"error": str(e)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    cids = sorted(p.stem for p in C.REG_GRAPH_CACHE.glob("*.pt"))
    print(f"[train-spec] {len(cids)} graphs_reg complexes; procs={a.procs}", flush=True)
    out = {}; n_err = 0; cap_hist = {}
    with Pool(a.procs) as pool:
        for k, (cid, rec) in enumerate(pool.imap_unordered(process, cids, chunksize=8)):
            if rec is None:
                continue
            if "error" in rec:
                n_err += 1
                if n_err <= 5:
                    print(f"  err {cid}: {rec['error']}", flush=True)
                continue
            out[cid] = rec
            cap_hist[rec["cap"]] = cap_hist.get(rec["cap"], 0) + 1
            if (k + 1) % 1000 == 0:
                print(f"  ...{k+1}/{len(cids)}", flush=True)
    n_sel = sum(len(v["sel"]) for v in out.values())
    typ_hist = {}
    for v in out.values():
        typ_hist[v["type"]] = typ_hist.get(v["type"], 0) + 1
    print(f"[train-spec] wrote {len(out)} complexes, {n_sel} selected residues "
          f"(avg {n_sel/max(len(out),1):.2f}/complex); errors={n_err}", flush=True)
    print(f"  type histogram: {typ_hist}; cap histogram: {cap_hist}", flush=True)
    full = sum(1 for v in out.values() if len(v["sel"]) == v["cap"])
    print(f"  complexes reaching full cap: {full}/{len(out)}", flush=True)
    outp = C.CACHE_DIR / "train_shift_spec.json"
    outp.write_text(json.dumps(out))
    print(f"  saved {outp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
