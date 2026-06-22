#!/usr/bin/env python3
"""Write the protenix top1 (min interface-PAE) predicted structure of each DMS antibody as a
label_seq-numbered PDB, for the external structure models on the PREDICTED-structure benchmark.

Top1 is reconstructed exactly as the pred graphs were built (min interface-PAE over all
seed x sample protenix outputs, helpers from tmp/pred_dms_scatter), so the chains + gap-free
1..n label_seq match cache/pred_dms_graphs (and bench/pred/rows.csv chain/label_seq). Heavy
backbone atoms are kept so ProteinMPNN/RDE/BA/Prompt/FoldX can score them.

Output: bench/pred/inputs/<antibody>.pdb   (+ asserts WT identity vs bench/pred/rows.csv)

  srun -p cpu -c 8 --mem=32g /home/psh/mambaforge/envs/protenix/bin/python -m bench.build_pred_pdbs
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import config as C

sys.path.insert(0, str(C.HERE / "tmp"))
from pred_dms_scatter import classify_chains, interface_pae, sample_paths, DMS_JSON  # noqa: E402
from data_prep.dms_mapping import _aligner                                          # noqa: E402

OUT = C.HERE / "bench" / "pred" / "inputs"
MSE_FIX = {"MSE": "MET"}


def top1_cif_and_chains(ab, dms_meta, aligner):
    import gemmi
    ab_refs = list(dms_meta[ab].get("ab_chains", {}).values())
    ag_refs = list(dms_meta[ab].get("ag_chains", {}).values())
    best = None
    for seed, k, cif, sj in sample_paths(ab):
        try:
            model = gemmi.read_structure(str(cif))[0]
            order = [ch.name for ch in model]
            cls = classify_chains(model, aligner, ab_refs, ag_refs)
            ip = interface_pae(sj, order, cls)
        except Exception:
            ip = None
        if ip is None:
            continue
        if best is None or ip < best[0]:
            ab_names = [c for c, t in cls.items() if t == "ab"]
            ag_names = [c for c, t in cls.items() if t == "ag"]
            best = (ip, str(cif), ab_names, ag_names)
    return best


def write_pdb(cif, chains, out_path):
    import gemmi
    model = gemmi.read_structure(cif)[0]
    out = gemmi.Structure(); out.name = out_path.stem
    mout = gemmi.Model("1")
    for ch_id in chains:
        ch_in = next((c for c in model if c.name == ch_id), None)
        if ch_in is None:
            continue
        ch_out = gemmi.Chain(ch_id); label = 0
        for res in ch_in:
            name = MSE_FIX.get(res.name, res.name)
            if name not in C.THREE_TO_ONE:
                continue
            label += 1
            r = gemmi.Residue(); r.name = name; r.seqid = gemmi.SeqId(label, " ")
            seen = set()
            for at in res:
                if at.is_hydrogen() or at.name in seen:
                    continue
                seen.add(at.name)
                na = gemmi.Atom(); na.name = at.name; na.pos = at.pos
                na.element = at.element; na.occ = 1.0; na.b_iso = at.b_iso
                r.add_atom(na)
            ch_out.add_residue(r)
        mout.add_chain(ch_out)
    out.add_model(mout); OUT.mkdir(parents=True, exist_ok=True)
    out.write_pdb(str(out_path))


def main() -> int:
    import json
    dms_meta = json.loads(DMS_JSON.read_text())
    aligner = _aligner()
    rows = pd.read_csv("bench/pred/rows.csv")
    abset = sorted(rows.cid.unique())
    res_ok = res_bad = 0
    for ab in abset:
        best = top1_cif_and_chains(ab, dms_meta, aligner)
        if best is None:
            print(f"[pred-pdb] {ab}: NO top1 -> skip", flush=True); continue
        ip, cif, ab_names, ag_names = best
        outp = OUT / f"{ab}.pdb"
        write_pdb(cif, ab_names + ag_names, outp)
        # verify WT identity vs rows
        res = {}
        for ln in outp.read_text().splitlines():
            if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
                res[(ln[21], int(ln[22:26]))] = C.THREE_TO_ONE.get(ln[17:20].strip(), "X")
        sub = rows[rows.cid == ab]; mm = 0
        for r in sub.itertuples(index=False):
            if res.get((r.chain, int(r.label_seq))) != r.wt_aa:
                mm += 1
        res_ok += (mm == 0); res_bad += (mm > 0)
        print(f"[pred-pdb] {ab:24s} ipae={ip:.2f} ab={ab_names} ag={ag_names} "
              f"WT-mismatch={mm}/{len(sub)}", flush=True)
    print(f"[pred-pdb] complexes WT-clean: {res_ok}, with mismatches: {res_bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
