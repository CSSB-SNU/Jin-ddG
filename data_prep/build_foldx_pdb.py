#!/usr/bin/env python3
"""Write FoldX-input PDBs for the 3 locally-built DMS override complexes
(6oge_BC_A=Pertuzumab, 6oge_DE_A=Trastuzumab, 5tru_HL_C=Ipilimumab) so FoldX can
compute their ddG. Residues are numbered by the SAME gap-free 1..n label_seq as
build_complex.py / the cached graph (standard AAs only, MSE->MET, H dropped), so
FoldX's own 1..n renumber is the identity and the resulting ddg_saturation rows join
back to the graph on (chain, label_seq). Outputs FoldX/data/complexes/<cid>.{pdb,json}.

  srun ... pixi run python -m data_prep.build_foldx_pdb
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gemmi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

MSE_FIX = {"MSE": "MET"}
# chain order = ab_h, ab_l, ag  (matches build_complex.py TARGETS)
TARGETS = [
    {"cid": "6oge_BC_A", "pdb": "6oge", "chains": ["B", "C", "A"]},
    {"cid": "6oge_DE_A", "pdb": "6oge", "chains": ["D", "E", "A"]},
    {"cid": "5tru_HL_C", "pdb": "5tru", "chains": ["H", "L", "C"]},
]


def build(spec: dict) -> int:
    st = gemmi.read_structure(str(C.EXTRA_CIF / f"{spec['pdb']}.cif"))
    model = st[0]
    rmap = json.loads((C.EXTRA_DIR / f"{spec['cid']}.json").read_text())["residue_map"]
    new = gemmi.Structure(); new.name = spec["cid"]
    nm = gemmi.Model("1")
    for cname in spec["chains"]:
        ch = next((c for c in model if c.name == cname), None)
        if ch is None:
            raise RuntimeError(f"{spec['cid']}: chain {cname} not in {spec['pdb']}.cif")
        nc = gemmi.Chain(cname)
        label = 0
        for res in ch:
            name = MSE_FIX.get(res.name, res.name)
            if name not in C.THREE_TO_ONE:          # skip water / ligand / glycan
                continue
            label += 1
            nr = gemmi.Residue(); nr.name = name
            nr.seqid = gemmi.SeqId(label, " ")
            for a in res:
                if a.is_hydrogen():
                    continue
                if res.name == "MSE" and a.name == "SE":   # MSE selenium -> MET sulfur
                    na = gemmi.Atom()
                    na.name = "SD"; na.element = gemmi.Element("S")
                    na.pos = a.pos; na.occ = a.occ; na.b_iso = a.b_iso; na.altloc = a.altloc
                    nr.add_atom(na)
                else:
                    nr.add_atom(a)
            nc.add_residue(nr)
        nm.add_chain(nc)
    new.add_model(nm)
    new.setup_entities()
    out_pdb = C.COMPLEX_DIR / f"{spec['cid']}.pdb"
    new.write_pdb(str(out_pdb))
    (C.COMPLEX_DIR / f"{spec['cid']}.json").write_text(
        (C.EXTRA_DIR / f"{spec['cid']}.json").read_text())

    # validate residue (chain,label_seq)->resname against residue_map (= graph numbering)
    mism = total = 0
    for cname in spec["chains"]:
        want = {ls: rn for ls, an, ic, rn in rmap[cname]}
        for res in next(c for c in nm if c.name == cname):
            total += 1
            if want.get(res.seqid.num) != res.name:
                mism += 1
    print(f"[fxpdb] {spec['cid']}: {total} residues, {mism} resname mismatches -> {out_pdb}",
          flush=True)
    return mism


if __name__ == "__main__":
    bad = sum(build(s) for s in TARGETS)
    print(f"[fxpdb] total mismatches: {bad}")
    raise SystemExit(1 if bad else 0)
