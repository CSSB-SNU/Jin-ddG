#!/usr/bin/env python3
"""Write label_seq-numbered PDBs for the 3 locally-built DMS complexes (no FoldX PDB).

6oge_BC_A / 6oge_DE_A / 5tru_HL_C exist only as a shared author-numbered CIF
(cache/extra/cif/{6oge,5tru}.cif) + a residue_map JSON. The benchmark rows address these
by (original chain id, label_seq), where label_seq is the gap-free 1..n index over
standard-AA residues per chain -- EXACTLY data_prep.build_complex.collect_chain's scheme
(MSE->MET, skip waters/ligands/glycans). We replicate that labelling and emit a PDB whose
chain ids = original (H/L/C, D/E/A, B/C/A) and residue numbers = label_seq, with full heavy
backbone atoms, so external structure models (ProteinMPNN/RDE/BA/Prompt) can score them.

Run in an env with gemmi (e.g. mambaforge/envs/protenix):
  /home/psh/mambaforge/envs/protenix/bin/python -m bench.lib.build_extra_pdb
"""
from __future__ import annotations

from pathlib import Path

import config as C

# cid -> (pdb stem, antibody chains, antigen chains) -- from build_complex.TARGETS
SPECS = {
    "6oge_BC_A": ("6oge", ["B", "C"], ["A"]),
    "6oge_DE_A": ("6oge", ["D", "E"], ["A"]),
    "5tru_HL_C": ("5tru", ["H", "L"], ["C"]),
}
MSE_FIX = {"MSE": "MET"}
OUT_DIR = C.HERE / "bench" / "inputs"


def extra_pdb_path(cid: str) -> Path:
    return OUT_DIR / f"{cid}.pdb"


def write_pdb(cid: str) -> Path:
    import gemmi
    pdb, ab, ag = SPECS[cid]
    model = gemmi.read_structure(str(C.EXTRA_CIF / f"{pdb}.cif"))[0]
    out = gemmi.Structure()
    out.name = cid
    mout = gemmi.Model("1")
    for chain_id in ab + ag:
        ch_in = next((c for c in model if c.name == chain_id), None)
        if ch_in is None:
            raise ValueError(f"{cid}: chain {chain_id} not in {pdb}.cif")
        ch_out = gemmi.Chain(chain_id)
        label = 0
        for res in ch_in:
            name = MSE_FIX.get(res.name, res.name)
            if name not in C.THREE_TO_ONE:        # skip waters/ligands/glycans
                continue
            label += 1
            r = gemmi.Residue()
            r.name = name
            r.seqid = gemmi.SeqId(label, " ")
            seen = set()
            for a in res:
                if a.is_hydrogen() or a.name in seen:   # drop H + altloc duplicates
                    continue
                seen.add(a.name)
                na = gemmi.Atom()
                na.name = a.name
                na.pos = a.pos
                na.element = a.element
                na.occ = 1.0
                na.b_iso = a.b_iso
                r.add_atom(na)
            ch_out.add_residue(r)
        mout.add_chain(ch_out)
    out.add_model(mout)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = extra_pdb_path(cid)
    out.write_pdb(str(p))
    return p


def resolve_pdb(cid: str) -> Path:
    """Benchmark structure path: the locally-built label_seq PDB if applicable, else the
    FoldX-cleaned complex PDB."""
    if cid in SPECS:
        p = extra_pdb_path(cid)
        if not p.exists():
            write_pdb(cid)
        return p
    return C.complex_pdb_path(cid)


if __name__ == "__main__":
    for cid in SPECS:
        p = write_pdb(cid)
        n = sum(1 for ln in p.read_text().splitlines()
                if ln.startswith("ATOM") and ln[12:16].strip() == "CA")
        print(f"[extra-pdb] {cid}: {n} residues -> {p}")
