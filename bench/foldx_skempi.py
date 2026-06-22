#!/usr/bin/env python3
"""FoldX ddG for the SKEMPI AB/AG leak-free benchmark mutations.

For each of the 42 complexes: RepairPDB the SKEMPI PDB (author numbering, in
/home/psh/skempi_overlap_check/PDBs), AnalyseComplex(WT) for the binding dG of the two
partners (groups from the #Pdb chain split), then BuildModel each benchmark mutation and
AnalyseComplex the mutant -> ddG = dG_mut - dG_wt. Mirrors FoldX/scripts/07_foldx_ddg +
foldx_fill_dms_sat. Writes bench/skempi/per_model/foldx.csv.

  srun -p cpu -c 48 --mem=180g python -m bench.foldx_skempi --procs 42
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

# NOTE: do NOT import MetaLearning's `config` here -- FoldX's 07_foldx_ddg does `import config`
# expecting the FoldX repo config; we keep FOLDX first on sys.path so that resolves correctly.
FOLDX = "/home/psh/FoldX"
sys.path.insert(0, f"{FOLDX}/scripts")
sys.path.insert(0, FOLDX)
import config as FXC                                     # FoldX repo config (FOLDX on path[0])
_spec = importlib.util.spec_from_file_location("foldx07", f"{FOLDX}/scripts/07_foldx_ddg.py")
fx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fx)

PDB_DIR = Path("/home/psh/skempi_overlap_check/PDBs")
_MUT = re.compile(r"^([A-Z])([A-Za-z0-9])(-?\d+)([A-Z])$")
ROWS = Path("/home/psh/MetaLearning/bench/skempi/rows.csv")
OUT = Path("/home/psh/MetaLearning/bench/skempi/per_model/foldx.csv")


def groups_of(cid: str) -> str:
    """#Pdb '1AHW_AB_C' -> 'AB,C' (FoldX AnalyseComplex partner groups)."""
    parts = cid.split("_")
    return f"{parts[1]},{parts[2]}"


def run_cid(arg):
    cid, muts = arg                       # muts: list of (mutstr, node_idx, aa_idx)
    pdbid = cid.split("_")[0].upper()
    src = PDB_DIR / f"{pdbid}.pdb"
    if not src.exists():
        return [(cid, ni, aa, None) for _ms, ni, aa in muts]
    groups = groups_of(cid)
    scratch = Path(tempfile.mkdtemp(prefix=f"fxsk_{cid}_", dir=FXC.SAT_SCRATCH))
    try:
        fx.link_molecules(scratch)
        (scratch / f"{pdbid}.pdb").write_text(src.read_text())
        fx.foldx(["--command=RepairPDB", f"--pdb={pdbid}.pdb", "--pdb-dir=.", "--output-dir=."],
                 scratch, fx.REPAIR_TIMEOUT)
        repaired = scratch / f"{pdbid}_Repair.pdb"
        if not repaired.exists():
            return [(cid, ni, aa, None) for _ms, ni, aa in muts]
        renum = scratch / f"{pdbid}_Repair_renum.pdb"
        idmap = fx.renumber_pdb(repaired, renum)
        base = f"{pdbid}_Repair_renum"
        wt_dg = fx.analyse_complex(scratch, renum.name, groups)
        if wt_dg is None:
            return [(cid, ni, aa, None) for _ms, ni, aa in muts]
        # map each mutation to renumbered position
        built, keys = [], []
        for ms, ni, aa in muts:
            m = _MUT.match(str(ms))
            if not m:
                keys.append((ni, aa, None)); continue
            wt, ch, auth, mt = m.group(1), m.group(2), m.group(3), m.group(4)
            nn = idmap.get((ch, auth, "")) or idmap.get((ch, str(auth), ""))
            if nn is None:
                keys.append((ni, aa, None)); continue
            built.append(f"{wt}{ch}{nn}{mt};"); keys.append((ni, aa, len(built)))
        if built:
            (scratch / "individual_list.txt").write_text("\n".join(built) + "\n")
            fx.foldx(["--command=BuildModel", f"--pdb={renum.name}", "--pdb-dir=.",
                      "--output-dir=.", "--mutant-file=individual_list.txt",
                      "--numberOfRuns=1"], scratch, fx.BUILD_TIMEOUT)
        res = []
        for ni, aa, idx in keys:
            ddg = None
            if idx is not None:
                mp = scratch / f"{base}_{idx}.pdb"
                if mp.exists():
                    mt_dg = fx.analyse_complex(scratch, mp.name, groups)
                    ddg = (mt_dg - wt_dg) if mt_dg is not None else None
            res.append((cid, ni, aa, ddg))
        return res
    except Exception as e:  # noqa: BLE001
        return [(cid, ni, aa, None) for _ms, ni, aa in muts]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=42)
    a = ap.parse_args()
    rows = pd.read_csv(ROWS)
    units = []
    for cid, grp in rows.groupby("cid"):
        units.append((cid, [(r.mutstr, int(r.node_idx), int(r.aa_idx))
                            for r in grp.itertuples(index=False)]))
    print(f"[foldx-skempi] {len(units)} complexes, {len(rows)} mutations, procs={a.procs}",
          flush=True)
    with Pool(processes=a.procs) as pool:
        results = pool.map(run_cid, units, chunksize=1)
    out_rows = []
    for chunk in results:
        for cid, ni, aa, ddg in chunk:
            out_rows.append({"cid": cid, "node_idx": ni, "aa_idx": aa,
                             "ddg": (float(ddg) if ddg is not None else float("nan")),
                             "leak": False, "ckpt": "foldx_buildmodel"})
    out = pd.DataFrame(out_rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    from scipy.stats import spearmanr, pearsonr
    mm = rows.merge(out, on=["cid", "node_idx", "aa_idx"])
    mm = mm[(mm.exp_status == "measured") & mm.ddg.notna()]
    print(f"[foldx-skempi] wrote {len(out)} ({out.ddg.notna().sum()} scored); pooled n={len(mm)} "
          f"Spearman={spearmanr(mm.ddg, mm.exp_ddg).correlation:+.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
