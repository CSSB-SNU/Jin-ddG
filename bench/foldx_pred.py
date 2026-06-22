#!/usr/bin/env python3
"""FoldX ddG on the PREDICTED-structure DMS benchmark (Repair cached once per complex, then
mutation chunks parallelised across many cores).

Phase 1: RepairPDB each protenix top1 predicted PDB (bench/pred/inputs/<cid>.pdb) ONCE, cache
the renumbered Repair + WT binding dG + (chain,resseq->renum) idmap to bench/pred/foldx_cache/.
Phase 2: split every complex's DMS mutations into chunks; each chunk reuses the cached Repair
and runs one BuildModel+AnalyseComplex, so >22 cores are fully used (the largest complex is no
longer a single serial unit).

SPEED: reports total FoldX BuildModel CPU time (summed over units) -> per-mutation single-core
cost, NOT the parallel wall-clock (the fair inference-speed number, sharding accounted for).

  srun -p cpu -c 64 --mem=120g python bench/foldx_pred.py --procs 60 --chunk 30
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

FOLDX = "/home/psh/FoldX"
sys.path.insert(0, f"{FOLDX}/scripts")
sys.path.insert(0, FOLDX)
import config as FXC
_spec = importlib.util.spec_from_file_location("foldx07", f"{FOLDX}/scripts/07_foldx_ddg.py")
fx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fx)

PRED_DIR = Path("/home/psh/MetaLearning/bench/pred/inputs")
ROWS = Path("/home/psh/MetaLearning/bench/pred/rows.csv")
OUT = Path("/home/psh/MetaLearning/bench/pred/per_model/foldx.csv")
CACHE = Path("/home/psh/MetaLearning/bench/pred/foldx_cache")


def pdb_chains(pdb):
    cs = set()
    for ln in Path(pdb).read_text().splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            cs.add(ln[21])
    return cs


def groups_for(cid, ab_chains):
    allc = pdb_chains(PRED_DIR / f"{cid}.pdb")
    ab = "".join(sorted(c for c in allc if c in ab_chains))
    ag = "".join(sorted(c for c in allc if c not in ab_chains))
    return f"{ab},{ag}"


def repair_cid(arg):
    """Phase 1: build + cache the renumbered Repair, WT dG, idmap for one complex."""
    cid, groups = arg
    cdir = CACHE / cid
    if (cdir / "renum.pdb").exists() and (cdir / "meta.json").exists():
        return cid, True
    src = PRED_DIR / f"{cid}.pdb"
    if not src.exists():
        return cid, False
    scratch = Path(tempfile.mkdtemp(prefix=f"fxrep_{cid}_", dir=FXC.SAT_SCRATCH))
    try:
        fx.link_molecules(scratch)
        (scratch / f"{cid}.pdb").write_text(src.read_text())
        fx.foldx(["--command=RepairPDB", f"--pdb={cid}.pdb", "--pdb-dir=.", "--output-dir=."],
                 scratch, fx.REPAIR_TIMEOUT)
        rep = scratch / f"{cid}_Repair.pdb"
        if not rep.exists():
            return cid, False
        renum = scratch / "renum.pdb"
        idmap = fx.renumber_pdb(rep, renum)
        wt_dg = fx.analyse_complex(scratch, renum.name, groups)
        if wt_dg is None:
            return cid, False
        cdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(renum, cdir / "renum.pdb")
        json.dump({"wt_dg": wt_dg, "groups": groups,
                   "idmap": {f"{c}|{r}|{i}": v for (c, r, i), v in idmap.items()}},
                  open(cdir / "meta.json", "w"))
        return cid, True
    except Exception:
        return cid, False
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run_chunk(arg):
    """Phase 2: BuildModel one chunk of a complex's mutations using the cached Repair."""
    cid, muts = arg                       # muts: [(chain,label_seq,wt,mt,node_idx,aa_idx)]
    cdir = CACHE / cid
    if not (cdir / "renum.pdb").exists():
        return [(cid, ni, aa, None) for *_x, ni, aa in muts], 0.0
    meta = json.loads((cdir / "meta.json").read_text())
    wt_dg, groups = meta["wt_dg"], meta["groups"]
    idmap = {tuple(k.split("|")): v for k, v in meta["idmap"].items()}
    scratch = Path(tempfile.mkdtemp(prefix=f"fxbld_{cid}_", dir=FXC.SAT_SCRATCH))
    t0 = time.time()
    try:
        fx.link_molecules(scratch)
        renum = scratch / "renum.pdb"; renum.write_text((cdir / "renum.pdb").read_text())
        base = "renum"
        built, keys = [], []
        for ch, ls, wt, mt, ni, aa in muts:
            nn = idmap.get((ch, str(ls), "")) or idmap.get((ch, str(ls), " "))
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
        return res, time.time() - t0
    except Exception:
        return [(cid, ni, aa, None) for *_x, ni, aa in muts], time.time() - t0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=60)
    ap.add_argument("--chunk", type=int, default=30)
    a = ap.parse_args()
    rows = pd.read_csv(ROWS)
    # groups + repair units
    rep_units, chunks = [], []
    for cid, grp in rows.groupby("cid"):
        ab_chains = set(grp.chain.unique())
        rep_units.append((cid, groups_for(cid, ab_chains)))
        muts = [(r.chain, int(r.label_seq), r.wt_aa, r.mt_aa, int(r.node_idx), int(r.aa_idx))
                for r in grp.itertuples(index=False)]
        for i in range(0, len(muts), a.chunk):
            chunks.append((cid, muts[i:i + a.chunk]))
    print(f"[foldx-pred] {len(rep_units)} complexes, {len(rows)} muts -> {len(chunks)} chunks, "
          f"procs={a.procs}", flush=True)
    t_repair = time.time()
    with Pool(processes=min(a.procs, len(rep_units))) as pool:
        rep = pool.map(repair_cid, rep_units, chunksize=1)
    print(f"[foldx-pred] repair done: {sum(1 for _c, ok in rep if ok)}/{len(rep_units)} "
          f"in {time.time()-t_repair:.0f}s wall", flush=True)
    t_build = time.time()
    with Pool(processes=a.procs) as pool:
        out = pool.map(run_chunk, chunks, chunksize=1)
    build_wall = time.time() - t_build
    out_rows = []; cpu_s = 0.0
    for chunk_res, dt in out:
        cpu_s += dt
        for cid, ni, aa, ddg in chunk_res:
            out_rows.append({"cid": cid, "node_idx": ni, "aa_idx": aa,
                             "ddg": (float(ddg) if ddg is not None else float("nan")),
                             "leak": False, "ckpt": "foldx_buildmodel_pred"})
    odf = pd.DataFrame(out_rows); OUT.parent.mkdir(parents=True, exist_ok=True)
    odf.to_csv(OUT, index=False)
    from scipy.stats import spearmanr, pearsonr
    mm = rows.merge(odf, on=["cid", "node_idx", "aa_idx"])
    mm = mm[(mm.exp_status == "measured") & mm.ddg.notna()]
    nmut = int(odf.ddg.notna().sum())
    print(f"[foldx-pred] wrote {len(odf)} ({nmut} scored); pooled n={len(mm)} "
          f"Spearman={spearmanr(mm.ddg, mm.exp_ddg).correlation:+.3f}", flush=True)
    print(f"[speed] foldx-pred BuildModel: {cpu_s:.0f} CPU-core-s total over {nmut} muts "
          f"= {cpu_s*1000/max(nmut,1):.1f} ms/mut (single-core); build wall {build_wall:.0f}s "
          f"@ {a.procs} procs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
