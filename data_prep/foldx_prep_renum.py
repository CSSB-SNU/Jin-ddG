#!/usr/bin/env python3
"""Precompute, on cssb-master, the per-cid FoldX inputs the bio-ai multi-mutation driver needs, so
that driver stays gemmi-free (stdlib only).

For every candidate cid: reuse the ALREADY-COMPUTED repaired PDB
(/home/psh/FoldX/results/<cid>/foldx/<cid>_Repair.pdb), run the SAME `fx.renumber_pdb` used to make
the training labels -> write renum.pdb + idmap.json, and copy wt_bind.json (cached WT binding dG +
AnalyseComplex chain groups). These three tiny files per cid are the entire FoldX staging bundle.

  srun -p cpu -c 48 --mem=32G -t 60 env PROCS=48 PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/foldx_prep_renum.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

FOLDX = "/home/psh/FoldX"
sys.path.insert(0, f"{FOLDX}/scripts")
sys.path.insert(0, FOLDX)
import config as FXC  # noqa: E402  (FoldX pipeline config)
_spec = importlib.util.spec_from_file_location("foldx07", f"{FOLDX}/scripts/07_foldx_ddg.py")
fx = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fx)

CAND = "/public_data02/psh/affinity_cache/multimut_candidates.jsonl"
OUT = Path("/public_data02/psh/affinity_cache/foldx_stage")


def one(cid: str):
    rep = Path(f"{FOLDX}/results/{cid}/foldx/{cid}_Repair.pdb")
    wtf = Path(f"{FOLDX}/results/{cid}/foldx/wt_bind.json")
    if not (rep.exists() and wtf.exists()):
        return cid, "missing_input"
    d = OUT / cid
    d.mkdir(parents=True, exist_ok=True)
    if (d / "renum.pdb").exists() and (d / "idmap.json").exists() and (d / "wt_bind.json").exists():
        return cid, "cached"
    try:
        idmap = fx.renumber_pdb(rep, d / "renum.pdb")   # writes renum.pdb; {(ch,resnum,icode)->newnum}
    except Exception as e:
        return cid, f"renum_fail:{type(e).__name__}"
    json.dump({f"{c}|{r}|{i}": v for (c, r, i), v in idmap.items()},
              open(d / "idmap.json", "w"))
    (d / "wt_bind.json").write_text(wtf.read_text())
    return cid, "ok"


def main() -> int:
    cids = set()
    with open(CAND) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                cids.add(json.loads(ln)["cid"])
    cids = sorted(cids)
    OUT.mkdir(parents=True, exist_ok=True)
    procs = int(os.environ.get("PROCS", "48"))
    print(f"[foldx-prep] {len(cids)} cids, procs={procs} -> {OUT}", flush=True)
    from collections import Counter
    stat = Counter()
    with Pool(procs) as pool:
        for cid, s in pool.imap_unordered(one, cids, chunksize=8):
            stat[s.split(":")[0]] += 1
    print(f"[foldx-prep] status: {dict(stat)}", flush=True)
    ok = stat["ok"] + stat["cached"]
    print(f"[foldx-prep] usable renum bundles: {ok}/{len(cids)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
