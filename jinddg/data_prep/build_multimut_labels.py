#!/usr/bin/env python3
"""Assemble double/triple multi-mutation ΔΔG pseudo-label files from the BA-DDG / Prompt-DDG scoring
shard CSVs joined to the shared candidate list (cache/multimut_candidates.jsonl).

Both engines score the SAME combo_id universe, so we stream the candidate list ONCE and, per combo,
look up its ΔΔG in each engine's score map -- emitting one JSONL record per (engine, scored combo):
  {"cid", "combo_id", "n_mut", "muts":[{node_idx,aa_idx,wt_idx,mt_aa}], "ddg", "src"}
This mirrors cache/dms_multi_labels.json / skempi_multi_labels.json (list of {cid,muts,n_mut,ddg}) so
build_epistasis_labels.py can pool it as a train-only auxiliary source later.

  srun -p cpu -c 8 --mem=96G -t 60 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u -m jinddg.data_prep.build_multimut_labels
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C


def load_scores(glob_pat: str):
    """combo_id -> mean ΔΔG over the engine's shard CSVs (NaN rows dropped)."""
    files = sorted(glob.glob(glob_pat))
    if not files:
        return {}, files
    df = pd.concat([pd.read_csv(f, usecols=["combo_id", "ddg"]) for f in files], ignore_index=True)
    df = df.dropna(subset=["ddg"])
    # shards are cid-disjoint so combo_id is unique; groupby-mean is a cheap safety net for re-runs
    s = df.groupby("combo_id")["ddg"].mean()
    return s.to_dict(), files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(C.CACHE_DIR / "multimut_candidates.jsonl"))
    ap.add_argument("--baddg-glob", default=str(C.CACHE_DIR / "ba_ddg_multi.s*.csv"))
    ap.add_argument("--promptddg-glob", default=str(C.CACHE_DIR / "prompt_ddg_multi.s*.csv"))
    ap.add_argument("--foldx-glob", default=str(C.CACHE_DIR / "foldx_multi.s*.csv"))
    ap.add_argument("--bacycle-glob", default=str(C.CACHE_DIR / "ba_cycle_multi.s*.csv"))
    ap.add_argument("--baddg-out", default=str(C.CACHE_DIR / "baddg_multi_labels.jsonl"))
    ap.add_argument("--promptddg-out", default=str(C.CACHE_DIR / "promptddg_multi_labels.jsonl"))
    ap.add_argument("--foldx-out", default=str(C.CACHE_DIR / "foldx_multi_labels.jsonl"))
    ap.add_argument("--bacycle-out", default=str(C.CACHE_DIR / "bacycle_multi_labels.jsonl"))
    a = ap.parse_args()

    # each engine: {"src label": (combo_id->ddg, out path, n_shards)}
    engines = {}
    for name, glob_pat, out_path, src in [
        ("BA-DDG", a.baddg_glob, a.baddg_out, "baddg_multi"),
        ("Prompt-DDG", a.promptddg_glob, a.promptddg_out, "promptddg_multi"),
        ("FoldX", a.foldx_glob, a.foldx_out, "foldx_multi"),
        ("BA-cycle", a.bacycle_glob, a.bacycle_out, "bacycle_multi"),
    ]:
        scores, files = load_scores(glob_pat)
        print(f"[labels] {name}: {len(files)} shards, {len(scores):,} scored combos", flush=True)
        if scores:
            engines[src] = {"scores": scores, "fh": open(out_path, "w"),
                            "out": out_path, "nm": Counter(), "n": 0}

    n_cand = 0
    with open(a.candidates) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cid = rec["cid"]
            for c in rec["combos"]:
                n_cand += 1
                cbid = c["combo_id"]
                hits = {src: e["scores"].get(cbid) for src, e in engines.items()}
                if all(v is None for v in hits.values()):
                    continue
                muts = [{"node_idx": m["node_idx"], "aa_idx": m["aa_idx"],
                         "wt_idx": m["wt_idx"], "mt_aa": m["mt_aa"]} for m in c["muts"]]
                base = {"cid": cid, "combo_id": cbid, "n_mut": c["n_mut"], "muts": muts}
                for src, e in engines.items():
                    v = hits[src]
                    if v is not None:
                        e["fh"].write(json.dumps({**base, "ddg": float(v), "src": src}) + "\n")
                        e["n"] += 1; e["nm"][c["n_mut"]] += 1

    for e in engines.values():
        e["fh"].close()
    print(f"[labels] candidate combos seen: {n_cand:,}", flush=True)
    for src, e in engines.items():
        print(f"[labels] {src}: {e['n']:,} labels (double {e['nm'][2]:,} / triple {e['nm'][3]:,}) -> {e['out']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
