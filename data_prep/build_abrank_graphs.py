#!/usr/bin/env python3
"""Build AbRank interface graphs for dG fine-tuning.

1) (Ab_name, Ag_name) -> complex_id from the AbRank TSV, replicating build_manifest.py's
   sequence cleaning (l->I, upper, truncate at first invalid AA) + complex_id =
   "complex_" + sha1(f"{ab_h}|{ab_l}|{ag}")[:16] (ag = colon-joined cleaned subchains).
2) For each UNIQUE complex referenced by the three Benchmarks CSVs: pick the best protenix
   sample by MINIMUM ab-ag interface ipae (mean of chain_pair_gpde over ab-chains {0,1} x
   ag-chains {2..}, BOTH directions; ab-ab/ag-ag excluded), build the interface graph from
   that sample's cif (chains A,B = antibody VH/VL, C+ = antigen) via build_complex.build_from_cif,
   cache to cache/abrank_graphs/<complex_id>.pt.

Writes cache/abrank_name2cid.json {"<Abname>\\t<Agname>": cid} and abrank_best_sample.json.

  srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 16 --mem=48G -t 600 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u data_prep/build_abrank_graphs.py --procs 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.build_complex import build_from_cif

AA_VALID = set("ACDEFGHIKLMNPQRSTVWY")


def _clean(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("l", "I").upper()
    for i, ch in enumerate(s):
        if ch not in AA_VALID:
            return s[:i]
    return s


def _clean_ag(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return ":".join(_clean(p) for p in s.split(":")) if ":" in s else _clean(s)


def _cid(ab_h: str, ab_l: str, ag: str) -> str:
    return "complex_" + hashlib.sha1(f"{ab_h}|{ab_l}|{ag}".encode()).hexdigest()[:16]


def build_name2cid() -> dict:
    df = pd.read_csv(C.ABRANK_DS_CSV, sep="\t",
                     usecols=["Ab_name", "Ag_name", "Ab_heavy_chain_seq",
                              "Ab_light_chain_seq", "Ag_seq"], dtype=str).fillna("")
    m: dict = {}
    for r in df.itertuples(index=False):
        h = _clean(r.Ab_heavy_chain_seq); l = _clean(r.Ab_light_chain_seq); ag = _clean_ag(r.Ag_seq)
        if not h or not l or not ag.replace(":", ""):
            continue                                   # dropped like build_manifest
        m.setdefault((r.Ab_name, r.Ag_name), _cid(h, l, ag))
    return m


def bench_complexes() -> set:
    names = set()
    for f in ("Balanced_train.csv", "test_unrelated.csv", "test_perturbation.csv"):
        df = pd.read_csv(C.ABRANK_BENCH_DIR / f, sep="\t", dtype=str).fillna("")
        for r in df.itertuples(index=False):
            names.add((r.Abname1, r.Agname1)); names.add((r.Abname2, r.Agname2))
    return names


def _interface_ipae(npz_path: Path):
    """Mean ab-ag chain_pair_gpde over ab {0,1} x ag {2..}, both directions. ab-ab/ag-ag excluded."""
    try:
        with np.load(npz_path) as d:
            g = d["chain_pair_gpde"]
    except Exception:
        return None
    n = g.shape[0]
    if n < 3:
        return None
    vals = [(float(g[i][j]) + float(g[j][i])) / 2.0 for i in range(2) for j in range(2, n)]
    return float(np.mean(vals)) if vals else None


def best_sample(cid: str):
    best_k, best_v = None, None
    for k in range(C.ABRANK_N_SAMPLES):
        v = _interface_ipae(C.abrank_conf_path(cid, k))
        if v is None:
            continue
        if best_v is None or v < best_v:
            best_v, best_k = v, k
    return best_k


def _worker(args):
    cid, force = args
    out = C.abrank_graph_path(cid)
    if out.exists() and not force:
        return {"cid": cid, "skipped": True}
    k = best_sample(cid)
    if k is None:                                      # no confidence -> fall back to sample_0
        k = 0 if C.abrank_cif_path(cid, 0).exists() else None
    if k is None:
        return {"cid": cid, "error": "no cif/conf"}
    cif = C.abrank_cif_path(cid, k)
    if not cif.exists():
        return {"cid": cid, "error": f"cif missing sample_{k}"}
    try:
        model = gemmi.read_structure(str(cif))[0]
        names = [ch.name for ch in model]
        if len(names) < 3:
            return {"cid": cid, "error": f"<3 chains ({names})"}
        data = build_from_cif(model, names[:2], names[2:], cid)   # A,B=ab ; C+=ag
        data["best_sample"] = k
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, out)
        return {"cid": cid, "k": k, "num_nodes": int(data["num_nodes"]),
                "n_inter": int(data["n_inter"])}
    except Exception as e:
        return {"cid": cid, "error": str(e)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    print("[abrank] building (Ab_name,Ag_name)->complex_id ...", flush=True)
    m = build_name2cid()
    print(f"[abrank] AbRank unique (Ab,Ag): {len(m)}", flush=True)
    names = bench_complexes()
    name2cid, unresolved = {}, 0
    for (ab, ag) in names:
        cid = m.get((ab, ag))
        if cid is None:
            unresolved += 1
            continue
        name2cid[f"{ab}\t{ag}"] = cid
    print(f"[abrank] benchmark complexes: {len(names)}; resolved {len(name2cid)} "
          f"(unresolved {unresolved})", flush=True)
    C.ABRANK_NAME2CID.parent.mkdir(parents=True, exist_ok=True)
    C.ABRANK_NAME2CID.write_text(json.dumps(name2cid))

    cids = sorted(set(name2cid.values()))
    if a.limit:
        cids = cids[:a.limit]
    print(f"[abrank] building graphs for {len(cids)} complexes, procs={a.procs}", flush=True)
    jobs = [(c, a.force) for c in cids]
    results = []
    if a.procs > 1:
        with Pool(a.procs) as pool:
            for r in pool.imap_unordered(_worker, jobs, chunksize=8):
                results.append(r)
    else:
        results = [_worker(j) for j in jobs]

    ok = [r for r in results if "error" not in r and not r.get("skipped")]
    sk = [r for r in results if r.get("skipped")]
    fail = [r for r in results if "error" in r]
    best = {r["cid"]: r["k"] for r in ok if "k" in r}
    if best:
        prev = json.loads(C.ABRANK_BEST_SAMPLE.read_text()) if C.ABRANK_BEST_SAMPLE.exists() else {}
        prev.update(best); C.ABRANK_BEST_SAMPLE.write_text(json.dumps(prev))
    if ok:
        nn = np.array([r["num_nodes"] for r in ok]); ks = np.array([r["k"] for r in ok])
        print(f"[abrank] built {len(ok)} (skipped {len(sk)}). nodes mean={nn.mean():.0f} "
              f"min={nn.min()} max={nn.max()}; best-sample hist(0..4)="
              f"{np.bincount(ks, minlength=5).tolist()}", flush=True)
    for r in fail[:20]:
        print(f"[abrank] FAIL {r['cid']}: {r['error']}", flush=True)
    print(f"[abrank] failures: {len(fail)} / {len(cids)}", flush=True)
    print("[abrank] done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
