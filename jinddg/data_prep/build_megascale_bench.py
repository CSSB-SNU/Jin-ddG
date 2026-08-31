#!/usr/bin/env python3
"""Build the MEGASCALE (Tsuboyama 2023) folding-stability benchmark universe for OUR model.

This is a ZERO-SHOT TRANSFER test: our default model is trained on antibody-antigen BINDING ddG
(FoldX distillation + DMS meta-learning) and has never seen a folding-stability label, a monomer,
or any of these domains. ProteinDPO evaluates on the same data (average per-native-protein Spearman
on a FoldSeek-clustered holdout), so per-domain Spearman is the comparable number.

For every natural/designed domain that has an AlphaFold model in the Zenodo record we build the
same three artefacts the external benchmark harness uses (data_prep/build_ext_ours_feats.py), with
the monomer treated as a single "ab" partner and NO antigen:

  cache/mega_graphs/<dom>.pt   nodes = ALL residues of the chain (a monomer has no interface, so
                               the interface node rule is replaced by "everything"; a context
                               shell would add nothing), edges = the standard 4.5 A heavy-atom
                               rule, side = 0, is_inter = 0
  cache/mega_mpnn/<dom>.pt     ProteinMPNN encoder inputs
  cache/mega_if/<dom>.pt       inverse-folding log-probs; bound == unbound for a monomer (there is
                               no partner to remove), which is the honest featurisation
  cache/bench_ext_megascale.json   the universe (bench/lib/ext_multi.load_ext_universe schema):
                               every variant with a usable ddG_ML, singles AND multis, with
                               ddg_exp NEGATED into our convention (ddG < 0 = stabilizing).

  srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=32G -t 120 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u -m jinddg.data_prep.build_megascale_bench --stage all
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from jinddg.data_prep.build_ext_ours_feats import BB, EDGE_CUTOFF, read_pdb, build_if

MEGA = Path("/public_data02/psh/megascale")
CSV = MEGA / "ddg" / "Processed_K50_dG_datasets" / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv"
PDBDIR = MEGA / "structures" / "AlphaFold_model_PDBs"
GRAPHS = C.CACHE_DIR / "mega_graphs"
MPNN = C.CACHE_DIR / "mega_mpnn"
IFD = C.CACHE_DIR / "mega_if"
UNIV = C.CACHE_DIR / "bench_ext_megascale.json"
VARJ = C.CACHE_DIR / "mega_variants.json"
MUT1 = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def stem(w) -> str:
    w = str(w)
    w = w.split("|", 1)[1] if "|" in w else w
    return w[:-4] if w.endswith(".pdb") else w


# ---------------------------------------------------------------- stage: parse
def parse_csv(max_nmut: int) -> dict:
    import pandas as pd
    cols = pd.read_csv(CSV, nrows=0).columns.tolist()
    print(f"[mega] CSV columns ({len(cols)}): {cols}", flush=True)
    use = [c for c in ("mut_type", "WT_name", "ddG_ML", "dG_ML", "ddG_ML_95CI", "aa_seq", "name")
           if c in cols]
    df = pd.read_csv(CSV, usecols=use, low_memory=False)
    n0 = len(df)
    df["ddG_ML"] = pd.to_numeric(df["ddG_ML"], errors="coerce")
    df = df[df["ddG_ML"].notna()].copy()
    df["dom"] = df["WT_name"].map(stem)
    have = {p.stem for p in PDBDIR.glob("*.pdb")}
    df = df[df["dom"].isin(have)].copy()
    out = defaultdict(list)
    n_bad = 0
    for r in df.itertuples():
        toks = str(r.mut_type).split(":")
        if len(toks) > max_nmut:
            continue
        muts = [MUT1.match(t) for t in toks]
        if any(m is None for m in muts):
            n_bad += 1
            continue
        out[r.dom].append({
            "mut_type": str(r.mut_type), "n_mut": len(muts),
            "muts": [(m.group(1), int(m.group(2)), m.group(3)) for m in muts],
            "ddg_exp": -float(r.ddG_ML),          # NEGATE: our convention, ddG < 0 = stabilizing
        })
    print(f"[mega] rows {n0} -> {len(df)} with ddG_ML & a structure; {n_bad} non-substitution "
          f"(indel/wt) skipped; {len(out)} domains", flush=True)
    return dict(out)


# ---------------------------------------------------------------- stage: feats
def build_graph(dom: str, pdb: Path):
    """Whole-chain monomer graph, node order = residue order (label_seq ascending)."""
    res = read_pdb(pdb)
    keys = [k for k in res if "CA" in res[k]["atoms"]]
    keys.sort(key=lambda k: (k[0], k[1]))
    n = len(keys)
    xyz, own = [], []
    for i, k in enumerate(keys):
        for v in res[k]["atoms"].values():
            xyz.append(v); own.append(i)
    xyz = np.asarray(xyz, float); own = np.asarray(own)
    best = {}
    pr = cKDTree(xyz).query_pairs(r=EDGE_CUTOFF, output_type="ndarray")
    if pr.size:
        a, b = own[pr[:, 0]], own[pr[:, 1]]
        m = a != b
        d = np.linalg.norm(xyz[pr[m, 0]] - xyz[pr[m, 1]], axis=1)
        for u, v, dist in zip(a[m], b[m], d):
            lo, hi = (int(u), int(v)) if u < v else (int(v), int(u))
            if (lo, hi) not in best or dist < best[(lo, hi)]:
                best[(lo, hi)] = float(dist)
    ei = torch.tensor([[lo, hi] for lo, hi in best], dtype=torch.long).t().contiguous()
    ea = torch.tensor([[dist, 0.0] for dist in best.values()], dtype=torch.float32)
    return {
        "cid": dom, "num_nodes": n, "label_version": 2, "n_core": n,
        "aa_idx": torch.tensor([C.aa_to_idx(res[k]["aa"]) for k in keys], dtype=torch.long),
        "side": torch.zeros(n, dtype=torch.long),
        "pos": torch.tensor([res[k]["atoms"]["CA"] for k in keys], dtype=torch.float32),
        "edge_index": torch.cat([ei, ei.flip(0)], 1), "edge_attr": torch.cat([ea, ea], 0),
        "y": torch.full((n, C.N_TARGETS), C.IGNORE_INDEX, dtype=torch.int8),
        "mask": torch.zeros((n, C.N_TARGETS), dtype=torch.float32),
        "node_chain": [k[0] for k in keys], "node_label_seq": [k[1] for k in keys],
        "node_side": ["ab"] * n, "node_aa": [res[k]["aa"] for k in keys],
    }, res


def build_mpnn_struct(dom: str, res):
    """ProteinMPNN encoder inputs over the single chain (same helper shape as build_ext_ours_feats)."""
    keys = [k for k in res if all(b in res[k]["atoms"] for b in BB)]
    keys.sort(key=lambda k: (k[0], k[1]))
    X = [[res[k]["atoms"][b] for b in BB] for k in keys]
    return {"cid": dom, "X": torch.tensor(X, dtype=torch.float32),
            "aa": torch.tensor([C.aa_to_idx(res[k]["aa"]) for k in keys], dtype=torch.long),
            "residue_idx": torch.arange(len(keys), dtype=torch.long),
            "chain_enc": torch.ones(len(keys), dtype=torch.long),
            "mask": torch.ones(len(keys), dtype=torch.float32),
            "seq_map": {k: i for i, k in enumerate(keys)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["parse", "feats", "universe", "all"])
    ap.add_argument("--max-nmut", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for d in (GRAPHS, MPNN, IFD):
        d.mkdir(parents=True, exist_ok=True)

    if a.stage in ("parse", "all"):
        var = parse_csv(a.max_nmut)
        VARJ.write_text(json.dumps(var))
        nv = sum(len(v) for v in var.values())
        hist = defaultdict(int)
        for v in var.values():
            for x in v:
                hist[x["n_mut"]] += 1
        print(f"[mega] parsed {nv} variants over {len(var)} domains; n_mut histogram "
              f"{dict(sorted(hist.items()))}", flush=True)

    var = json.loads(VARJ.read_text())

    if a.stage in ("feats", "all"):
        done = skip = 0
        for dom in sorted(var):
            gp = GRAPHS / f"{dom}.pt"
            if gp.exists() and not a.force:
                skip += 1
                continue
            pdb = PDBDIR / f"{dom}.pdb"
            g, res = build_graph(dom, pdb)
            st = build_mpnn_struct(dom, res)
            torch.save(g, gp)
            torch.save(st, MPNN / f"{dom}.pt")
            torch.save(build_if(st, [g["node_chain"][0]], [], dev), IFD / f"{dom}.pt")
            done += 1
            if done % 50 == 0:
                print(f"[mega] featurised {done} domains", flush=True)
        print(f"[mega] feats: {done} built, {skip} pre-existing", flush=True)

    if a.stage in ("universe", "all"):
        cids, combos = {}, {}
        n_drop_wt = n_drop_node = 0
        for dom in sorted(var):
            g = torch.load(GRAPHS / f"{dom}.pt", map_location="cpu", weights_only=False)
            node_of = {int(l): i for i, l in enumerate(g["node_label_seq"])}
            aa_of = g["node_aa"]
            ch = g["node_chain"][0]
            rows = []
            for v in var[dom]:
                muts, ok = [], True
                for (wt, pos, mt) in v["muts"]:
                    i = node_of.get(pos)
                    if i is None:
                        n_drop_node += 1; ok = False; break
                    if aa_of[i] != wt:                     # WT-identity guard (numbering offset)
                        n_drop_wt += 1; ok = False; break
                    if mt not in C.AA_ORDER or mt == wt:
                        ok = False; break
                    muts.append({"chain": ch, "label_seq": pos, "node_idx": i,
                                 "aa_idx": C.AA_ORDER.index(mt), "wt_idx": C.AA_ORDER.index(wt),
                                 "wt_aa": wt, "mt_aa": mt})
                if not ok or len(muts) != v["n_mut"]:
                    continue
                rows.append({"combo_id": f"{dom}|{v['mut_type']}", "n_mut": v["n_mut"],
                             "binding": 1, "ddg_exp": v["ddg_exp"], "muts": muts})
            if len(rows) < 5:
                continue
            combos[dom] = rows
            cids[dom] = {"pdb": str(PDBDIR / f"{dom}.pdb"), "ab": [ch], "ag": [],
                         "ab_name": dom, "graph": str(GRAPHS / f"{dom}.pt"),
                         "mpnn_struct": str(MPNN / f"{dom}.pt"), "if_logits": str(IFD / f"{dom}.pt"),
                         "n_res": int(g["num_nodes"])}
            print(f"[mega] {dom}: {len(rows)} variants, {g['num_nodes']} res", flush=True)
        UNIV.write_text(json.dumps({"name": "megascale", "cids": cids, "combos": combos}))
        nv = sum(len(v) for v in combos.values())
        print(f"[mega] universe -> {UNIV}: {len(cids)} domains, {nv} variants "
              f"(dropped {n_drop_wt} WT-mismatch, {n_drop_node} unmapped positions)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
