#!/usr/bin/env python3
"""Cluster the general_protein dimers by SEQUENCE IDENTITY.

Each gp complex is a 2-chain dimer. We:
  1. extract every chain's FULL sequence from cache/mpnn_struct/<cid>.pt (aa index -> AA_ORDER letter;
     the BA-DDG AA enum order == config.AA_ORDER),
  2. cluster all chains at --min-seq-id (default 0.40) with mmseqs easy-cluster (coverage -c 0.8),
  3. map each complex to the UNORDERED pair {clusterA, clusterB} of its two chains' cluster reps,
  4. complexes with the SAME cluster pair -> the SAME complex-cluster.

Writes cache/general_protein/seqid<pct>_clusters.json:
  {"min_seq_id","coverage","n_chains","n_chain_clusters","n_complex_clusters",
   "chain_cluster": {cid: {chain: rep}}, "complex_cluster": {cid: pair_cluster_id},
   "pair_of": {cid: [repA, repB]}, "cluster_sizes": {pair_id: n_complexes}}

  srun -p cpu -c 16 --mem=48G -t 60 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/cluster_gp_seqid.py [--min-seq-id 0.4] [--coverage 0.8]
"""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

AA = C.AA_ORDER                                   # index j -> 1-letter (matches BA-DDG AA enum 0..19)


def chain_seqs(cid: str):
    """{chain_letter: sequence} for a gp complex, from its cached mpnn_struct backbone (residue order)."""
    d = torch.load(C.mpnn_struct_path(cid), map_location="cpu", weights_only=False)
    aa = d["aa"].tolist(); cenc = d["chain_enc"].tolist()
    inv = {row: ch for (ch, ls), row in d["seq_map"].items()}     # row -> chain letter
    seqs: dict[str, list] = defaultdict(list)
    for i, (a, c) in enumerate(zip(aa, cenc)):
        ch = inv.get(i, str(c))                                   # chain letter (fallback: enc int)
        seqs[ch].append(AA[a] if 0 <= a < len(AA) else "X")
    return {ch: "".join(s) for ch, s in seqs.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seq-id", type=float, default=0.40)
    ap.add_argument("--coverage", type=float, default=0.80)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    pct = int(round(a.min_seq_id * 100))

    work = C.GENERAL_PROTEIN_DIR / f"seqid{pct}_work"
    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "chains.fasta"

    gp = sorted(p.stem for p in C.GP_REG_GRAPH_CACHE.glob("*.pt"))
    print(f"[clust] {len(gp)} gp complexes -> extracting chain sequences ...", flush=True)
    per_cid_chains: dict[str, list[str]] = {}                     # cid -> [chain letters in order]
    n_seq = 0
    with open(fasta, "w") as fh:
        for k, cid in enumerate(gp):
            try:
                seqs = chain_seqs(cid)
            except Exception as e:
                print(f"[clust] WARN {cid}: {e!r}", flush=True); continue
            per_cid_chains[cid] = list(seqs.keys())
            for ch, s in seqs.items():
                if s:
                    fh.write(f">{cid}|{ch}\n{s}\n"); n_seq += 1
            if (k + 1) % 5000 == 0:
                print(f"[clust]   {k+1}/{len(gp)} complexes", flush=True)
    print(f"[clust] wrote {n_seq} chain sequences -> {fasta}", flush=True)

    mmseqs = shutil.which("mmseqs") or "/opt/ohpc/pub/apps/anaconda3/bin/mmseqs"
    out_prefix = work / "clust"
    tmp = work / "tmp"
    cmd = [mmseqs, "easy-cluster", str(fasta), str(out_prefix), str(tmp),
           "--min-seq-id", str(a.min_seq_id), "-c", str(a.coverage), "--cov-mode", "0",
           "--threads", str(a.threads)]
    print(f"[clust] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    # member -> representative (cluster id = rep chain header)
    chain_to_rep: dict[str, str] = {}
    with open(f"{out_prefix}_cluster.tsv") as fh:
        for line in fh:
            rep, mem = line.rstrip("\n").split("\t")
            chain_to_rep[mem] = rep
    reps = set(chain_to_rep.values())
    print(f"[clust] {len(chain_to_rep)} chains -> {len(reps)} chain-clusters "
          f"(min_seq_id={a.min_seq_id}, cov={a.coverage})", flush=True)

    # complex -> unordered pair of chain-cluster reps -> pair cluster id
    chain_cluster: dict[str, dict] = {}
    pair_of: dict[str, list] = {}
    pair_to_id: dict[tuple, int] = {}
    complex_cluster: dict[str, int] = {}
    skipped = 0
    for cid, chains in per_cid_chains.items():
        cr = {}
        for ch in chains:
            h = f"{cid}|{ch}"
            if h in chain_to_rep:
                cr[ch] = chain_to_rep[h]
        if len(cr) < 2:                                          # need both chains clustered
            skipped += 1; continue
        chain_cluster[cid] = cr
        pair = tuple(sorted(cr.values()))                        # UNORDERED {clusterA, clusterB}
        if len(pair) > 2:                                        # >2 chains (rare): use the full sorted set
            pair = tuple(sorted(set(cr.values())))
        pair_of[cid] = list(pair)
        pid = pair_to_id.setdefault(pair, len(pair_to_id))
        complex_cluster[cid] = pid

    sizes = Counter(complex_cluster.values())
    size_hist = Counter(sizes.values())
    print(f"[clust] {len(complex_cluster)} complexes -> {len(pair_to_id)} complex-clusters "
          f"(unordered cluster-pairs); {skipped} skipped (<2 chains clustered)", flush=True)
    print(f"[clust] complex-cluster size histogram (size: #clusters): "
          f"{dict(sorted(size_hist.items()))}", flush=True)
    big = sizes.most_common(8)
    print(f"[clust] largest complex-clusters (pair_id: #complexes): {big}", flush=True)
    singles = sum(1 for v in sizes.values() if v == 1)
    print(f"[clust] singletons: {singles}/{len(pair_to_id)} clusters are unique complexes "
          f"({singles/len(pair_to_id):.1%})", flush=True)

    out = C.GENERAL_PROTEIN_DIR / f"seqid{pct}_clusters.json"
    json.dump({"min_seq_id": a.min_seq_id, "coverage": a.coverage,
               "n_chains": len(chain_to_rep), "n_chain_clusters": len(reps),
               "n_complexes": len(complex_cluster), "n_complex_clusters": len(pair_to_id),
               "chain_cluster": chain_cluster, "complex_cluster": complex_cluster,
               "pair_of": pair_of, "cluster_sizes": {str(k): v for k, v in sizes.items()}},
              open(out, "w"))
    print(f"[clust] -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
