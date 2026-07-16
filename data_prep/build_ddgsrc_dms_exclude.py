#!/usr/bin/env python3
"""Leak-free exclusion of ddg_sources complexes vs held-out DMS antigens, for PairformerEpi training
augmentation. A ddg_sources complex LEAKS a DMS antigen iff their FULL antigen chains match at >=40%
identity over >=80% of EITHER sequence (mmseqs easy-search, --cov-mode 2 both directions) -- this
catches domain-in-full-protein overlap (e.g. a DMS RBD inside a ddg_sources full spike), which a plain
cluster at -c 0.8 would miss.

FULL antigen sequences (NOT the interface-graph patch, whose epitope-specific coverage would miss
same-antigen/different-epitope leakage):
  - DMS antigen:        FoldX chain_seqs.tsv[(pdb, antigen_chain)], pdb=cid.split('_')[0],
                        antigen chains = cid.split('_')[-1]; name = C.DMS_TARGET[antibody].
  - ddg_sources antigen: src_extra_path residue_map FULL chains; antigen chains from the graph
                        node_side ('ag' for abag; 'ab'+'ag' both partners for ppi, since a PPI
                        partner could itself be a DMS antigen). src=skempi kept (harmless; trainer
                        skips it via --use-skempi).

Output: cache/ddgsrc_dms_exclude.json  {"leak": {ddg_cid: [DMS antigen names]}, "detail": [...], "meta": {...}}

  srun -p gpu -c 8 --mem=24G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_ddgsrc_dms_exclude.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D

MINID, COV = "0.4", "0.8"
CHAIN_SEQS = C.FOLDX / "data" / "seqs" / "chain_seqs.tsv"


def dms_antigen_records():
    """[(fasta_id, name, seq)] full DMS antigen chains from FoldX chain_seqs.tsv."""
    cs = {}
    for r in csv.DictReader(open(CHAIN_SEQS), delimiter="\t"):
        cs[(r["pdb"].lower(), r["chain"])] = r["seq"]
    ab_cids = C.dms_antibody_cids()                     # {antibody: cid}
    cid2ab = {cid: ab for ab, cid in ab_cids.items()}
    out = []
    for cid in sorted(set(ab_cids.values())):
        name = C.DMS_TARGET.get(cid2ab.get(cid, ""), cid2ab.get(cid, cid))
        pdb = cid.split("_")[0].lower()
        for ch in cid.split("_")[-1]:                   # antigen chains = last cid field
            s = cs.get((pdb, ch))
            if s and len(s) >= 10:
                out.append((f"DMS|{name}|{cid}|{ch}", name, s))
    return out


def ddgsrc_antigen_records():
    """[(fasta_id, cid, seq)] full ddg_sources antigen chains (abag: ag side; ppi: both partners)."""
    recs = json.loads(D.DDG_LABELS_JSON.read_text())["records"]
    inter = {}
    for r in recs:
        inter[r["cid"]] = r.get("interaction", "?")
    out = []
    for cid in sorted(inter):
        it = inter[cid]
        if it == "abag":
            want = {"ag"}
        elif it == "ppi":
            want = {"ab", "ag"}
        else:
            continue
        gp = D.src_graph_path(cid)
        ep = D.src_extra_path(cid)
        if not gp.exists() or not ep.exists():
            continue
        g = torch.load(gp, map_location="cpu", weights_only=False)
        chains = {str(g["node_chain"][i]) for i in range(g["num_nodes"]) if str(g["node_side"][i]) in want}
        rm = json.loads(ep.read_text()).get("residue_map", {})
        for ch in chains:
            rows = rm.get(ch)
            if not rows:
                continue
            s = "".join(C.THREE_TO_ONE.get(r[3], "X") for r in rows)
            if len(s) >= 10:
                out.append((f"DS|{cid}|{ch}", cid, s))
    return out


def easy_search(qfa, tfa, tmp, tag):
    """mmseqs easy-search -> set of (query_id, target_id) hits at >=MINID id, >=COV query coverage."""
    m8 = Path(tmp) / f"{tag}.m8"
    subprocess.run(["mmseqs", "easy-search", str(qfa), str(tfa), str(m8), str(Path(tmp) / f"t_{tag}"),
                    "--min-seq-id", MINID, "-c", COV, "--cov-mode", "2", "-v", "1"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    hits = set()
    for ln in m8.read_text().splitlines():
        f = ln.split("\t")
        if len(f) >= 2:
            hits.add((f[0], f[1]))
    return hits


def main() -> int:
    dms_recs = dms_antigen_records()
    ds_recs = ddgsrc_antigen_records()
    print(f"[ddgsrc-excl] DMS antigen chains={len(dms_recs)} ; ddg_sources antigen chains={len(ds_recs)}",
          flush=True)

    with tempfile.TemporaryDirectory(dir=str(C.CACHE_DIR)) as tmp:
        dfa = Path(tmp) / "dms.fasta"
        sfa = Path(tmp) / "ds.fasta"
        dfa.write_text("".join(f">{i}\n{s}\n" for i, _n, s in dms_recs))
        sfa.write_text("".join(f">{i}\n{s}\n" for i, _c, s in ds_recs))
        # DMS-as-query (DMS antigen contained in / matching a ddg_sources antigen) + reverse; union.
        h1 = easy_search(dfa, sfa, tmp, "dms_q")          # (dms_id, ds_id)
        h2 = easy_search(sfa, dfa, tmp, "ds_q")           # (ds_id, dms_id)

    def dms_name(fid):
        return fid.split("|")[1]

    def ds_cid(fid):
        return fid.split("|")[1]

    leak = defaultdict(set)
    for dms_id, ds_id in h1:
        leak[ds_cid(ds_id)].add(dms_name(dms_id))
    for ds_id, dms_id in h2:
        leak[ds_cid(ds_id)].add(dms_name(dms_id))

    detail = [{"cid": c, "dms_antigens": sorted(n)} for c, n in sorted(leak.items())]
    out = {"leak": {c: sorted(n) for c, n in leak.items()}, "detail": detail,
           "meta": {"n_dms_chains": len(dms_recs), "n_ddgsrc_chains": len(ds_recs),
                    "n_leaked_cids": len(leak), "min_seq_id": MINID, "cov": COV, "cov_mode": 2,
                    "n_hits_dms_q": len(h1), "n_hits_ds_q": len(h2)}}
    C.DDGSRC_DMS_EXCLUDE_JSON.write_text(json.dumps(out, indent=1))
    print(f"[ddgsrc-excl] {len(leak)} ddg_sources cids leak >=1 DMS antigen "
          f"-> {C.DDGSRC_DMS_EXCLUDE_JSON}", flush=True)
    by_ag = defaultdict(int)
    for c, n in leak.items():
        for name in n:
            by_ag[name] += 1
    print(f"[ddgsrc-excl] leaked cids per DMS antigen: {dict(sorted(by_ag.items()))}", flush=True)
    for d in detail[:40]:
        print(f"  {d['cid']:32s} leaks {d['dms_antigens']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
