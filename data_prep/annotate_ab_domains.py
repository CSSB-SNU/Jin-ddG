#!/usr/bin/env python3
"""Stage A of the antibody-PLM embedding pipeline: ANARCI-annotate every antibody
chain of every complex in the split, locating the variable domain(s) and their
heavy/light type, and assemble per-complex antibody *units* (one heavy + optional
paired light).

Why this exists
---------------
The antibody PLMs (AntiBERTy, AbLang-1/2, IgBert, IgT5) are trained on ~120-aa
*variable-domain* (Fv) sequences from OAS, but many SAbDab chains here are full
Fab (~213 aa, incl. constant domain). So we embed only the variable domain. ANARCI
gives us, per chain:
  - the V-domain residue span  seq[query_start:query_end]  (query_end EXCLUSIVE;
    verified to land on the canonical V-domain end, e.g. ...TVTVSS / ...TKLEIK),
  - the chain type  H (heavy) / K (kappa) / L (lambda),
and it cleanly handles the three structure types in the dataset:
  - paired antibody : two chains -> one H domain + one K/L domain  -> 1 unit
  - nanobody        : one chain  -> one H domain                   -> 1 unit (heavy only)
  - scFv            : one chain  -> H domain + K/L domain (fused)   -> 1 unit (both spans on one chain)

A residue is identified the same way as in build_esm2_embeddings.py: the complex
.json ``residue_map`` gives, per cleaned chain, rows ``[label_seq, auth_num,
auth_icode, resname]`` sorted by label_seq. Embedding row i of a domain maps back
to ``label_seq[query_start + i]`` -> the graph node whose node_label_seq == that.

Output ``cache/ab_domains.json``::

    {"summary": {...},
     "domains": {cid: {"units": [
         {"heavy": {chain, type, q_start, q_end, seq, label_seq},
          "light": {chain, type, q_start, q_end, seq, label_seq} | null}
     ]}}}

Run (ANARCI needs the hmmscan binary on PATH; the abplm env ships both)::

    srun -p h100 --qos=cssb_h100 -c 16 --mem=32G -t 120 bash -c \
      'export PATH=/home/psh/.conda/envs/abplm/bin:$PATH; \
       /home/psh/.conda/envs/abplm/bin/python \
       /home/psh/MetaLearning/data_prep/annotate_ab_domains.py'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

from anarci import anarci

OUT_PATH = C.CACHE_DIR / "ab_domains.json"
ANARCI_CHUNK = 512          # sequences per anarci() call (each call runs one hmmscan)


def collect_cids() -> List[str]:
    d = json.loads(C.SPLIT_JSON.read_text())
    return sorted(set(d.get("train", [])) | set(d.get("val", [])) | set(d.get("test", [])))


def chain_seq(rows: list) -> Tuple[str, List[int]]:
    """residue_map rows -> (one-letter seq, label_seq list) sorted by label_seq."""
    rows = sorted(rows, key=lambda r: r[0])
    seq = "".join(C.THREE_TO_ONE.get(r[3], "X") for r in rows)
    label_seq = [int(r[0]) for r in rows]
    return seq, label_seq


def gather_ab_chains(cids: List[str]) -> Tuple[Dict[str, Dict[str, Tuple[str, List[int]]]], Dict[str, str]]:
    """-> (per_cid {cid: {chain: (seq, label_seq)}} for ab chains only,
           unique {seq: seq})  (unique seqs are what we run ANARCI on)."""
    per_cid: Dict[str, Dict[str, Tuple[str, List[int]]]] = {}
    unique: Dict[str, str] = {}
    n_missing = 0
    for cid in tqdm(cids, desc="gather", mininterval=2.0):
        jp = C.complex_json_path(cid)
        if not jp.exists():
            n_missing += 1
            continue
        meta = json.loads(jp.read_text())
        rmap = meta.get("residue_map", {})
        ab_chains = meta.get("ab_chains", [])
        chains: Dict[str, Tuple[str, List[int]]] = {}
        for ch in ab_chains:
            rows = rmap.get(ch)
            if not rows:
                continue
            seq, label_seq = chain_seq(rows)
            if seq:
                chains[ch] = (seq, label_seq)
                unique.setdefault(seq, seq)
        if chains:
            per_cid[cid] = chains
    if n_missing:
        print(f"[gather] WARNING: {n_missing} cids had no complex .json", flush=True)
    print(f"[gather] {len(per_cid)} cids, {len(unique)} unique ab-chain seqs", flush=True)
    return per_cid, unique


def run_anarci_unique(unique: Dict[str, str]) -> Dict[str, List[dict]]:
    """ANARCI every unique ab-chain seq (batched). -> {seq: [domain, ...]} where
    domain = {chain_type, q_start, q_end}. Empty list = no antibody domain found."""
    seqs = list(unique.keys())
    out: Dict[str, List[dict]] = {}
    for start in tqdm(range(0, len(seqs), ANARCI_CHUNK), desc="anarci", mininterval=2.0):
        chunk = seqs[start:start + ANARCI_CHUNK]
        names = [(f"s{start + i}", s) for i, s in enumerate(chunk)]
        _numbering, ali_details, _hits = anarci(names, scheme="imgt", output=False)
        for s, doms in zip(chunk, ali_details):
            d_list: List[dict] = []
            for dom in (doms or []):
                d_list.append({
                    "chain_type": dom["chain_type"],
                    "q_start": int(dom["query_start"]),
                    "q_end": int(dom["query_end"]),   # EXCLUSIVE slice end (verified)
                })
            out[s] = d_list
    n_none = sum(1 for v in out.values() if not v)
    print(f"[anarci] {len(out)} unique seqs, {n_none} with no antibody domain", flush=True)
    return out


def make_domain_entry(chain: str, seq: str, label_seq: List[int], dom: dict) -> dict:
    qs, qe = dom["q_start"], dom["q_end"]
    return {
        "chain": chain,
        "type": dom["chain_type"],                 # H / K / L
        "q_start": qs,
        "q_end": qe,
        "seq": seq[qs:qe],                          # variable-domain sequence
        "label_seq": label_seq[qs:qe],             # structure numbering, row-aligned
    }


def assemble_units(per_cid, anarci_by_seq) -> Tuple[dict, dict]:
    """Build per-cid antibody units by pairing heavy with light domains.

    Domains are collected in ab_chain order (and, within an scFv chain, in
    sequence order). Heavy (type H) and light (type K/L) domains are then zipped:
    the i-th heavy pairs with the i-th light. Leftovers (e.g. nanobody = heavy with
    no light; a lone light) become heavy-only / light-only units. This covers
    paired / nanobody / scFv and degrades gracefully on rarer chain layouts."""
    domains_out: dict = {}
    stats = {"paired": 0, "nanobody": 0, "scfv": 0, "heavy_only_other": 0,
             "light_only": 0, "no_domain_chains": 0, "n_units": 0}
    for cid, chains in per_cid.items():
        heavy: List[dict] = []
        light: List[dict] = []
        n_dom_chains = 0
        for ch, (seq, label_seq) in chains.items():
            doms = anarci_by_seq.get(seq, [])
            if not doms:
                stats["no_domain_chains"] += 1
                continue
            n_dom_chains += 1
            # order domains within the chain by start (scFv: VH before VL)
            for dom in sorted(doms, key=lambda d: d["q_start"]):
                entry = make_domain_entry(ch, seq, label_seq, dom)
                (heavy if dom["chain_type"] == "H" else light).append(entry)
        units: List[dict] = []
        n = max(len(heavy), len(light))
        for i in range(n):
            h = heavy[i] if i < len(heavy) else None
            l = light[i] if i < len(light) else None
            if h is None and l is None:
                continue
            units.append({"heavy": h, "light": l})
        if units:
            domains_out[cid] = {"units": units}
            stats["n_units"] += len(units)
            # classify the (common) single-unit complexes for reporting
            if len(units) == 1:
                h, l = units[0]["heavy"], units[0]["light"]
                if h and l and h["chain"] == l["chain"]:
                    stats["scfv"] += 1
                elif h and l:
                    stats["paired"] += 1
                elif h and not l:
                    stats["nanobody"] += 1
                elif l and not h:
                    stats["light_only"] += 1
    return domains_out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    cids = collect_cids()
    print(f"[load] {len(cids)} cids from {C.SPLIT_JSON}", flush=True)
    per_cid, unique = gather_ab_chains(cids)
    anarci_by_seq = run_anarci_unique(unique)
    domains_out, stats = assemble_units(per_cid, anarci_by_seq)

    summary = {
        "n_cids_in": len(cids),
        "n_cids_with_units": len(domains_out),
        "n_unique_ab_seqs": len(unique),
        "scheme": "imgt",
        **stats,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "domains": domains_out}))
    print(f"[done] wrote {out}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
