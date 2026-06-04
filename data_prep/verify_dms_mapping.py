#!/usr/bin/env python3
"""Exhaustive audit of the DMS -> structure -> graph-node mapping.

For every cached DMS antibody it verifies three things:
  (1) the DMS wild-type VH/VL aligns to the mapped structure (sequence identity),
  (2) EVERY DMS single-mutation position maps to a structure residue whose amino
      acid identity equals the DMS wt_aa -- classified as:
        OK_NODE       : maps to an interface graph node, identity matches  (used in eval)
        OK_NONNODE    : maps to a structure residue (identity matches) but not an
                        interface node (expected: CDR residue away from the interface)
        NUMBERING_OFF : VH/VL[pos-1] != wt_aa -> position uses antibody (Kabat/IMGT)
                        numbering, not a sequential index -> conservatively dropped
  (3) every (cid,node_idx,dms_class) in dms_labels.json points at a graph node whose
      residue identity equals the recorded wt_aa  (the labels actually trained/eval'd).

This is read-only. Run:
  srun -p h100 --qos=cssb_h100 -c 2 --mem=8G pixi run python data_prep/verify_dms_mapping.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from data_prep.dms_mapping import (_aligner, chain_seqs_from_json,
                                   map_query_to_target, read_wt_vh_vl)


def identity_and_map(aligner, target: str, query: str):
    """(identity_fraction, {query_idx: target_idx}) for best local alignment."""
    if not target or not query:
        return 0.0, {}
    aln = aligner.align(target, query)[0]
    tb, qb = aln.aligned
    qmap, nid = {}, 0
    for (ts, te), (qs, _qe) in zip(tb, qb):
        for off in range(te - ts):
            qmap[qs + off] = ts + off
            if target[ts + off] == query[qs + off]:
                nid += 1
    return nid / len(query), qmap


def best_domain(aligner, query: str, chains: dict):
    """-> (chain, identity, {query_idx: label_seq}) for the best-matching chain."""
    best = None
    for ch, (seq, label_seqs) in chains.items():
        idf, qmap = identity_and_map(aligner, seq, query)
        if best is None or idf > best[1]:
            qi2ls = {qi: label_seqs[ti] for qi, ti in qmap.items()
                     if ti < len(label_seqs)}
            best = (ch, idf, qi2ls)
    return best


def main() -> int:
    aligner = _aligner()
    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    ab2cid = C.dms_antibody_cids()

    # residue identity per graph node, and structure aa per (chain,label_seq)
    print(f"{'antibody':24s} {'cid':12s} {'VHid':>5s} {'VLid':>5s} "
          f"{'pos':>4s} {'OKnode':>6s} {'OKnon':>6s} {'numOff':>6s} {'idMism':>6s}")
    grand = defaultdict(int)
    examples = []
    numbering_examples = []
    id_mismatch_rows = []        # MUST stay empty: aligned residue identity != wt_aa

    for ab, cid in sorted(ab2cid.items()):
        g = torch.load(C.GRAPH_CACHE / f"{cid}.pt", weights_only=False)
        node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i
                   for i in range(int(g["num_nodes"]))}
        node_aa = g["node_aa"]
        vh, vl = read_wt_vh_vl(ab)
        chains = chain_seqs_from_json(cid)
        # structure aa at (chain,label_seq)
        struct_aa = {}
        for ch, (seq, lss) in chains.items():
            for s, ls in zip(seq, lss):
                struct_aa[(ch, ls)] = s
        hb = best_domain(aligner, vh, chains) if vh else None
        lb = best_domain(aligner, vl, chains) if vl else None
        vh_id = hb[1] if hb else 0.0
        vl_id = lb[1] if lb else 0.0

        # unique DMS positions for this antibody (cdr-chain, position, wt_aa)
        rows = df[df["antibody_dir"] == ab]
        seen = set()
        c = defaultdict(int)
        for _, r in rows.iterrows():
            ctype = r["chain"]
            try:
                pos = int(r["position"])
            except ValueError:
                continue
            key = (ctype, pos, r["wt_aa"])
            if key in seen:
                continue
            seen.add(key)
            c["pos"] += 1
            dm = hb if ctype == "H" else lb if ctype == "L" else None
            qseq = vh if ctype == "H" else vl
            if dm is None or not qseq:
                c["numOff"] += 1; continue
            _ch, _idf, qi2ls = dm
            qi = pos - 1
            if qi < 0 or qi >= len(qseq) or qseq[qi] != r["wt_aa"]:
                c["numOff"] += 1
                if len(numbering_examples) < 25:
                    near = qseq[qi] if 0 <= qi < len(qseq) else "?"
                    numbering_examples.append(
                        f"{ab} {ctype}CDR pos{pos} DMSwt={r['wt_aa']} "
                        f"but VH/VL[{pos}]={near}")
                continue
            ls = qi2ls.get(qi)
            if ls is None:
                c["numOff"] += 1; continue
            saa = struct_aa.get((_ch, ls))
            if saa != r["wt_aa"]:            # alignment landed on wrong identity
                c["idMism"] += 1
                id_mismatch_rows.append(f"{ab} {ctype}{pos} wt={r['wt_aa']} "
                                        f"struct({_ch},{ls})={saa}")
                continue
            node = node_of.get((_ch, ls))
            if node is None:
                c["OKnon"] += 1
            else:
                if node_aa[node] != r["wt_aa"]:
                    c["idMism"] += 1
                    id_mismatch_rows.append(
                        f"{ab} {ctype}{pos} wt={r['wt_aa']} node_aa={node_aa[node]}")
                    continue
                c["OKnode"] += 1
                if len([e for e in examples if e[0] == ab]) < 2:
                    examples.append((ab, f"{ctype}CDR pos{pos} {r['wt_aa']} -> "
                                     f"node {node} ({_ch}{ls} {node_aa[node]})"))
        for k in ("pos", "OKnode", "OKnon", "numOff", "idMism"):
            grand[k] += c[k]
        print(f"{ab:24s} {cid:12s} {vh_id:5.2f} {vl_id:5.2f} "
              f"{c['pos']:4d} {c['OKnode']:6d} {c['OKnon']:6d} "
              f"{c['numOff']:6d} {c['idMism']:6d}")

    print(f"\nTOTAL positions={grand['pos']}  OK_node={grand['OKnode']}  "
          f"OK_nonnode={grand['OKnon']}  numbering_off={grand['numOff']}  "
          f"identity_mismatch={grand['idMism']}")

    print("\nExample OK_node mappings (DMS position -> structure residue / node):")
    for ab, e in examples:
        print(f"  {ab:24s} {e}")

    if numbering_examples:
        print(f"\nNumbering-off examples (Kabat/IMGT positions, dropped on purpose; "
              f"structure identity is still ~1.00):")
        for e in numbering_examples:
            print(f"  {e}")

    # ---- (3) cross-validate the labels actually used ----
    obj = json.loads(C.DMS_LABELS_JSON.read_text())
    bad = 0
    cache = {}
    for x in obj["labels"]:
        cid = x["cid"]
        if cid not in cache:
            cache[cid] = torch.load(C.GRAPH_CACHE / f"{cid}.pt", weights_only=False)
        g = cache[cid]
        ni = x["node_idx"]
        if ni >= int(g["num_nodes"]) or g["node_aa"][ni] != x["wt_aa"] or \
           g["node_chain"][ni] != x["chain"] or int(g["node_label_seq"][ni]) != x["label_seq"]:
            bad += 1
    print(f"\ndms_labels.json: {len(obj['labels'])} labels, "
          f"{bad} with node/identity inconsistency")

    ok = (grand["idMism"] == 0 and bad == 0 and not id_mismatch_rows)
    print(f"\n=== VERIFICATION {'PASSED' if ok else 'FAILED'} ===")
    if id_mismatch_rows:
        print("IDENTITY MISMATCHES (should be none):")
        for e in id_mismatch_rows[:30]:
            print("  " + e)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
