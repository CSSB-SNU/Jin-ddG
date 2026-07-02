#!/usr/bin/env python3
"""Map DMS point-mutations (all 20 target AAs) onto interface-graph nodes and
assign the experimental 3-class label, producing config.DMS_LABELS_JSON.

For each cached DMS antibody (config.dms_antibody_cids()):
  1. WT VH/VL from data/dms_exp/<dir>/<ID>_info.csv (position is a 1-based index
     into VH for H-CDR variants, VL for L-CDR variants -- verified ABC101 I51).
  2. Full structure chain sequences (+ per-residue label_seq) from the complex
     .json residue_map. Local-align VH and VL each to the best-scoring antibody
     chain -> map DMS position -> (chain, label_seq).
  3. (chain, label_seq) -> graph node index (skip positions not selected as
     interface nodes). Sanity-check the structure residue identity == DMS wt_aa.
  4. Label per (node, mt_aa) target column: measured -> ddG=-RT*ln(rel) -> +/-0.85 bin;
     non_binding -> destabilizing(2); non_expression/unknown/missing -> drop.
     Multiple rows for one (position, target AA) are aggregated by mean relative_affinity.

Login-node safe (no torch/GPU):
  pixi run python -m data_prep.dms_mapping            # all cached DMS antibodies
  pixi run python -m data_prep.dms_mapping --only ABC106_Bevacizumab --verbose
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch
from Bio.Align import PairwiseAligner, substitution_matrices

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def _aligner() -> PairwiseAligner:
    a = PairwiseAligner()
    a.mode = "local"
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score = -11
    a.extend_gap_score = -1
    return a


def read_wt_vh_vl(antibody_dir: str) -> tuple[str, str]:
    """(VH, VL) WT sequences from the antibody's info CSV.

    Robust to two quirks seen across the 23 dirs: the file may be named
    '*Info.csv' (any case), and the tag cell may carry a length, e.g. 'VH 120'.
    The sequence is the first non-empty cell after the tag.
    """
    d = C.DMS_EXP_DIR / antibody_dir
    info = next((p for p in sorted(d.glob("*.csv"))
                 if "info" in p.name.lower()), None)
    vh = vl = ""
    if info is not None:
        for row in csv.reader(open(info)):
            if not row or not row[0].strip():
                continue
            tag = row[0].split()[0].strip().upper()       # 'VH 120' -> 'VH'
            if tag not in ("VH", "VL"):
                continue
            seq = next((c.strip().upper() for c in row[1:] if c.strip()), "")
            if tag == "VH":
                vh = seq
            else:
                vl = seq
    return vh, vl


def chain_seqs_from_json(cid: str) -> dict[str, tuple[str, list[int]]]:
    """{chain: (seq_1letter, [label_seq...])} for the antibody chains, ordered by
    label_seq. residue_map entries are [label_seq, auth_num, auth_icode, resname]."""
    meta = json.loads(C.complex_json_path(cid).read_text())
    ab_chains = set(meta.get("ab_chains", []))
    out: dict[str, tuple[str, list[int]]] = {}
    for ch, rmap in meta.get("residue_map", {}).items():
        if ch not in ab_chains:
            continue
        rows = sorted(rmap, key=lambda r: r[0])           # by label_seq
        seq = "".join(C.THREE_TO_ONE.get(r[3], "X") for r in rows)
        out[ch] = (seq, [int(r[0]) for r in rows])
    return out


def map_query_to_target(aligner, target_seq: str, query_seq: str):
    """Best-scoring local alignment of query into target.
    Returns (score, {query_idx: target_idx})."""
    if not target_seq or not query_seq:
        return -1e9, {}
    aln = aligner.align(target_seq, query_seq)[0]
    tgt_blocks, qry_blocks = aln.aligned                  # seqA=target, seqB=query
    qmap: dict[int, int] = {}
    for (t_s, t_e), (q_s, q_e) in zip(tgt_blocks, qry_blocks):
        for off in range(t_e - t_s):
            qmap[q_s + off] = t_s + off
    return aln.score, qmap


def best_chain_map(aligner, query_seq: str,
                   chains: dict[str, tuple[str, list[int]]]):
    """Pick the antibody chain the query (VH or VL) aligns to best.
    Returns (chain, label_seq_list, {query_idx: label_seq}) or None."""
    best = None
    for ch, (seq, label_seqs) in chains.items():
        score, qmap = map_query_to_target(aligner, seq, query_seq)
        if best is None or score > best[0]:
            qi2ls = {qi: label_seqs[ti] for qi, ti in qmap.items()
                     if ti < len(label_seqs)}
            best = (score, ch, label_seqs, qi2ls)
    if best is None:
        return None
    _, ch, label_seqs, qi2ls = best
    return ch, label_seqs, qi2ls


def cdr_offsets(rows, vh: str, vl: str, search: int = 12) -> dict:
    """Per (chain_type, cdr) numbering offset delta so that seq[pos-1+delta]==wt_aa.

    DMS files mostly number positions as a 1-based index into VH/VL (delta=0), but
    a few CDRs use antibody (Kabat/IMGT) numbering, giving a constant per-CDR shift.
    A non-zero delta is only accepted when it STRICTLY beats delta=0 and is supported
    by >=2 positions (otherwise a coincidental same-amino-acid match could pick a
    spurious offset). Returns {(chain_type, cdr): delta}.
    """
    out: dict[tuple[str, str], int] = {}
    for ctype, seq in (("H", vh), ("L", vl)):
        if not seq:
            continue
        sub = rows[rows["chain"] == ctype]
        for cdr, grp in sub.groupby("cdr"):
            pw = sorted({(int(r["position"]), r["wt_aa"])
                         for _, r in grp.iterrows() if str(r["position"]).isdigit()})
            if not pw:
                continue
            def matches(d):
                return sum(1 for p, wt in pw
                           if 0 <= p - 1 + d < len(seq) and seq[p - 1 + d] == wt)
            m0 = matches(0)
            best_d, best_m = 0, m0
            for d in range(-search, search + 1):
                if d == 0:
                    continue
                m = matches(d)
                if m > best_m or (m == best_m and abs(d) < abs(best_d)):
                    best_m, best_d = m, d
            # accept a shift only with strong, unambiguous evidence
            if best_d != 0 and not (best_m > m0 and best_m >= 2):
                best_d = 0
            out[(ctype, cdr)] = best_d
    return out


_BIN = False              # bin0 mode (set from --binary): stab/destab at ΔΔG=0, no neutral
_DMS_THRESH = False       # ord3dms mode (set from --dms-thresh): 3-class at DMS cutoffs (0/1.0)
_REG = False              # reg mode (set from --reg): store continuous ΔΔG, drop non_binding


def _ddg_class(ddg: float) -> int:
    """ΔΔG -> class using the active mode's thresholds (bin0, ord3dms, or default ord3)."""
    if _DMS_THRESH:
        return C.ddg_to_class(ddg, lo=C.DDG_LO_DMS, hi=C.DDG_HI_DMS)
    return C.ddg_to_class(ddg, binary=_BIN)


def to_class(status: str, rel: float | None):
    """DMS row -> class or None (drop). non_binding -> most-destabilizing class."""
    if status == "non_binding":
        return 1 if _BIN else 2
    if status == "measured" and rel is not None and rel > 0:
        return _ddg_class(-C.RT * math.log(rel))
    return None


def main() -> int:
    global _BIN, _DMS_THRESH, _REG
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="restrict to one antibody_dir")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--binary", action="store_true",
                    help="bin0 labels (stab if ΔΔG<0 else destab) -> BIN_DMS_LABELS_JSON")
    ap.add_argument("--dms-thresh", action="store_true",
                    help="ord3dms labels: 3-class at DMS cutoffs (stab<0, neutral[0,1), "
                         "destab>=1) -> ORD3DMS_DMS_LABELS_JSON")
    ap.add_argument("--reg", action="store_true",
                    help="regression labels: store continuous ΔΔG (measured only, "
                         "non_binding dropped) -> REG_DMS_LABELS_JSON")
    a = ap.parse_args()
    if sum([a.binary, a.dms_thresh, a.reg]) > 1:
        raise SystemExit("[dms] choose at most one of --binary / --dms-thresh / --reg")
    _BIN = a.binary
    _DMS_THRESH = a.dms_thresh
    _REG = a.reg
    C.ensure_dirs()

    import pandas as pd
    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    df = df[df["mt_aa"] != df["wt_aa"]]                    # drop self-mutations (~360)
    # NOTE: all 20 target AAs kept; mutation_mode selects which to use at eval time.

    ab2cid = C.dms_antibody_cids()
    if a.only:
        ab2cid = {a.only: ab2cid[a.only]} if a.only in ab2cid else {}
        if not ab2cid:
            print(f"[dms] {a.only!r} not a cached DMS antibody")
            return 1

    aligner = _aligner()
    labels: list[dict] = []
    summary: list[dict] = []

    for ab, cid in sorted(ab2cid.items()):
        g = torch.load(C.dms_graph_path(cid), map_location="cpu",
                       weights_only=False)
        node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i
                   for i in range(int(g["num_nodes"]))}
        node_aa = g["node_aa"]

        vh, vl = read_wt_vh_vl(ab)
        chains = chain_seqs_from_json(cid)
        h_map = best_chain_map(aligner, vh, chains) if vh else None
        l_map = best_chain_map(aligner, vl, chains) if vl else None

        rows = df[df["antibody_dir"] == ab]
        offsets = cdr_offsets(rows, vh, vl)    # per-CDR numbering correction
        # aggregate per (mapped node, target AA): rel (measured) + non_binding flag
        agg: dict[tuple[int, str], dict] = defaultdict(
            lambda: {"rels": [], "nb": False, "wt": None, "pos": None,
                     "chain": None, "ls": None})
        stats = {"rows": 0, "no_domain": 0, "wt_mismatch": 0,
                 "not_node": 0, "struct_mismatch": 0, "mapped": 0}

        for _, r in rows.iterrows():
            stats["rows"] += 1
            ctype = r["chain"]                             # 'H' or 'L'
            dm = h_map if ctype == "H" else l_map if ctype == "L" else None
            if dm is None:
                stats["no_domain"] += 1
                continue
            _ch, _ls_list, qi2ls = dm
            try:
                pos = int(r["position"])
            except ValueError:
                continue
            qi = pos - 1 + offsets.get((ctype, r["cdr"]), 0)
            qseq = vh if ctype == "H" else vl
            if qi < 0 or qi >= len(qseq) or qseq[qi] != r["wt_aa"]:
                stats["wt_mismatch"] += 1                  # DMS pos vs WT VH/VL
                continue
            ls = qi2ls.get(qi)
            if ls is None:
                stats["wt_mismatch"] += 1
                continue
            node = node_of.get((_ch, ls))
            if node is None:
                stats["not_node"] += 1                     # not an interface node
                continue
            if node_aa[node] != r["wt_aa"]:
                stats["struct_mismatch"] += 1              # structure != DMS WT
                continue
            mt = r["mt_aa"]
            if C.aa_to_idx(mt) >= C.N_TARGETS:             # non-standard target -> skip
                continue
            e = agg[(node, mt)]
            e["wt"], e["pos"], e["chain"], e["ls"] = r["wt_aa"], pos, _ch, ls
            if r["binding_status"] == "non_binding":
                e["nb"] = True
            elif r["relative_affinity"]:
                e["rels"].append(float(r["relative_affinity"]))

        cdist = {0: 0, 1: 0, 2: 0}
        for (node, mt), e in agg.items():
            ddg = None
            if e["rels"]:
                rel = sum(e["rels"]) / len(e["rels"])
                if rel > 0:
                    ddg = -C.RT * math.log(rel)
            if _REG:
                # regression: keep ONLY measured variants with a continuous ΔΔG
                # (non_binding / no-rel are dropped -- they have no ddg target).
                if ddg is None:
                    continue
                cls = _ddg_class(ddg)
            else:
                if ddg is not None:
                    cls = _ddg_class(ddg)
                elif e["nb"]:
                    cls = 1 if _BIN else 2
                else:
                    continue
            entry = {"cid": cid, "antibody": ab, "node_idx": node,
                     "mt_aa": mt, "aa_idx": C.aa_to_idx(mt),
                     "dms_class": cls, "chain": e["chain"],
                     "label_seq": e["ls"], "position": e["pos"], "wt_aa": e["wt"]}
            if ddg is not None:               # continuous target (additive; used by reg mode)
                entry["ddg"] = ddg
            labels.append(entry)
            cdist[cls] += 1
            stats["mapped"] += 1

        summary.append({"antibody": ab, "cid": cid,
                        "target": C.DMS_TARGET.get(ab, "?"), **stats,
                        "class_dist": cdist})
        if a.verbose:
            print(f"[dms] {ab:24s} {cid:14s} mapped={stats['mapped']:3d} "
                  f"(rows={stats['rows']}, not_node={stats['not_node']}, "
                  f"wt_mismatch={stats['wt_mismatch']}, "
                  f"struct_mismatch={stats['struct_mismatch']})  dist={cdist}")

    out = {"labels": labels, "summary": summary}
    outp = (C.BIN_DMS_LABELS_JSON if _BIN
            else C.ORD3DMS_DMS_LABELS_JSON if _DMS_THRESH
            else C.REG_DMS_LABELS_JSON if _REG
            else C.DMS_LABELS_JSON)
    outp.write_text(json.dumps(out, indent=2))
    tot = {0: 0, 1: 0, 2: 0}
    for x in labels:
        tot[x["dms_class"]] += 1
    n = len(labels)
    print(f"\n[dms] antibodies mapped: {len(summary)}  total node-labels: {n}")
    if n and _BIN:
        print(f"[dms] class dist (bin0)  stab {tot[0]} ({100*tot[0]/n:.1f}%)  "
              f"destab {tot[1]} ({100*tot[1]/n:.1f}%)")
    elif n:
        print(f"[dms] class dist  stab {tot[0]} ({100*tot[0]/n:.1f}%)  "
              f"neutral {tot[1]} ({100*tot[1]/n:.1f}%)  "
              f"destab {tot[2]} ({100*tot[2]/n:.1f}%)")
    print(f"[dms] wrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
