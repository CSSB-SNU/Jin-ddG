#!/usr/bin/env python3
"""Build AbDesign (NaturalAntibody; Janusz 2025 mAbs): antibody-antigen single point mutants (CDR, both
heavy & light), ELISA mutant/WT binding RATIO -> pseudo-ΔΔG = -RT*ln(ratio). label_kind=proxy_ratio.

Robust SEQUENCE-ALIGNMENT mapping (AbDesign chain ids / residue numbers do NOT match raw RCSB): locate
the mutation's index in the AbDesign heavy/light sequence via {heavy,light}_positional_imgt_mapping
(seq_idx -> IMGT) inverted with mutation_pos_imgt, then BLOSUM-align that sequence to the RCSB structure
chains to place it on a node (WT-identity verified). side0 = matched heavy+light chains, side1 = the
remaining protein chains (antigen).

  srun -p cpu -c 8 --mem=24G -t 60 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_abdesign.py
"""
from __future__ import annotations

import ast
import csv
import json
import math
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_complex import collect_chain
from data_prep.source_graph_common import build_graph_and_struct
from data_prep.dms_mapping import _aligner, map_query_to_target

CSV = D.RAW_DIR / "abdesign" / "datasets_mut.csv"
OUT = D.DDG_SOURCES_DIR / "labels" / "abdesign.json"
RCSB = "https://files.rcsb.org/download/{}.pdb"
RT = C.RT
NONBIND = 0.05
DDG_CAP = 5.0                  # cap for binding-lost (ratio->0) non-binders (kcal/mol)


def parse_map(s):
    """positional_imgt_mapping '{0: '1', 1: '2', ...}' -> {imgt(str): seq_idx(int)} (inverted)."""
    try:
        d = ast.literal_eval(s)
    except Exception:
        return {}
    return {str(v): int(k) for k, v in d.items()}


def chain_seqs(model, chs):
    """{chain: (seq, [label_seq], [(auth,icode)])} for protein chains."""
    out = {}
    for ch in chs:
        rl = collect_chain(model, ch)
        if rl:
            out[ch] = ("".join(r["aa"] for r in rl), [r["label_seq"] for r in rl],
                       [(r["auth_num"], r["auth_icode"]) for r in rl])
    return out


def best_chain(aln, query, cseqs):
    best = (-1e9, None, {})
    for ch, (s, ls, au) in cseqs.items():
        score, qmap = map_query_to_target(aln, s, query)
        if score > best[0]:
            best = (score, ch, qmap)
    return best[1], best[2]         # chain, {query_idx: chain_seq_idx}


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, D.RAW_PDB_DIR, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(CSV)))
    by_pdb = defaultdict(list)
    for r in rows:
        by_pdb[r["pdb_name"].strip().upper()].append(r)
    aln = _aligner()
    records = []
    stat = Counter()
    for pdb, prows in sorted(by_pdb.items()):
        r0 = prows[0]
        hseq, lseq = r0.get("heavy_sequence", ""), r0.get("light_sequence", "")
        hmap, lmap = parse_map(r0.get("heavy_positional_imgt_mapping")), parse_map(r0.get("light_positional_imgt_mapping"))
        pp = D.RAW_PDB_DIR / f"{pdb}.pdb"
        if not pp.exists():
            try:
                urllib.request.urlretrieve(RCSB.format(pdb), pp)
            except Exception:
                stat["no_pdb"] += 1; continue
        try:
            model = gemmi.read_structure(str(pp))[0]
        except Exception:
            stat["read_err"] += 1; continue
        allch = [c.name for c in model]
        cseqs = chain_seqs(model, allch)
        if not cseqs:
            stat["no_chains"] += 1; continue
        # identify heavy/light structure chains by aligning the AbDesign seqs
        hch, hqmap = best_chain(aln, hseq, cseqs) if hseq else (None, {})
        lch, lqmap = best_chain(aln, lseq, cseqs) if lseq else (None, {})
        ab_chs = {c for c in (hch, lch) if c}
        ag_chs = [c for c in cseqs if c not in ab_chs]
        if not ab_chs or not ag_chs:
            stat["no_side"] += 1; continue

        # map each mutation -> structure (chain, label_seq, auth) via seq_idx (imgt) + alignment
        # first pass: collect mut_auth for graph node forcing
        mapped = []                 # (row, chain, label_seq, auth, icode, wt, mt, ratio)
        for r in prows:
            mch = r["mutation_chain_id"].strip()
            on_heavy = (mch == "H")            # mutation_chain_id is canonical H/L, NOT the structure chain id
            seq, pmap, qmap, sch = (hseq, hmap, hqmap, hch) if on_heavy else (lseq, lmap, lqmap, lch)
            if not seq or sch is None:
                stat["no_seqchain"] += 1; continue
            imgt = str(r.get("mutation_pos_imgt", "")).strip()
            si = pmap.get(imgt)
            if si is None or not (0 <= si < len(seq)):
                stat["imgt_unmapped"] += 1; continue
            wt, mt = r["orig_residue"].strip(), r["new_residue"].strip()
            if seq[si] != wt and seq[si] != mt:      # neither WT nor MT at that seq idx -> bad map
                stat["seq_id_mismatch"] += 1; continue
            tidx = qmap.get(si)                        # aligned structure-seq index for that chain
            if tidx is None:
                stat["aln_unmapped"] += 1; continue
            _s, ls_list, au_list = cseqs[sch]
            if not (0 <= tidx < len(ls_list)):
                stat["aln_oob"] += 1; continue
            label_seq = ls_list[tidx]; auth = au_list[tidx]
            try:
                ratio = float(r["affinity"])
            except Exception:
                stat["no_aff"] += 1; continue
            mapped.append((sch, label_seq, auth, wt, mt, ratio))

        if not mapped:
            stat["pdb_nomapped"] += 1; continue
        mut_auth = {(sch, au[0], au[1]) for (sch, ls, au, wt, mt, ratio) in mapped}
        side_of = {c: 0 for c in ab_chs}; side_of.update({c: 1 for c in ag_chs})
        cid = f"abdesign_{pdb.lower()}_{''.join(sorted(ab_chs))}_{''.join(sorted(ag_chs))}"
        res = build_graph_and_struct(pp, side_of, mut_auth, cid)
        if res["status"] != "ok":
            stat[f"graph_{res['status'][:10]}"] += 1; continue
        torch.save(res["graph"], D.src_graph_path(cid))
        if res["mpnn"] is not None:
            torch.save(res["mpnn"], D.src_mpnn_path(cid))
        D.src_extra_path(cid).write_text(json.dumps(
            {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
        node_of, node_aa = res["node_of"], res["node_aa"]
        antigen = str(r0.get("dataset") or pdb)
        kept_cid = 0
        for (sch, label_seq, auth, wt, mt, ratio) in mapped:
            node = node_of.get((sch, label_seq))
            if node is None:
                stat["node_missing"] += 1; continue
            if node_aa[node] != wt:
                stat["wt_mismatch"] += 1; continue
            mi = C.aa_to_idx(mt)
            if mi >= C.N_TARGETS or mt == wt:
                stat["bad_target"] += 1; continue
            # ratio<=0 (or <NONBIND) = binding lost -> non-binder, censored cap (keep, flagged)
            if ratio <= 0:
                ddg = DDG_CAP; nonbind = True; stat["nonbinder_capped"] += 1
            else:
                ddg = min(-RT * math.log(ratio), DDG_CAP); nonbind = ratio < NONBIND
            records.append({"cid": cid, "ab": f"ABDESIGN_{pdb}", "src": "abdesign",
                            "interaction": "abag", "label_kind": "proxy_ratio",
                            "structure_source": "experimental", "antigen": antigen,
                            "antigen_seq_hash": None, "n_mut": 1,
                            "binding": 0 if nonbind else 1,
                            "ddg_exp": float(ddg),
                            "assay_method": "ELISA (mut/WT binding ratio)",
                            "label_unit": "ELISA binding ratio (rel WT=1)", "temperature_K": None,
                            "raw_value": float(ratio), "raw_ref": 1.0, "elisa_ratio": float(ratio),
                            "muts": [{"node_idx": int(node), "aa_idx": int(mi),
                                      "wt_idx": int(C.aa_to_idx(wt)), "mt_aa": mt}]})
            stat["kept"] += 1; kept_cid += 1
        print(f"[abdesign] {cid}: {kept_cid}/{len(prows)} kept (heavy={hch} light={lch} ag={ag_chs})", flush=True)

    OUT.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_complexes": len({r["cid"] for r in records}),
        "n_nonbinder": sum(1 for r in records if r["binding"] == 0), "stats": dict(stat)}}))
    print(f"[abdesign] kept {len(records)} over {len({r['cid'] for r in records})} complexes; stats {dict(stat)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
