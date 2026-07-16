#!/usr/bin/env python3
"""Build the CR9114 combinatorially-complete affinity landscape (Phillips et al. eLife 2021) into the
source pipeline. 2^16 genotypes over 16 VH germline<->somatic toggles, Tite-Seq log10(Kd) vs H1 (4FQI
proxy) and H3 (4FQY co-complex). fluB is ~fully censored -> dropped.

Position -> structure mapping (the hard part): the 16 positions are given as amplicon codon slots
(bnab CR9114/Seq_pipeline/yoda_parser.py constant framework regions + nuc_to_aa germline/somatic
codons). We RECONSTRUCT the somatic VH amplicon R1 & R2 AA blocks and align each to 4FQI/4FQY chain H
(BLOSUM local), pinning each of the 16 codon slots to a structure residue. A self-test requires all 16
pinned residues to equal the somatic AA (mature CR9114 == crystal); build aborts otherwise.

Reference (ΔΔG=0) = the all-somatic genotype (1111...1111 = mature CR9114 = the crystal). A genotype
bit i=0 reverts codon i+1 to germline -> mutation somatic->germline at that residue. Per antigen:
    ddG = RT*ln10*(log10Kd_genotype - log10Kd_somatic) = 1.364*Δ(log10Kd)      (>0 = weaker)
Boundary-pinned (-6.0) genotypes = non-binders -> binding=0 (kept, flagged).

  srun -p cpu -c 8 --mem=48G -t 90 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_cr9114.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import gemmi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_complex import collect_chain
from data_prep.source_graph_common import build_graph_and_struct
from data_prep.dms_mapping import _aligner, map_query_to_target

BNAB = D.RAW_DIR / "bnab-landscapes" / "CR9114"
MERGED = BNAB / "Kd_maxlikelihood" / "kd_processed" / "20210427_HA_unadj_fil_merg_ML.csv"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "cr9114.json"
LN10_RT = C.RT * math.log(10)   # 1.3646

CODON = {'TTT':'F','TCT':'S','TCC':'S','ATC':'I','ACC':'T','GCG':'A','AAT':'N','AAG':'K','AGC':'S',
         'ACT':'T','AGA':'R','TAC':'Y','AGT':'S','AAC':'N','ACA':'T','GCT':'A','ATA':'I','GCC':'A',
         'TTC':'F','ATT':'I','GTC':'V','GTA':'V','TGG':'W','CAG':'Q','CCG':'P','GGG':'G','GGC':'G',
         'TTG':'L','GAG':'E','ATG':'M','CCC':'P','TAT':'Y','CAT':'H','GCA':'A','AAA':'K','GTG':'V',
         'GAC':'D','GGT':'G','CTG':'L','GAT':'D','CGC':'R','CAC':'H','TGT':'C','GAA':'E','ACG':'T',
         'CTC':'L','TCA':'S','CCA':'P','CCT':'P','AGG':'R','CGT':'R','CGG':'R','CGA':'R','CTT':'L',
         'CTA':'L','GTT':'V','TGC':'C','CAA':'Q','GGA':'G'}
def tr(nt): return ''.join(CODON.get(nt[i:i+3], 'X') for i in range(0, len(nt) - len(nt) % 3, 3))
def rc(s):  return s.translate(str.maketrans('ACGT', 'TGCA'))[::-1]

GERM_COD = ['TTT','TCT','TCC','ATC','ACC','GCG','AAT','ACC','AAG','AGC','ACT','TCC','AGC','AGA','TAC','TAC']
SOM_COD  = ['AGT','AAC','AAC','AGT','TCT','ACA','GCT','TCT','ATA','TTT','TCC','AAT','AAT','ACT','TTT','AGC']
GERM = [CODON[c] for c in GERM_COD]
SOM = [CODON[c] for c in SOM_COD]
FORWARD='AAAGCCTCCGGTGGTACC'; CONST1='TACGCCATAAGCTGGGTAAGGCAGGCCCCGGGGCAGGGCTTGGAGTGGATGGGCGGCATC'
CONST2='CCCATATTCGGC'; CONST3='TATGCACAGAAATTTCA'
C4RC='GTCCGC'; C5RC='CAGTTCCATGTAAGCTGT'; C6RC='CAGACT'; C7RC='GTAGACTGCTGTATCTTCAGA'; C8RC='ATAGTAGTAGTAGTTACCGTGTCGTGCACA'
IDX_R1={0:6,1:7,2:8,3:29,4:34,5:35,6:36}
IDX_R2={7:0,8:3,9:4,10:5,11:6,12:13,13:16,14:24,15:35}


def _blocks(cod):
    r1 = FORWARD + cod[0]+cod[1]+cod[2] + CONST1 + cod[3] + CONST2 + cod[4]+cod[5]+cod[6] + CONST3
    r2 = (cod[7] + rc(C4RC) + cod[8]+cod[9]+cod[10]+cod[11] + rc(C5RC) + cod[12] + rc(C6RC)
          + cod[13] + rc(C7RC) + cod[14] + rc(C8RC) + cod[15])
    return tr(r1), tr(r2)


def _best_off(block, seq):
    best = (-1, 0)
    for off in range(-len(block), len(seq)):
        hit = sum(1 for i, a in enumerate(block) if 0 <= off + i < len(seq) and seq[off + i] == a)
        if hit > best[0]:
            best = (hit, off)
    return best


def map_positions(pdb_path):
    """-> {codon_idx(0..15): (chain, auth_num, auth_icode, label_seq)} for chain H, self-tested."""
    m = gemmi.read_structure(str(pdb_path))[0]
    rl = collect_chain(m, "H")
    seq = "".join(r["aa"] for r in rl)
    a1, a2 = _blocks(SOM_COD)
    h1, o1 = _best_off(a1, seq); h2, o2 = _best_off(a2, seq)
    out, ok = {}, 0
    for k in range(16):
        si = (o1 + IDX_R1[k]) if k < 7 else (o2 + IDX_R2[k])
        if not (0 <= si < len(rl)):
            continue
        r = rl[si]
        good = r["aa"] == SOM[k]
        ok += good
        out[k] = (r["chain"], r["auth_num"], r["auth_icode"], r["label_seq"], good)
    return out, ok, (h1, len(a1), h2, len(a2))


def build_one(cid, pdb_path, ag_chains, kd_col, genos):
    posmap, ok, aln = map_positions(pdb_path)
    print(f"[cr9114] {cid}: R1 {aln[0]}/{aln[1]} R2 {aln[2]}/{aln[3]} | somatic self-test {ok}/16", flush=True)
    if ok < 16:
        print(f"[cr9114] {cid}: SELF-TEST FAILED ({ok}/16) -- aborting this cid", flush=True)
        return []
    mut_auth = {(posmap[k][0], posmap[k][1], posmap[k][2]) for k in posmap}
    side_of = {"H": 0, "L": 0}
    side_of.update({c: 1 for c in ag_chains})
    res = build_graph_and_struct(pdb_path, side_of, mut_auth, cid)
    if res["status"] != "ok":
        print(f"[cr9114] {cid}: graph {res['status']}", flush=True); return []
    torch.save(res["graph"], D.src_graph_path(cid))
    if res["mpnn"] is not None:
        torch.save(res["mpnn"], D.src_mpnn_path(cid))
    D.src_extra_path(cid).write_text(json.dumps(
        {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
    node_of = res["node_of"]
    codon_node = {}
    for k in posmap:
        ch, _an, _ic, ls, _g = posmap[k]
        node = node_of.get((ch, ls))
        if node is not None:
            codon_node[k] = node
    if len(codon_node) < 16:
        print(f"[cr9114] {cid}: only {len(codon_node)}/16 codons became nodes -- aborting", flush=True)
        return []

    ref = genos.get("1" * 16)
    if ref is None or ref[kd_col] is None:
        print(f"[cr9114] {cid}: no somatic (all-1) reference for {kd_col}", flush=True); return []
    ref_kd = ref[kd_col]
    records = []
    stat = Counter()
    for g, vals in genos.items():
        v = vals[kd_col]
        if v is None:
            stat["no_kd"] += 1; continue
        rev = [i for i, b in enumerate(g) if b == "0"]      # positions reverted to germline
        if not rev:
            stat["is_somatic_ref"] += 1; continue           # all-somatic = reference (ddG 0)
        muts = [{"node_idx": int(codon_node[i]), "aa_idx": int(C.aa_to_idx(GERM[i])),
                 "wt_idx": int(C.aa_to_idx(SOM[i])), "mt_aa": GERM[i]} for i in rev]
        censored = abs(v - (-6.0)) < 1e-6
        ddg = LN10_RT * (v - ref_kd)
        records.append({"cid": cid, "ab": "CR9114", "src": "cr9114",
                        "interaction": "abag", "label_kind": "apparent_kd",
                        "structure_source": "experimental", "antigen": kd_col.replace("_mean", ""),
                        "antigen_seq_hash": None, "n_mut": len(muts),
                        "binding": 0 if censored else 1, "ddg_exp": float(ddg),
                        "assay_method": "Tite-Seq (yeast-display titration)",
                        "label_unit": "-log10(Kd) [M]", "temperature_K": None,
                        "raw_value": float(v), "raw_ref": float(ref_kd),
                        "log10kd": float(v), "muts": muts})
        stat["kept"] += 1
    print(f"[cr9114] {cid}: kept {stat['kept']} (censored "
          f"{sum(1 for r in records if r['binding']==0)}), ref log10Kd={ref_kd:.3f}", flush=True)
    return records


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)
    # load merged Kd (per genotype: h1_mean, h3_mean, fluB_mean)
    genos = {}
    for r in csv.DictReader(open(MERGED)):
        seq = r["sequence"].strip()
        if len(seq) != 16 or set(seq) - {"0", "1"}:
            continue
        def f(k):
            try:
                return float(r[k])
            except Exception:
                return None
        genos[seq] = {"h1_mean": f("h1_mean"), "h3_mean": f("h3_mean"), "fluB_mean": f("fluB_mean")}
    print(f"[cr9114] loaded {len(genos)} genotypes from merged Kd", flush=True)

    records = []
    records += build_one("cr9114_h1", D.RAW_PDB_DIR / "4FQI.pdb", ["A", "B"], "h1_mean", genos)
    records += build_one("cr9114_h3", D.RAW_PDB_DIR / "4FQY.pdb", ["A", "B"], "h3_mean", genos)

    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_cid": dict(Counter(r["cid"] for r in records)),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())),
        "n_censored": sum(1 for r in records if r["binding"] == 0)}}))
    print(f"[cr9114] TOTAL {len(records)} records (multi {sum(1 for r in records if r['n_mut']>=2)}) "
          f"-> {OUT_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
