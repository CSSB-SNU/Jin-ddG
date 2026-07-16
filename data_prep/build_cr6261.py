#!/usr/bin/env python3
"""Build the CR6261 combinatorial germline<->somatic affinity landscape (Phillips et al. 2021, eLife
71393; same platform as CR9114). 2^11 = 2048 genotypes over 11 VH germline<->somatic toggles, Tite-Seq
-log10(Kd) vs H1 (A/New Caledonia; structure 3GBN) and H9 (A/Hong Kong; antibody-side, 3GBN proxy). This
is the COMPLEMENTARY-epistasis control to CR9114 (same assay, different epistasis structure).

The 11 mutations (bit order = IMGT position order 29,35,65,66,69,82,83,84,85,87,112.1; germline->somatic)
were resolved from the eLife Golden-Gate library primer names (supp3: CR6261_library_primers, e.g.
f1_for_T28P_S30R, f3_revL104_V) cross-checked against the IGHV1-69 germline and the 3GBN somatic crystal;
their 3GBN chain-H sequence indices were pinned by ANARCI/IMGT numbering (all 11 structure residues == the
somatic AA -> self-test). Reference (ddG=0) = the all-somatic genotype (1...1 = mature CR6261 = crystal).
A genotype bit i=0 reverts position i to germline -> mutation somatic->germline on the crystal. Values are
-log10(Kd) (higher = tighter), so per antigen:  ddG = -RT*ln10*(nlk_genotype - nlk_somatic)  (>0 = weaker).

  srun -p cpu -c 8 --mem=24G -t 30 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_cr6261.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_complex import collect_chain
from data_prep.source_graph_common import build_graph_and_struct

import gemmi

PDB = D.RAW_PDB_DIR / "3GBN.pdb"
KDIR = D.RAW_DIR / "bnab-landscapes" / "CR6261" / "Kd_meanbin"
OUT = D.DDG_SOURCES_DIR / "labels" / "cr6261.json"
LN10_RT = C.RT * math.log(10.0)                      # 1.3654; ΔΔG = -LN10_RT*(nlk - nlk_ref)
HEAVY, LIGHT, ANTIGEN = "H", "L", ["A", "B"]

# bit order (IMGT 29,35,65,66,69,82,83,84,85,87,112.1): (3GBN chain-H seq index, germline AA, somatic AA)
MUTS = [(27, "T", "P"), (29, "S", "R"), (57, "A", "T"), (58, "N", "K"), (61, "Q", "P"),
        (73, "K", "D"), (74, "S", "F"), (75, "T", "A"), (76, "S", "G"), (78, "A", "V"), (103, "L", "V")]
NBIT = len(MUTS)
# antigen -> replicate letters (a/b/c = H1 [3GBN-matched]; x/y/z = H9 [antibody-side, 3GBN proxy])
ANTIGENS = {"H1": (["a", "b", "c"], True), "H9": (["x", "y", "z"], False)}


def load_geno(letters):
    """mean -log10(Kd) per genotype across replicate letters; + boundary (min) for non-binder flag."""
    acc = defaultdict(list)
    for r in letters:
        f = KDIR / f"6261{r}_results" / f"6261{r}_kd_meanbin_err.csv"
        for row in csv.reader(open(f)):
            if len(row) < 2 or len(row[0]) != NBIT or set(row[0]) - {"0", "1"}:
                continue
            try:
                acc[row[0]].append(float(row[1]))
            except ValueError:
                continue
    geno = {g: sum(v) / len(v) for g, v in acc.items()}
    floor = min(geno.values())
    return geno, floor


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    # locate the 11 mutation residues on 3GBN chain H (seq index -> label_seq, auth)
    model = gemmi.read_structure(str(PDB))[0]
    hrl = collect_chain(model, HEAVY)
    posinfo = {}                                       # bit -> (label_seq, auth_num, auth_icode, som)
    for bit, (si, germ, som) in enumerate(MUTS):
        r = hrl[si]
        assert r["aa"] == som, f"bit{bit} 3GBN[{si}]={r['aa']} != somatic {som}"
        posinfo[bit] = (r["label_seq"], r["auth_num"], r["auth_icode"], som)
    mut_auth = {(HEAVY, posinfo[b][1], posinfo[b][2]) for b in posinfo}
    side_of = {HEAVY: 0, LIGHT: 0}
    side_of.update({c: 1 for c in ANTIGEN})

    records = []
    for ag, (letters, matched) in ANTIGENS.items():
        geno, floor = load_geno(letters)
        ref = geno.get("1" * NBIT)
        if ref is None:
            print(f"[cr6261] {ag}: no all-somatic reference; skip", flush=True)
            continue
        cid = f"cr6261_{ag.lower()}"
        res = build_graph_and_struct(PDB, side_of, mut_auth, cid)
        if res["status"] != "ok":
            print(f"[cr6261] {cid}: graph {res['status']}", flush=True)
            continue
        torch.save(res["graph"], D.src_graph_path(cid))
        if res["mpnn"] is not None:
            torch.save(res["mpnn"], D.src_mpnn_path(cid))
        D.src_extra_path(cid).write_text(json.dumps(
            {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
        node_of, node_aa = res["node_of"], res["node_aa"]
        # bit -> node (verify somatic identity)
        bit_node = {}
        ok = True
        for b in posinfo:
            ls, _an, _ic, som = posinfo[b]
            nd = node_of.get((HEAVY, ls))
            if nd is None or node_aa[nd] != som:
                ok = False
                break
            bit_node[b] = nd
        if not ok or len(bit_node) != NBIT:
            print(f"[cr6261] {cid}: node/somatic self-test FAILED ({len(bit_node)}/{NBIT}); skip", flush=True)
            continue

        stat = Counter()
        for g, v in geno.items():
            rev = [i for i, bit in enumerate(g) if bit == "0"]     # positions reverted to germline
            if not rev:
                stat["somatic_ref"] += 1
                continue
            muts = [{"node_idx": int(bit_node[i]), "aa_idx": int(C.aa_to_idx(MUTS[i][1])),
                     "wt_idx": int(C.aa_to_idx(MUTS[i][2])), "mt_aa": MUTS[i][1]} for i in rev]
            censored = abs(v - floor) < 0.02
            records.append({"cid": cid, "ab": "CR6261", "src": "cr6261",
                            "interaction": "abag", "label_kind": "apparent_kd",
                            "structure_source": "experimental",
                            "antigen": f"influenza HA {ag}" + ("" if matched else " (3GBN H1-complex proxy)"),
                            "antigen_seq_hash": None, "n_mut": len(muts),
                            "binding": 0 if censored else 1,
                            "ddg_exp": float(-LN10_RT * (v - ref)),
                            "assay_method": "Tite-Seq (yeast-display titration)",
                            "label_unit": "-log10(Kd) [M]", "temperature_K": None,
                            "raw_value": float(v), "raw_ref": float(ref), "log10kd": float(-v),
                            "muts": muts})
            stat["kept"] += 1
        print(f"[cr6261] {cid} ({ag}, matched={matched}): kept {stat['kept']} "
              f"(censored {sum(1 for r in records if r['cid']==cid and r['binding']==0)}), "
              f"ref nlk={ref:.3f} floor={floor:.3f}", flush=True)

    OUT.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_complexes": len({r["cid"] for r in records}),
        "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())),
        "by_antigen": dict(Counter(r["antigen"] for r in records))}}))
    print(f"[cr6261] kept {len(records)} over {len({r['cid'] for r in records})} complexes "
          f"(multi {sum(1 for r in records if r['n_mut']>=2)})", flush=True)
    print(f"[cr6261] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
