#!/usr/bin/env python3
"""Build the CH65 combinatorially-complete affinity landscape (Phillips et al. eLife 2023) into the
source pipeline. 2^16 genotypes over 16 UCA<->CH65 toggles (VL + VH), Tite-Seq log10(Kd) vs 3 H1 HA
antigens (MA90, SI06, G189E). Structure 5UGY = CH65 Fab (H,L) + SI06 H1 HA (A,B).

Mapping: CH65-comblib config.yaml ships the FULL construct nucleotide seqs (ancestral=UCA all-0,
descendant=CH65 all-1) as VL-GS-VH. Translate descendant -> somatic AA; split VL|VH at the (G4S)
linker; BLOSUM-align VL->5UGY chain L and VH->chain H; each mutation aa_pos (mutation_list.tsv,
= construct residue #) -> structure node. Self-test: descendant_aa[aa_pos-1]==aa_1 AND the aligned
structure residue == somatic AA for all 16 (aborts otherwise). Synonymous toggle (V98I) makes no AA
change -> occupies a geno bit but contributes no mutation.

Reference (ΔΔG=0) = all-somatic (1111...1111 = CH65 = crystal). bit i=0 reverts mutation i to UCA.
    ddG = 1.364*(log10Kd_genotype - log10Kd_somatic)   (>0 weaker). -6.0 pin = non-binder (binding=0).

  srun -p cpu -c 8 --mem=48G -t 90 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_ch65.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import gemmi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_complex import collect_chain
from data_prep.build_cr9114 import CODON, tr           # reuse codon table + translator
from data_prep.source_graph_common import build_graph_and_struct
from data_prep.dms_mapping import _aligner, map_query_to_target

CH65 = D.RAW_DIR / "CH65-comblib"
CONFIG = CH65 / "Kd_Inference" / "metadata" / "config.yaml"
MUTLIST = CH65 / "Kd_Inference" / "results_CH65" / "mutation_list.tsv"
KD_CSV = CH65 / "CH65_browser" / "data" / "CH65.csv"
PDB = D.RAW_PDB_DIR / "5UGY.pdb"
OUT_LABELS = D.DDG_SOURCES_DIR / "labels" / "ch65.json"
LN10_RT = C.RT * math.log(10)
ANTIGENS = [("ma90", "MA90_log10Kd"), ("si06", "SI06_log10Kd"), ("g189e", "G189E_log10Kd")]


def read_config_seqs():
    """Extract ancestral_seq / descendant_seq (indented nucleotide blocks) from config.yaml."""
    txt = CONFIG.read_text().splitlines()
    seqs = {}
    key = None; buf = []
    for ln in txt:
        m = re.match(r"^(ancestral_seq|descendant_seq):\s*\|", ln)
        if m:
            if key:
                seqs[key] = "".join(buf)
            key = m.group(1); buf = []; continue
        if key is not None:
            if re.match(r"^\s+[ACGTacgt]+\s*$", ln):
                buf.append(ln.strip().upper())
            elif ln.strip() == "":
                continue
            else:
                seqs[key] = "".join(buf); key = None; buf = []
    if key:
        seqs[key] = "".join(buf)
    return seqs.get("ancestral_seq", ""), seqs.get("descendant_seq", "")


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, OUT_LABELS.parent):
        d.mkdir(parents=True, exist_ok=True)

    anc_nt, dsc_nt = read_config_seqs()
    anc_aa, dsc_aa = tr(anc_nt), tr(dsc_nt)
    print(f"[ch65] construct AA len anc={len(anc_aa)} dsc={len(dsc_aa)}", flush=True)

    # mutation list in geno-bit order
    rows = list(csv.DictReader(open(MUTLIST), delimiter="\t"))
    muts_info = [(int(r["aa_pos"]), r["aa_0"], r["aa_1"], r["synonymous"].strip().lower() == "true")
                 for r in rows]
    if len(muts_info) != 16:
        print(f"[ch65] expected 16 mutations, got {len(muts_info)}", flush=True); return 1
    # self-test 1: descendant AA at aa_pos == aa_1 (somatic) for non-synon
    st1 = sum(1 for (ap, a0, a1, syn) in muts_info if not syn and 0 < ap <= len(dsc_aa) and dsc_aa[ap-1] == a1)
    n_nonsyn = sum(1 for m in muts_info if not m[3])
    print(f"[ch65] self-test A (descendant[aa_pos]==somatic): {st1}/{n_nonsyn} non-synon", flush=True)
    if st1 != n_nonsyn:
        print("[ch65] SELF-TEST A FAILED -- construct numbering off; aborting", flush=True); return 1

    # split VL | VH at the (G4S) linker
    lk = re.search(r"(GGGGS){2,}", dsc_aa)
    if not lk:
        print("[ch65] no (G4S) linker found; aborting", flush=True); return 1
    vl_end, vh_start = lk.start(), lk.end()
    vl_aa, vh_aa = dsc_aa[:vl_end], dsc_aa[vh_start:]
    print(f"[ch65] linker at {vl_end}..{vh_start}; VL len {len(vl_aa)} VH len {len(vh_aa)}", flush=True)

    # pre-pass 5UGY chains L (VL) and H (VH): seq + label_seq + auth
    m = gemmi.read_structure(str(PDB))[0]
    chinfo = {}
    for ch in ("L", "H"):
        rl = collect_chain(m, ch)
        chinfo[ch] = {"seq": "".join(r["aa"] for r in rl),
                      "ls": [r["label_seq"] for r in rl],
                      "auth": [(r["auth_num"], r["auth_icode"]) for r in rl]}
    _, qmap_L = map_query_to_target(_aligner(), chinfo["L"]["seq"], vl_aa)   # vl_idx -> L_seq_idx
    _, qmap_H = map_query_to_target(_aligner(), chinfo["H"]["seq"], vh_aa)   # vh_idx -> H_seq_idx

    # map each mutation (aa_pos, construct) -> (chain, label_seq, auth, somatic_aa)
    posmap = {}     # bit index -> dict
    ok_struct = 0
    for i, (ap, a0, a1, syn) in enumerate(muts_info):
        if syn:
            posmap[i] = None; continue
        ci = ap - 1
        if ci < vl_end:                                  # VL
            ti = qmap_L.get(ci)
            ch = "L"
        elif ci >= vh_start:                             # VH
            ti = qmap_H.get(ci - vh_start)
            ch = "H"
        else:
            ti = None; ch = "?"
        if ti is None:
            posmap[i] = None; continue
        info = chinfo[ch]
        struct_aa = info["seq"][ti]
        posmap[i] = {"chain": ch, "label_seq": info["ls"][ti], "auth": info["auth"][ti],
                     "a0": a0, "a1": a1, "struct_aa": struct_aa}
        ok_struct += (struct_aa == a1)
    print(f"[ch65] self-test B (structure residue == somatic): {ok_struct}/{n_nonsyn}", flush=True)
    if ok_struct != n_nonsyn:
        print("[ch65] SELF-TEST B FAILED -- structure alignment off; aborting", flush=True); return 1

    # ---- build 5UGY graph (Fab H,L + HA A,B), force the mapped residues as nodes ----
    mut_auth = {(p["chain"], p["auth"][0], p["auth"][1]) for p in posmap.values() if p}
    side_of = {"H": 0, "L": 0, "A": 1, "B": 1}
    res = build_graph_and_struct(PDB, side_of, mut_auth, "ch65_si06")
    if res["status"] != "ok":
        print(f"[ch65] graph {res['status']}", flush=True); return 1
    node_of = res["node_of"]
    bit_node = {}
    for i, p in posmap.items():
        if p is None:
            bit_node[i] = None; continue
        bit_node[i] = node_of.get((p["chain"], p["label_seq"]))
    if any(bit_node[i] is None for i, p in posmap.items() if p):
        print("[ch65] some mapped residues missing from graph; aborting", flush=True); return 1

    # save graph/struct/extra under all 3 antigen cids (same 5UGY structure; MA90/G189E via SI06 proxy)
    for aname, _ in ANTIGENS:
        cid = f"ch65_{aname}"
        torch.save(res["graph"], D.src_graph_path(cid))
        if res["mpnn"] is not None:
            torch.save(res["mpnn"], D.src_mpnn_path(cid))
        D.src_extra_path(cid).write_text(json.dumps(
            {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))

    # ---- load per-genotype Kd (CH65.csv: variant + <ANT>_log10Kd) ----
    genos = {}
    for r in csv.DictReader(open(KD_CSV)):
        v = r.get("variant", "").strip()
        if len(v) != 16 or set(v) - {"0", "1"}:
            continue
        def f(k):
            try:
                return float(r[k])
            except Exception:
                return None
        genos[v] = {col: f(col) for _, col in ANTIGENS}
    print(f"[ch65] loaded {len(genos)} genotypes", flush=True)

    ref_geno = genos.get("1" * 16)
    records = []
    stat = Counter()
    for aname, col in ANTIGENS:
        cid = f"ch65_{aname}"
        if not ref_geno or ref_geno.get(col) is None:
            print(f"[ch65] {cid}: no somatic reference; skip", flush=True); continue
        ref = ref_geno[col]
        kept = cens = 0
        for g, vals in genos.items():
            v = vals.get(col)
            if v is None:
                continue
            rev = [i for i, b in enumerate(g) if b == "0"]           # reverted-to-UCA bits
            muts = []
            bad = False
            for i in rev:
                p = posmap[i]
                if p is None:                                        # synonymous bit -> no AA change
                    continue
                node = bit_node[i]
                mi = C.aa_to_idx(p["a0"])                            # revert to germline (a0)
                if mi >= C.N_TARGETS or p["a0"] == p["a1"]:
                    bad = True; break
                muts.append({"node_idx": int(node), "aa_idx": int(mi),
                             "wt_idx": int(C.aa_to_idx(p["a1"])), "mt_aa": p["a0"]})
            if bad or not muts:
                continue
            if len({mm["node_idx"] for mm in muts}) != len(muts):
                continue
            censored = abs(v - (-6.0)) < 1e-6
            cens += censored; kept += 1
            records.append({"cid": cid, "ab": "CH65", "src": "ch65",
                            "interaction": "abag", "label_kind": "apparent_kd",
                            "structure_source": "experimental", "antigen": f"H1_{aname}",
                            "antigen_seq_hash": None, "n_mut": len(muts),
                            "binding": 0 if censored else 1,
                            "ddg_exp": float(LN10_RT * (v - ref)),
                            "assay_method": "Tite-Seq (yeast-display titration)",
                            "label_unit": "-log10(Kd) [M]", "temperature_K": None,
                            "raw_value": float(v), "raw_ref": float(ref),
                            "log10kd": float(v), "muts": muts})
        print(f"[ch65] {cid}: kept {kept} (censored {cens}), ref log10Kd={ref:.3f}", flush=True)

    OUT_LABELS.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_multi": sum(1 for r in records if r["n_mut"] >= 2),
        "by_cid": dict(Counter(r["cid"] for r in records)),
        "n_censored": sum(1 for r in records if r["binding"] == 0)}}))
    print(f"[ch65] TOTAL {len(records)} records (multi {sum(1 for r in records if r['n_mut']>=2)}) "
          f"-> {OUT_LABELS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
