#!/usr/bin/env python3
"""Discover MUTATIONAL ΔΔG from PPB-Affinity ABSOLUTE affinities (non-SKEMPI). Group absolute entries
by (source, receptor_name, ligand_name); within a group, complexes are WT + point-mutants of the same
interaction. We VERIFY by sequence (no Mutations column in PDBbind): fetch each member PDB, extract the
receptor- and ligand-side sequences, take the per-position consensus (=WT), and any member differing
from consensus by 1..K point substitutions (same length, no indels) with a consensus-matching WT member
present is a mutant -> ΔΔG = RT*ln(Kd_mut/Kd_wt). Mutations mapped onto the WT structure graph.

Output: cache/ddg_sources/labels/ppb_ddg.json (src=ppb_ddg) + graphs/mpnn/extra for WT cids.

  srun -p cpu -c 8 --mem=24G -t 90 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_ppb_ddg.py
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
import openpyxl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import data_prep.ddg_sources as D
from data_prep.build_complex import collect_chain
from data_prep.source_graph_common import build_graph_and_struct

XLSX = D.RAW_DIR / "ppb" / "PPB-Affinity.xlsx"
OUT = D.DDG_SOURCES_DIR / "labels" / "ppb_ddg.json"
RCSB = "https://files.rcsb.org/download/{}.pdb"
RT = C.RT
KMAX = 12                     # max point substitutions to call a "mutant"
SRC_INTER = {"SAbDab": "abag", "PDBbind v2020": "ppi", "Affinity Benchmark v5.5": "ppi"}


def fetch(pdb):
    p = D.RAW_PDB_DIR / f"{pdb}.pdb"
    if not p.exists():
        try:
            urllib.request.urlretrieve(RCSB.format(pdb), p)
        except Exception:
            return None
    return p if p.exists() else None


def side_seq(model, chains):
    """concat 1-letter seq + aligned [(chain,auth,icode)] over the given chains (in order)."""
    seq = []; idx = []
    for ch in chains:
        for r in collect_chain(model, ch):
            seq.append(r["aa"])
            idx.append((ch, r["auth_num"], r["auth_icode"]))
    return "".join(seq), idx


def main() -> int:
    for d in (D.SRC_GRAPH_DIR, D.SRC_EXTRA_DIR, D.SRC_MPNN_DIR, D.RAW_PDB_DIR, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    ws = wb["Sheet1"]; it = ws.iter_rows(values_only=True); hdr = list(next(it)); I = {h: i for i, h in enumerate(hdr)}

    def g(r, n):
        return r[I[n]]
    groups = defaultdict(dict)     # (src,rname,lname) -> {pdb: (kd, ligchains, recchains)}
    for r in it:
        src = str(g(r, "Source Data Set"))
        if src == "SKEMPI v2.0":
            continue
        try:
            kd = float(g(r, "KD(M)"))
        except Exception:
            continue
        if kd <= 0:
            continue
        pdb = str(g(r, "PDB")).strip().upper()
        key = (src, str(g(r, "Receptor Name")).strip(), str(g(r, "Ligand Name")).strip())
        lig = [c.strip() for c in str(g(r, "Ligand Chains") or "").split(",") if c.strip()]
        rec = [c.strip() for c in str(g(r, "Receptor Chains") or "").split(",") if c.strip()]
        meth = str(g(r, "Affinity Method") or "").strip() or "unknown"
        try:
            tK = float(str(g(r, "Temperature(K)")).strip())
        except Exception:
            tK = None
        # keep median kd per (key,pdb); store chains + provenance
        groups[key].setdefault(pdb, []).append((kd, lig, rec, meth, tK))
    wb.close()
    cand = {k: v for k, v in groups.items() if len(v) >= 2}
    print(f"[ppbddg] {len(cand)} candidate name-groups with >=2 distinct PDBs", flush=True)

    records = []
    stat = Counter()
    built = set()
    for (src, rname, lname), members in cand.items():
        inter = SRC_INTER.get(src, "ppi")
        # build member seqs
        info = {}
        for pdb, rows in members.items():
            kds = [x[0] for x in rows]
            kd = sorted(kds)[len(kds)//2]
            lig, rec, meth, tK = rows[0][1], rows[0][2], rows[0][3], rows[0][4]
            pp = fetch(pdb)
            if pp is None:
                stat["no_pdb"] += 1; continue
            try:
                m = gemmi.read_structure(str(pp))[0]
            except Exception:
                stat["read_err"] += 1; continue
            rseq, ridx = side_seq(m, rec); lseq, lidx = side_seq(m, lig)
            if not rseq or not lseq:
                stat["empty_side"] += 1; continue
            info[pdb] = {"kd": kd, "rseq": rseq, "lseq": lseq, "ridx": ridx, "lidx": lidx,
                         "lig": lig, "rec": rec, "meth": meth, "tK": tK}
        if len(info) < 2:
            stat["grp_lt2"] += 1; continue
        # keep the modal (rlen,llen) construct
        shape = Counter((len(v["rseq"]), len(v["lseq"])) for v in info.values())
        (RL, LL), _ = shape.most_common(1)[0]
        keep = {p: v for p, v in info.items() if (len(v["rseq"]), len(v["lseq"])) == (RL, LL)}
        if len(keep) < 2:
            stat["grp_noshape"] += 1; continue
        # consensus per side
        cons_r = "".join(Counter(v["rseq"][i] for v in keep.values()).most_common(1)[0][0] for i in range(RL))
        cons_l = "".join(Counter(v["lseq"][i] for v in keep.values()).most_common(1)[0][0] for i in range(LL))
        wt_pdbs = [p for p, v in keep.items() if v["rseq"] == cons_r and v["lseq"] == cons_l]
        if not wt_pdbs:
            stat["no_wt_member"] += 1; continue
        wt_kd = sorted(keep[p]["kd"] for p in wt_pdbs)[len(wt_pdbs)//2]
        wtp = wt_pdbs[0]; wt = keep[wtp]
        # graph on WT structure (side0=ligand, side1=receptor)
        cid = f"ppbddg_{wtp.lower()}_{''.join(wt['lig'])}_{''.join(wt['rec'])}"
        # muts for each non-WT member vs consensus
        mut_members = []
        for p, v in keep.items():
            if p in wt_pdbs:
                continue
            diffs = []
            ok = True
            for i in range(RL):
                if v["rseq"][i] != cons_r[i]:
                    diffs.append(("rec", i, cons_r[i], v["rseq"][i]))
            for i in range(LL):
                if v["lseq"][i] != cons_l[i]:
                    diffs.append(("lig", i, cons_l[i], v["lseq"][i]))
            if not (1 <= len(diffs) <= KMAX):
                stat["skip_nmut"] += 1; continue
            if any(mt == "X" or C.aa_to_idx(mt) >= C.N_TARGETS for _s, _i, _wt, mt in diffs):
                stat["skip_badaa"] += 1; continue
            mut_members.append((p, v["kd"], diffs))
        if not mut_members:
            stat["no_mutant"] += 1; continue

        # build WT graph now (need it to map muts -> nodes)
        if cid not in built:
            pp = D.RAW_PDB_DIR / f"{wtp}.pdb"
            side_of = {c: 0 for c in wt["lig"]}; side_of.update({c: 1 for c in wt["rec"]})
            # force mutated residues (by WT structure auth via consensus index) as nodes
            mut_auth = set()
            for (p, kd, diffs) in mut_members:
                for side, i, w, mt in diffs:
                    ch, an, ic = (wt["ridx"] if side == "rec" else wt["lidx"])[i]
                    mut_auth.add((ch, an, ic))
            res = build_graph_and_struct(pp, side_of, mut_auth, cid)
            if res["status"] != "ok":
                stat[f"graph_{res['status'][:10]}"] += 1; continue
            torch.save(res["graph"], D.src_graph_path(cid))
            if res["mpnn"] is not None:
                torch.save(res["mpnn"], D.src_mpnn_path(cid))
            D.src_extra_path(cid).write_text(json.dumps(
                {"cid": cid, "numbering": "label_seq", "residue_map": res["residue_map"]}))
            built.add(cid)
            GRAPHS[cid] = (res["node_of"], res["node_aa"])
            for ch, d in res["auth2ls"].items():           # (cid,chain,auth,icode) -> node
                for (an, ic), ls in d.items():
                    nd = res["node_of"].get((ch, ls))
                    if nd is not None:
                        AUTH2NODE[(cid, ch, an, ic)] = nd
        node_of, node_aa = GRAPHS[cid]

        for (p, kd, diffs) in mut_members:
            muts = []
            ok = True
            for side, i, w, mt in diffs:
                ch, an, ic = (wt["ridx"] if side == "rec" else wt["lidx"])[i]
                # find node via (chain,label_seq): need label_seq of this auth in the WT graph
                node = AUTH2NODE.get((cid, ch, an, ic))
                if node is None or node_aa[node] != w:
                    ok = False; break
                muts.append({"node_idx": int(node), "aa_idx": int(C.aa_to_idx(mt)),
                             "wt_idx": int(C.aa_to_idx(w)), "mt_aa": mt})
            if not ok or not muts:
                stat["map_fail"] += 1; continue
            records.append({"cid": cid, "ab": f"PPBDDG_{wtp}", "src": "ppb_ddg",
                            "interaction": inter, "label_kind": "ddg",
                            "structure_source": "experimental", "antigen": rname[:40],
                            "antigen_seq_hash": None, "n_mut": len(muts), "binding": 1,
                            "ddg_exp": float(RT * math.log(kd / wt_kd)),
                            "assay_method": keep[p].get("meth", "unknown"), "label_unit": "Kd [M]",
                            "temperature_K": keep[p].get("tK"),
                            "raw_value": float(kd), "raw_ref": float(wt_kd), "muts": muts})
            stat["kept"] += 1

    OUT.write_text(json.dumps({"records": records, "meta": {
        "n_records": len(records), "n_wt_complexes": len(built),
        "by_interaction": dict(Counter(r["interaction"] for r in records)),
        "by_nmut": dict(sorted(Counter(r["n_mut"] for r in records).items())), "stats": dict(stat)}}))
    print(f"[ppbddg] kept {len(records)} ΔΔG records over {len(built)} WT complexes; "
          f"by_interaction {dict(Counter(r['interaction'] for r in records))}", flush=True)
    print(f"[ppbddg] by n_mut {dict(sorted(Counter(r['n_mut'] for r in records).items()))}; stats {dict(stat)}", flush=True)
    print(f"[ppbddg] wrote {OUT}", flush=True)
    return 0


GRAPHS = {}
AUTH2NODE = {}


if __name__ == "__main__":
    raise SystemExit(main())
