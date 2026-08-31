#!/usr/bin/env python3
"""Build a SEPARATE multi-mutation DMS evaluation set from the raw `*Multiple*.csv`
files under data/dms_exp/ (the single-mutation pipeline -- dms_point_mutations.csv +
dms_mapping.py -- deliberately drops these).

Each Multiple-file row is one antibody VARIANT carrying >=1 point mutations:
  * within one CDR the sub-mutations are joined by '_'      (G56K_Y57R)
  * across CDRs the CDR column and Variant are colon-joined (HCDR1:HCDR2 ->
    G26R:A55G_K58D_Y59N_K65S)
A 'WT' Variant row is the reference (relative_affinity == 1.0) and is skipped.
relative_affinity == -1.0 is the un-measured / failed sentinel -> dropped.

Combined experimental signal per variant:
  ddg = -RT*ln(relative_affinity)   (same convention as the single DMS set)
  dms_class = config.ddg_to_class(ddg)   {0 stab, 1 neutral, 2 destab}

Each constituent point mutation is mapped onto a graph node by REUSING the verified
single-pipeline machinery (VH/VL local alignment + per-CDR Kabat/IMGT offset
detection + structure-identity check) from data_prep.dms_mapping. A variant is
'fully_mapped' only when every one of its constituent mutations lands on a node of
the DMS eval graph whose structure residue matches the DMS wild-type.

Outputs (both gitignored, regenerable -- live in cache/):
  cache/dms_multi_mutations.csv  -- consolidated raw, one row per variant
  cache/dms_multi_labels.json    -- {labels:[...], summary:[...]} for model eval

Login-node safe (CPU only, no GPU/torch_geometric). Run under SLURM per repo guard:
  srun -p <part> -c 4 --mem=16G -t 60 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -m jinddg.data_prep.build_dms_multi_eval --verbose
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C
from jinddg.data_prep.dms_mapping import (
    _aligner,
    best_chain_map,
    cdr_offsets,
    chain_seqs_from_json,
    read_wt_vh_vl,
)

# antibody_id / antibody_name are recoverable from the dir name "ABCxxx_Name".
_DIR_RE = re.compile(r"^(ABC\d+|\w+?)_(.+)$")
_MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def multiple_files() -> dict[str, list[Path]]:
    """{antibody_dir: [Multiple csv paths]} for every dir holding such files,
    excluding *Design* files (caller asked to defer those)."""
    out: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(C.DMS_EXP_DIR.glob("*/*.csv")):
        name = p.name.lower()
        if "multiple" in name and "design" not in name:
            out[p.parent.name].append(p)
    return dict(out)


def parse_variant(cdr_field: str, variant_field: str):
    """'HCDR1:HCDR2', 'G26R:A55G_K58D' -> [{chain,cdr,wt_aa,position,mt_aa}, ...].
    Returns None if the row cannot be parsed (group-count mismatch or bad token)."""
    cdr_groups = [c.strip() for c in cdr_field.split(":")]
    var_groups = [v.strip() for v in variant_field.split(":")]
    if len(cdr_groups) != len(var_groups) or not cdr_groups:
        return None
    muts = []
    for cdr_tok, vg in zip(cdr_groups, var_groups):
        u = cdr_tok.upper()
        chain = "H" if u.startswith("H") else "L" if u.startswith("L") else None
        if chain is None:
            return None
        for tok in vg.split("_"):
            m = _MUT_RE.match(tok.strip())
            if not m:
                return None
            muts.append({"chain": chain, "cdr": cdr_tok, "wt_aa": m.group(1),
                         "position": int(m.group(2)), "mt_aa": m.group(3)})
    return muts


def read_rows(path: Path):
    """Yield (cdr, variant, rel) from a Multiple csv. Skips WT and rel<=0 rows."""
    df = pd.read_csv(path, dtype=str).fillna("")
    # tolerate column-name casing/spacing ("Relative affinity")
    cols = {c.lower().strip(): c for c in df.columns}
    cdr_c = cols.get("cdr")
    var_c = cols.get("variant")
    rel_c = cols.get("relative affinity") or cols.get("relative_affinity")
    if not (cdr_c and var_c and rel_c):
        raise ValueError(f"{path.name}: missing CDR/Variant/Relative-affinity column "
                         f"(have {list(df.columns)})")
    for _, r in df.iterrows():
        variant = r[var_c].strip()
        if not variant or variant.upper() == "WT":
            continue
        try:
            rel = float(r[rel_c])
        except ValueError:
            continue
        if rel <= 0:                       # -1.0 sentinel / non-measured
            continue
        yield r[cdr_c].strip(), variant, rel


def map_mutations(muts, h_map, l_map, vh, vl, offsets, node_of, node_aa):
    """Map each constituent mutation to a node. Returns (mapped_list, reason) where
    reason is '' on full success or a short tag for the first failure."""
    out = []
    for mu in muts:
        ctype = mu["chain"]
        dm = h_map if ctype == "H" else l_map
        if dm is None:
            return out, "no_domain"
        _ch, _ls_list, qi2ls = dm
        qseq = vh if ctype == "H" else vl
        qi = mu["position"] - 1 + offsets.get((ctype, mu["cdr"]), 0)
        if qi < 0 or qi >= len(qseq) or qseq[qi] != mu["wt_aa"]:
            return out, "wt_mismatch"
        ls = qi2ls.get(qi)
        if ls is None:
            return out, "wt_mismatch"
        node = node_of.get((_ch, ls))
        if node is None:
            return out, "not_node"
        if node_aa[node] != mu["wt_aa"]:
            return out, "struct_mismatch"
        if C.aa_to_idx(mu["mt_aa"]) >= C.N_TARGETS:
            return out, "bad_target"
        out.append({"chain": _ch, "cdr": mu["cdr"], "wt_aa": mu["wt_aa"],
                    "position": mu["position"], "label_seq": ls,
                    "mt_aa": mu["mt_aa"], "node_idx": node,
                    "aa_idx": C.aa_to_idx(mu["mt_aa"])})
    # reject contradictory raw rows that mutate the same residue twice (e.g.
    # 'G56F_G56P'): two target AAs at one node cannot be one coherent variant.
    if len({m["node_idx"] for m in out}) != len(out):
        return out, "dup_position"
    return out, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="restrict to one antibody_dir")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    C.ensure_dirs()

    files_by_ab = multiple_files()
    ab2cid = C.dms_antibody_cids()
    aligner = _aligner()

    labels: list[dict] = []
    summary: list[dict] = []
    csv_rows: list[dict] = []

    for ab in sorted(files_by_ab):
        if a.only and ab != a.only:
            continue
        cid = ab2cid.get(ab)
        if cid is None:
            summary.append({"antibody": ab, "cid": None, "status": "no_cached_graph",
                            "files": [p.name for p in files_by_ab[ab]]})
            if a.verbose:
                print(f"[multi] {ab:24s} SKIP (no cached graph)")
            continue

        g = torch.load(C.dms_graph_path(cid), map_location="cpu", weights_only=False)
        node_of = {(g["node_chain"][i], int(g["node_label_seq"][i])): i
                   for i in range(int(g["num_nodes"]))}
        node_aa = g["node_aa"]
        vh, vl = read_wt_vh_vl(ab)
        chains = chain_seqs_from_json(cid)
        h_map = best_chain_map(aligner, vh, chains) if vh else None
        l_map = best_chain_map(aligner, vl, chains) if vl else None

        # gather raw variants across this antibody's Multiple files
        raw: list[dict] = []
        for path in files_by_ab[ab]:
            for cdr_field, variant, rel in read_rows(path):
                muts = parse_variant(cdr_field, variant)
                if muts is None:
                    continue
                raw.append({"source_file": path.name, "cdr": cdr_field,
                            "variant": variant, "rel": rel, "muts": muts})

        # per-CDR numbering offset, fit on ALL constituent mutations (reuses the
        # verified single-pipeline detector)
        flat = [{"chain": m["chain"], "cdr": m["cdr"],
                 "position": m["position"], "wt_aa": m["wt_aa"]}
                for r in raw for m in r["muts"]]
        offsets = cdr_offsets(pd.DataFrame(flat), vh, vl) if flat else {}

        stats = {"rows": len(raw), "fully_mapped": 0, "partial": 0,
                 "no_domain": 0, "wt_mismatch": 0, "not_node": 0,
                 "struct_mismatch": 0, "bad_target": 0, "dup_position": 0}
        cdist = {0: 0, 1: 0, 2: 0}
        nmut_dist: dict[int, int] = defaultdict(int)

        for r in raw:
            mapped, reason = map_mutations(r["muts"], h_map, l_map, vh, vl,
                                           offsets, node_of, node_aa)
            full = (reason == "")
            ddg = -C.RT * math.log(r["rel"])
            cls = C.ddg_to_class(ddg)
            n_mut = len(r["muts"])
            nmut_dist[n_mut] += 1
            if full:
                stats["fully_mapped"] += 1
                cdist[cls] += 1
                labels.append({
                    "cid": cid, "antibody": ab, "source_file": r["source_file"],
                    "cdr": r["cdr"], "variant": r["variant"], "n_mut": n_mut,
                    "relative_affinity": r["rel"], "ddg": ddg, "dms_class": cls,
                    "muts": mapped})
            else:
                stats["partial"] += 1
                stats[reason] = stats.get(reason, 0) + 1
            csv_rows.append({
                "antibody_dir": ab, "cid": cid, "source_file": r["source_file"],
                "cdr": r["cdr"], "variant": r["variant"], "n_mut": n_mut,
                "relative_affinity": f"{r['rel']:.6g}", "ddg": f"{ddg:.4f}",
                "dms_class": cls, "fully_mapped": int(full),
                "submutations": ";".join(
                    f"{m['chain']}/{m['cdr']}/{m['wt_aa']}{m['position']}{m['mt_aa']}"
                    for m in r["muts"]),
                "mapped_nodes": ";".join(str(m["node_idx"]) for m in mapped),
            })

        summary.append({"antibody": ab, "cid": cid,
                        "target": C.DMS_TARGET.get(ab, "?"),
                        "files": [p.name for p in files_by_ab[ab]],
                        **stats, "class_dist": cdist,
                        "n_mut_dist": dict(sorted(nmut_dist.items()))})
        if a.verbose:
            print(f"[multi] {ab:24s} {cid:14s} rows={stats['rows']:4d} "
                  f"fully_mapped={stats['fully_mapped']:4d} partial={stats['partial']:3d} "
                  f"dist={cdist}  n_mut={dict(sorted(nmut_dist.items()))}")

    # write consolidated CSV
    csv_path = C.CACHE_DIR / "dms_multi_mutations.csv"
    fields = ["antibody_dir", "cid", "source_file", "cdr", "variant", "n_mut",
              "relative_affinity", "ddg", "dms_class", "fully_mapped",
              "submutations", "mapped_nodes"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)

    out = {"labels": labels, "summary": summary}
    labels_path = C.CACHE_DIR / "dms_multi_labels.json"
    labels_path.write_text(json.dumps(out, indent=2))

    n = len(labels)
    tot = {0: 0, 1: 0, 2: 0}
    for x in labels:
        tot[x["dms_class"]] += 1
    print(f"\n[multi] antibodies: {len([s for s in summary if s.get('cid')])}  "
          f"variants(raw)={len(csv_rows)}  fully_mapped={n}")
    if n:
        print(f"[multi] class dist  stab {tot[0]} ({100*tot[0]/n:.1f}%)  "
              f"neutral {tot[1]} ({100*tot[1]/n:.1f}%)  "
              f"destab {tot[2]} ({100*tot[2]/n:.1f}%)")
    print(f"[multi] wrote {csv_path}")
    print(f"[multi] wrote {labels_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
