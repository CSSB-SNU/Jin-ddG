#!/usr/bin/env python3
"""Explicit check that, for EVERY mutation-affinity label used in train/eval, the
WT amino-acid type equals the amino-acid type of the corresponding node in the
INPUT GRAPH the model actually sees (config.dms_graph_path). Cross-checked two
ways:
  (a) graph node_aa  ==  wt_aa stored in dms_labels.json
  (b) graph node_aa  ==  wt_aa re-derived straight from dms_point_mutations.csv
      at (antibody, chain, position)  [fully independent of the stored label]
Prints per-antibody counts and concrete examples."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def main() -> int:
    labels = json.loads(C.DMS_LABELS_JSON.read_text())["labels"]

    # independent WT lookup straight from the DMS CSV: (antibody, H/L, position) -> wt_aa
    df = pd.read_csv(C.DMS_CSV, dtype=str).fillna("")
    csv_wt = {}
    for _, r in df.iterrows():
        if str(r["position"]).isdigit():
            csv_wt.setdefault((r["antibody_dir"], r["chain"], int(r["position"])),
                              set()).add(r["wt_aa"])

    gcache = {}
    per_ab = defaultdict(lambda: {"n": 0, "ok": 0, "bad": []})
    csv_bad = 0
    examples = []
    for x in labels:
        cid = x["cid"]
        if cid not in gcache:
            gcache[cid] = torch.load(C.dms_graph_path(cid), weights_only=False)
        g = gcache[cid]
        ni = x["node_idx"]
        node_aa = g["node_aa"][ni]
        d = per_ab[x["antibody"]]
        d["n"] += 1
        ok = (node_aa == x["wt_aa"]
              and g["node_chain"][ni] == x["chain"]
              and int(g["node_label_seq"][ni]) == x["label_seq"])
        if ok:
            d["ok"] += 1
        else:
            d["bad"].append((cid, ni, x["chain"], x["label_seq"], x["position"],
                             node_aa, x["wt_aa"]))
        # (b) independent CSV cross-check: H or L from the structure side? the label
        # records the DMS chain-type via 'antibody'+'position'; check both H/L sets.
        ctypes = {ct for (a, ct, p) in csv_wt
                  if a == x["antibody"] and p == x["position"]}
        csv_ok = any(node_aa in csv_wt.get((x["antibody"], ct, x["position"]), set())
                     for ct in ctypes)
        if not csv_ok:
            csv_bad += 1
        if len(examples) < 18:
            examples.append((x["antibody"][:18], x["chain"], x["label_seq"],
                             x["position"], f"node={node_aa}", f"dms_wt={x['wt_aa']}",
                             "OK" if ok else "MISMATCH"))

    print("per-antibody: input-graph node aatype == DMS WT aatype")
    tot = tok = 0
    for ab in sorted(per_ab):
        d = per_ab[ab]; tot += d["n"]; tok += d["ok"]
        flag = "" if d["ok"] == d["n"] else f"  <-- MISMATCH {d['bad'][:3]}"
        print(f"  {ab:24s} {d['ok']:3d}/{d['n']:3d}{flag}")

    print(f"\n(a) node_aa == stored wt_aa : {tok}/{tot}")
    print(f"(b) node_aa == CSV-derived WT: {tot - csv_bad}/{tot}")
    print("\nexamples (antibody, struct_chain, label_seq, dms_pos, node_aa, dms_wt, status):")
    for e in examples:
        print("  ", e)
    ok_all = (tok == tot and csv_bad == 0)
    print(f"\n=== {'PASSED' if ok_all else 'FAILED'} ===")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
