#!/usr/bin/env python3
"""Pool every per-source label file (cache/ddg_sources/labels/<key>.json) into ONE collection store
and print a categorized integrity report. COLLECTION stage: no leakage/dedup applied (deferred to
the CV-split stage); this is the "gather all, categorized" deliverable.

Output: cache/ddg_sources_labels.json  {records:[unified schema], meta:{report...}}

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_ddg_collection.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_prep.ddg_sources as D

LABELS_DIR = D.DDG_SOURCES_DIR / "labels"


def main() -> int:
    records = []
    per_file = {}
    for f in sorted(LABELS_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        recs = d.get("records", [])
        per_file[f.stem] = len(recs)
        records.extend(recs)

    def mult(r):
        return "single" if int(r["n_mut"]) == 1 else "multi"

    by_src = defaultdict(lambda: {"n": 0, "single": 0, "multi": 0, "cids": set(),
                                  "label_kind": "", "nonbinder": 0,
                                  "cid_inter": {}})   # cid -> interaction (per-complex)
    for r in records:
        s = by_src[r["src"]]
        s["n"] += 1
        s[mult(r)] += 1
        s["cids"].add(r["cid"])
        s["cid_inter"][r["cid"]] = r.get("interaction", "?")   # interaction tagged PER COMPLEX
        s["label_kind"] = r.get("label_kind", "?")
        s["nonbinder"] += 1 if int(r.get("binding", 1)) == 0 else 0

    report = {
        "n_records": len(records),
        "n_complexes": len({r["cid"] for r in records}),
        "by_interaction": dict(Counter(r.get("interaction", "?") for r in records)),
        "by_label_kind": dict(Counter(r.get("label_kind", "?") for r in records)),
        "by_multiplicity": dict(Counter(mult(r) for r in records)),
        "multi_by_interaction": dict(Counter(r.get("interaction", "?") for r in records if int(r["n_mut"]) >= 2)),
        "by_nmut": dict(sorted(Counter(int(r["n_mut"]) for r in records).items())),
        "n_nonbinder": sum(1 for r in records if int(r.get("binding", 1)) == 0),
        "per_source": {k: {"n": v["n"], "single": v["single"], "multi": v["multi"],
                           "complexes": len(v["cids"]),
                           "interaction_by_cplx": dict(Counter(v["cid_inter"].values())),
                           "label_kind": v["label_kind"], "nonbinder": v["nonbinder"]}
                       for k, v in sorted(by_src.items())},
        "per_file": per_file,
    }
    D.DDG_LABELS_JSON.write_text(json.dumps({"records": records, "meta": report}))

    print(f"[collect] {report['n_records']} records / {report['n_complexes']} complexes "
          f"-> {D.DDG_LABELS_JSON}")
    print(f"[collect] by interaction: {report['by_interaction']}")
    print(f"[collect] by multiplicity: {report['by_multiplicity']}  (multi by interaction: {report['multi_by_interaction']})")
    print(f"[collect] by label_kind: {report['by_label_kind']}   nonbinder={report['n_nonbinder']}")
    print(f"[collect] per source (interaction tagged PER COMPLEX):")
    hdr = f"  {'src':10s}{'label_kind':12s}{'n':>7}{'single':>8}{'multi':>8}{'cplx':>6}  interaction_by_complex"
    print(hdr)
    for k, v in report["per_source"].items():
        print(f"  {k:10s}{v['label_kind']:12s}{v['n']:>7}{v['single']:>8}{v['multi']:>8}"
              f"{v['complexes']:>6}  {v['interaction_by_cplx']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
