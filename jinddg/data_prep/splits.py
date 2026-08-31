#!/usr/bin/env python3
"""Build the train / val / test split (no holdout, per USER DECISION).

- ALL DMS complexes are used for BOTH val and eval (val == test); they are NOT
  split by antibody/target (val_cids == test_cids == dms_cids).
- Training = every prepared FoldX-labelled graph MINUS the label-less locally-built
  overrides (6oge/5tru) and MINUS config.EXCLUDE_CIDS. NO CDR-cluster leakage
  exclusion is applied: the SAbDab-cached DMS structures intentionally appear in
  both train (FoldX-supervised) and eval (scored on DMS labels).

Writes config.SPLIT_JSON. Run AFTER prepare_graphs.py (train candidates are read
from the prepared cache). Login-node safe (no torch/GPU):
  pixi run python -m jinddg.data_prep.splits
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
from jinddg import config as C


def load_cdr_clusters() -> dict[str, str]:
    """complex_id -> cluster_rep."""
    out = {}
    with open(C.CDR_CLUSTER) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ci, ri = hdr.index("complex_id"), hdr.index("cluster_rep")
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) > ri:
                out[p[ci]] = p[ri]
    return out


def prepared_cids() -> set[str]:
    return {p.stem for p in C.GRAPH_CACHE.glob("*.pt")}


def split_dms_by_target(ab2cid: dict[str, str]) -> tuple[list[str], list[str]]:
    """Greedy target-balanced split of DMS antibodies into (val_abs, test_abs).
    Whole target-groups go to one side; the side with fewer antibodies takes the
    next (largest) group -> deterministic and roughly balanced."""
    groups: dict[str, list[str]] = {}
    for ab in ab2cid:
        groups.setdefault(C.DMS_TARGET.get(ab, ab), []).append(ab)
    val: list[str] = []
    test: list[str] = []
    # largest groups first, ties broken by name for determinism
    for tgt in sorted(groups, key=lambda t: (-len(groups[t]), t)):
        (val if len(val) <= len(test) else test).extend(sorted(groups[tgt]))
    return sorted(val), sorted(test)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-only", action="store_true",
                    help="report the split but do not write split.json")
    a = ap.parse_args()
    C.ensure_dirs()

    prepared = prepared_cids()
    if not prepared:
        print("[split] WARNING: no prepared graphs found in "
              f"{C.GRAPH_CACHE} -- run prepare_graphs.py first.")

    ab2cid = C.dms_antibody_cids()                 # all cached DMS antibodies (22)
    dms_cids = sorted(set(ab2cid.values()))
    # locally-built DMS-only complexes (6oge/5tru) carry no FoldX labels.
    built = {c for c in C.DMS_CID_OVERRIDE.values() if c in prepared}

    # USER DECISION: no held-out split / no leakage exclusion. ALL FoldX-labelled
    # graphs are used for training; ALL DMS complexes are used for validation AND
    # evaluation (val == test). The 19 SAbDab-cached DMS structures therefore appear
    # in BOTH train (supervised by FoldX ALA ddG) and eval (scored on experimental
    # DMS labels); only the label-less locally-built complexes are kept out of train.
    train = sorted(prepared - built - C.EXCLUDE_CIDS)
    val_cids = test_cids = dms_cids
    overlap = sorted(set(train) & set(dms_cids))
    print(f"[split] excluded (duplicate-chain scFv bug): "
          f"{sorted(C.EXCLUDE_CIDS & prepared)}")

    split = {
        "train": train,
        "val": val_cids,
        "test": test_cids,
        "val_antibodies": ab2cid,
        "test_antibodies": ab2cid,
        "note": "no holdout: ALL FoldX data -> train; ALL DMS data -> val == eval",
        "train_overlaps_eval": overlap,
        "n_dms_antibodies_cached": len(ab2cid),
        "n_dms_antibodies_uncached": sum(
            1 for ab, pdb in C.DMS_PDB.items()
            if pdb is not None and ab not in ab2cid),
    }

    print(f"[split] prepared graphs : {len(prepared):,}")
    print(f"[split] TRAIN graphs (all FoldX-labelled): {len(train):,}")
    print(f"[split] VAL == EVAL (all DMS): {len(val_cids)} complexes / "
          f"{len(ab2cid)} antibodies")
    print(f"[split] note: {len(overlap)} DMS structures also appear in train "
          f"(FoldX labels) -- intentional, per user (no holdout).")

    if not a.print_only:
        C.SPLIT_JSON.write_text(json.dumps(split, indent=2))
        print(f"[split] wrote {C.SPLIT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
