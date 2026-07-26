#!/usr/bin/env python3
"""Leave-one-antibody-out (k=9) epistasis CV, exploded from the backbone-aligned k=4 folds.

Rationale (user 2026-07-24): 9 antibodies under a k=4 CV gives only 4 held-out points, which is too
few to judge the multi-mut ε head. LOO (k=9) maximizes training data per fold AND yields 9 held-out
evaluation points. Each antibody becomes its OWN held-out fold; the frozen single-ddG backbone for
that fold is the SINGLE 5-fold OOF checkpoint that held THAT antibody's antigen cluster out
(backbone_fold = cid_backbone_fold[cid] from the parent k=4 JSON). NO new single models are trained --
every backbone member already has single folds 0..3, which cover all 9 antibodies (single fold 4 holds
none of the 9).

HER2 stays a natural antigen-level split (Trastuzumab 6oge_DE_A -> backbone fold 1, Pertuzumab
6oge_BC_A -> backbone fold 0), so each HER2 Fab is its own held-out fold with a leak-free backbone. The
pre-existing HER2 cross-leak between the two Fabs at the ε-HEAD level (one is in train when the other is
held out) is unchanged from the k=4 setup -- this is TRUE 9-fold LOO per user decision (2026-07-24).

Fold order is DETERMINISTIC: sorted by (backbone_fold, cid). The ε-ensemble launcher
(scripts/sbatch_pfepiDIST_ens_k9.sh) mirrors this as BBFOLD=(0 0 1 1 2 2 2 3 3); keep them in sync.

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_epistasis_cv_folds_k9.py
"""
from __future__ import annotations
import json

import config as C

SRC = C.CACHE_DIR / "epistasis_cv_bb_folds.json"       # backbone-aligned k=4 (parent)
OUT = C.CACHE_DIR / "epistasis_cv_bb_folds_k9.json"


def main() -> int:
    k4 = json.loads(SRC.read_text())
    cid_bb = k4["cid_backbone_fold"]                    # {cid -> single 5-fold OOF fold that held it out}
    antigen_of = k4["antigen_of"]
    # carry each cid's SKEMPI train-exclude list over from the parent k=4 fold that held it out
    # (only used when a run passes --use-skempi; the default ε-ensemble does not).
    parent_excl = {c: fo.get("skempi_train_exclude_pdbs", [])
                   for fo in k4["folds"] for c in fo["test_cids"]}

    cids = sorted(cid_bb, key=lambda c: (cid_bb[c], c))  # deterministic: (backbone_fold, cid)
    folds = [{
        "fold": i,
        "backbone_fold": cid_bb[c],
        "test_cids": [c],
        "test_antigens": [antigen_of.get(c, "?")],
        "skempi_train_exclude_pdbs": sorted(parent_excl.get(c, [])),
    } for i, c in enumerate(cids)]

    out = {
        "k": len(cids),
        "mode": "leave_one_antibody_out",
        "group_unit": "one antibody per fold; backbone_fold = single 5-fold OOF fold that held its antigen out",
        "parent_k4": str(SRC),
        "antigen_of": antigen_of,
        "cid_fold": {c: i for i, c in enumerate(cids)},
        "cid_backbone_fold": cid_bb,
        "backbone_fold_by_fold": [cid_bb[c] for c in cids],
        "folds": folds,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}  k={out['k']}  BBFOLD={out['backbone_fold_by_fold']}")
    for fo in folds:
        print(f"  fold {fo['fold']}: {fo['test_cids'][0]:12s} antigen={fo['test_antigens'][0]:10s} "
              f"backbone_fold={fo['backbone_fold']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
