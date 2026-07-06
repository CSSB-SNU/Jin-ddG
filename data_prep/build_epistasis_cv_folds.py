#!/usr/bin/env python3
"""Backbone-aligned CV split of the pooled epistasis labels, for the current default backbone.

Folds are aligned to the fbpp_ifbu_noesm_cv "default model" backbone folds: each epistasis held-out
fold has a MATCHING backbone (fbpp_ifbu_noesm_cv_f{f}) that ALSO held those antigens out (leak-free
at the backbone level, not just the head). The backbone held-out sets are read from
runs/fbpp_ifbu_noesm_cv_f{0..4}.log (the 'held-out TEST (N): [...]' line). f4 holds out none of our
antibody cids, so this yields 4 folds. HER2 splits naturally (Pertuzumab 6oge_BC_A -> bb-fold 0,
Trastuzumab 6oge_DE_A -> bb-fold 1) — a pre-existing antigen-level split we keep as-is.

Each fold records `backbone_fold` and `backbone_glob` (runs/fbpp_ifbu_noesm_cv_f{f}_*/best.pt) so the
trainer can pick the matching backbone with --backbone match.

SKEMPI multiple (src=="skempi_multi") is a TRAIN-ONLY auxiliary: it never defines a held-out fold
(the default backbone never trained on SKEMPI, so there is no backbone-aligned SKEMPI held-out). Each
fold records `skempi_train_exclude_pdbs` = SKEMPI PDBIDs whose antigen clusters >=40% with a held-out
antibody antigen (from cache/skempi/dms_exclude.json detail[].skempi_members); the trainer drops those
from that fold's train to stay leak-free.

Adalimumab rule (encoded for reporting): in TRAINING keep only n_mut in {2,3,4}; when held-out the
FULL landscape is the test. (The trainer's --all-nmut overrides this at train time.)

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u data_prep/build_epistasis_cv_folds.py
"""
from __future__ import annotations
import argparse
import ast
import json
import re
from collections import Counter, defaultdict

import config as C

ADALI_AB = "ABC108_Adalimumab"
ADALI_TRAIN_NMUT = {2, 3, 4}
LABELS = C.CACHE_DIR / "epistasis_labels.json"
OUT = C.CACHE_DIR / "epistasis_cv_bb_folds.json"


def in_train(v) -> bool:
    return not (v["ab"] == ADALI_AB and v["n_mut"] not in ADALI_TRAIN_NMUT)


def backbone_heldout() -> dict[int, list[str]]:
    """{fbpp_ifbu_noesm_cv fold -> held-out TEST cids}, parsed from runs/fbpp_ifbu_noesm_cv_f{f}.log."""
    out = {}
    for f in range(5):
        log = C.RUNS_DIR / f"fbpp_ifbu_noesm_cv_f{f}.log"
        cids = None
        for line in log.read_text().splitlines():
            m = re.search(r"held-out TEST \(\d+\): (\[.*\])", line)
            if m:
                cids = ast.literal_eval(m.group(1)); break
        if cids is None:
            raise RuntimeError(f"no 'held-out TEST' line in {log}")
        out[f] = cids
    return out


def skempi_exclude_by_antigen() -> dict[str, set]:
    """{DMS antigen name -> {SKEMPI PDBID, ...}} from cache/skempi/dms_exclude.json detail[].skempi_members
    (each is '<PDBID>|<chain>'). Used to drop SKEMPI complexes from a fold whose held-out antibody
    antigen clusters >=40% with them (leak control)."""
    p = C.SKEMPI_DMS_EXCLUDE_JSON
    if not p.exists():
        return {}
    detail = json.loads(p.read_text()).get("detail", [])
    out: dict[str, set] = defaultdict(set)
    for d in detail:
        ag = d["dms_id"].split("|")[0]
        for m in d.get("skempi_members", []):
            out[ag].add(m.split("|")[0].upper())
    return dict(out)


def main() -> int:
    argparse.ArgumentParser().parse_args()  # no args; keep a clean --help
    data = json.loads(LABELS.read_text())["train_val"]

    # SKEMPI multiple is train-only auxiliary: exclude from fold assignment (handled separately below).
    skempi = [v for v in data if v.get("src") == "skempi_multi"]
    ab_data = [v for v in data if v.get("src") != "skempi_multi"]
    skempi_cids = sorted({v["cid"] for v in skempi})
    skempi_pdb = {c: c.split("_")[0].upper() for c in skempi_cids}

    cid_ab, cid_variants = {}, defaultdict(list)
    for v in ab_data:
        cid_variants[v["cid"]].append(v)
        cid_ab[v["cid"]] = v["ab"]
    cids = sorted(cid_variants)                         # antibody cids only
    antigen_of = {cid: C.DMS_TARGET.get(cid_ab[cid], "?") for cid in cids}

    bb = backbone_heldout()
    cid_bb = {c: f for f, hc in bb.items() for c in hc}
    missing = [c for c in cids if c not in cid_bb]
    if missing:
        raise RuntimeError(f"antibody cids not held out by any fbpp_ifbu_noesm_cv fold: {missing}")
    present = sorted({cid_bb[c] for c in cids})         # fbpp folds that hold >=1 antibody cid
    bb_to_idx = {bbf: i for i, bbf in enumerate(present)}
    cid_fold = {c: bb_to_idx[cid_bb[c]] for c in cids}

    ag2skempi = skempi_exclude_by_antigen()
    n_skempi_total = len(skempi_cids)

    folds = []
    for bbf in present:
        i = bb_to_idx[bbf]
        tc = [c for c in cids if cid_bb[c] == bbf]
        held_antigens = sorted({antigen_of[c] for c in tc})
        test_vars = [v for c in tc for v in cid_variants[c]]
        train_vars = [v for c in cids if cid_bb[c] != bbf for v in cid_variants[c] if in_train(v)]
        nm = Counter(v["n_mut"] for v in train_vars)
        # SKEMPI complexes to drop from THIS fold's train (antigen-cluster leak with held antibody antigen)
        excl_pdbs = set()
        for ag in held_antigens:
            excl_pdbs |= ag2skempi.get(ag, set())
        n_skempi_train = sum(1 for c in skempi_cids if skempi_pdb[c] not in excl_pdbs)
        folds.append({
            "fold": i, "backbone_fold": bbf,
            "backbone_glob": str(C.RUNS_DIR / f"fbpp_ifbu_noesm_cv_f{bbf}_*/best.pt"),
            "test_cids": sorted(tc), "test_antigens": held_antigens,
            "n_test": len(test_vars), "n_test_binders": sum(v["binding"] for v in test_vars),
            "n_train": len(train_vars), "n_train_binders": sum(v["binding"] for v in train_vars),
            "train_nmut_min": min(nm), "train_nmut_max": max(nm),
            "skempi_train_exclude_pdbs": sorted(excl_pdbs),
            "n_skempi_complexes_train": n_skempi_train,
        })

    out = {"k": len(present), "mode": "backbone_aligned",
           "group_unit": "fbpp_ifbu_noesm_cv backbone held-out folds (matching leak-free backbone per fold)",
           "adali_train_filter_nmut": sorted(ADALI_TRAIN_NMUT), "antigen_of": antigen_of,
           "cid_fold": cid_fold, "cid_backbone_fold": {c: cid_bb[c] for c in cids},
           "n_skempi_complexes": n_skempi_total, "n_skempi_variants": len(skempi),
           "train_total": sum(in_train(v) for c in cids for v in cid_variants[c]), "folds": folds}
    OUT.write_text(json.dumps(out, indent=2))

    # ---- report ----
    tw = {c: sum(in_train(v) for v in cid_variants[c]) for c in cids}
    print(f"mode=backbone_aligned  k={out['k']}  pooled_ab={len(ab_data)}  "
          f"skempi_variants={len(skempi)} over {n_skempi_total} complexes  train_total_ab={out['train_total']}")
    print(f"\n{'cid':12s}{'antigen':12s}{'ab':24s}{'fold':>5}{'bb_fold':>8}{'train_w':>9}{'all':>8}")
    for c in cids:
        print(f"{c:12s}{antigen_of[c]:12s}{cid_ab[c]:24s}{cid_fold[c]:>5}{cid_bb[c]:>8}{tw[c]:>9}{len(cid_variants[c]):>8}")
    hdr = f"\n{'fold':>4}  {'test_antigens':24s}{'backbone':>22}{'n_test':>7}{'n_train':>8}{'skempi_tr':>10}"
    print(hdr); print("-" * (len(hdr) - 1))
    for fo in folds:
        print(f"{fo['fold']:>4}  {','.join(fo['test_antigens']):24s}"
              f"{'fbpp_ifbu_noesm_cv_f'+str(fo['backbone_fold']):>22}"
              f"{fo['n_test']:>7}{fo['n_train']:>8}{fo['n_skempi_complexes_train']:>10}")
        if fo["skempi_train_exclude_pdbs"]:
            print(f"       skempi-excluded PDBs: {fo['skempi_train_exclude_pdbs']}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
