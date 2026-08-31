#!/usr/bin/env python3
"""Backbone-aligned CV split of the pooled epistasis labels, for the current default backbone.

Folds are aligned to the DEFAULT single-mut backbone's own 5-fold: each epistasis held-out fold has a
MATCHING backbone fold that ALSO held those antigens out (leak-free at the backbone level, not just
the head). The backbone held-out sets are read from that lineage's own train.log
(the 'held-out TEST (N): [...]' line) -- same parse as analysis/ensemble_oof.heldout().

Backbone lineage = BACKBONE_GLOB below. It was `runs/fbpp_ifbu_noesm_cv_f{f}.log` until 2026-08-14;
those logs no longer exist on disk, and the live default is l2rwsr_l3, so it now points at the
agseq40 (antigen-seqid-40% split) run tree.

Fold count = the number of backbone folds that hold >=1 antibody cid. Under the OLD split that was 4
(f4 held none) and HER2 split across two folds; under the agseq40 split all 5 backbone folds hold at
least one epistasis antibody, so this yields **k=5** and the mapping is the IDENTITY
(cid_fold == cid_backbone_fold) -- which is what lets the ε-head launchers pair `--fold $f` with
`l2rwsr_*_cv_f{f}_*` directly.

Each fold records `backbone_fold` and `backbone_glob` so the trainer can pick the matching backbone
with --backbone match.

SKEMPI multiple (src=="skempi_multi") is a TRAIN-ONLY auxiliary: it never defines a held-out fold
(the default backbone never trained on SKEMPI, so there is no backbone-aligned SKEMPI held-out). Each
fold records `skempi_train_exclude_pdbs` = SKEMPI PDBIDs whose antigen clusters >=40% with a held-out
antibody antigen (from cache/skempi/dms_exclude.json detail[].skempi_members); the trainer drops those
from that fold's train to stay leak-free.

Adalimumab rule (encoded for reporting): in TRAINING keep only n_mut in {2,3,4}; when held-out the
FULL landscape is the test. (The trainer's --all-nmut overrides this at train time.)

  srun -p cpu -c 2 --mem=8G -t 10 env PYTHONPATH=/home/psh/MetaLearning \
    /home/psh/mambaforge/envs/protenix/bin/python -u -m jinddg.data_prep.build_epistasis_cv_folds
"""
from __future__ import annotations
import argparse
import ast
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from jinddg import config as C

ADALI_AB = "ABC108_Adalimumab"
ADALI_TRAIN_NMUT = {2, 3, 4}
LABELS = C.CACHE_DIR / "epistasis_labels.json"
OUT = C.CACHE_DIR / "epistasis_cv_bb_folds.json"
# Backbone lineage whose per-fold held-out sets define these folds. `{f}` = backbone fold index.
# Must be the SAME lineage analysis/ensemble_oof.MODELS["default_nu15"] points at, so it follows the
# generation. Only the held-out cid LIST is read from these runs (see backbone_heldout), and that is
# a property of the agseq40 SPLIT, not of the graphs -- verified 2026-08-28: the base and ctx6
# lineages print byte-identical "held-out TEST" lines for all 5 folds. Reading it from the live
# generation anyway, because the base generation's runs/agseq40/ has been deleted.
if C.GRAPH_NS != "_ctx6":
    raise SystemExit(
        "build_epistasis_cv_folds: MLGRAPH_NS must be '_ctx6'. The base generation's backbone runs "
        "(runs/agseq40/) were deleted 2026-08-28, so the no-context branch can only produce a "
        "FileNotFoundError -- exiting here says why instead.")
# Derived from C.RUNS_GEN so it follows BOTH namespace axes: MLGRAPH_NS picks the graph
# generation and MLRUN_NS picks the results generation (_nogipr = the anti-GIPR-free retrain).
# Hardcoding "runs/ctx6/..." here is what made the first nogipr rebuild record the PREVIOUS
# generation's backbone lineage in the output JSON -- the fold assignment happened to come out
# identical, so nothing failed and nothing said so.
BACKBONE_RUN_GLOB = str(C.RUNS_GEN.relative_to(C.HERE)) + "/l2rwsr_default_nu15_cv_f{f}_*"
BACKBONE_NAME = "l2rwsr_default_nu15_cv"


def in_train(v) -> bool:
    return not (v["ab"] == ADALI_AB and v["n_mut"] not in ADALI_TRAIN_NMUT)


def backbone_run_dir(f: int) -> str:
    """Newest run directory of the backbone lineage for fold f."""
    hits = sorted(glob.glob(str(C.HERE / BACKBONE_RUN_GLOB.format(f=f))))
    if not hits:
        raise FileNotFoundError(
            f"no backbone run dir for fold {f}: {C.HERE / BACKBONE_RUN_GLOB.format(f=f)} "
            "(train the default single-mut model first)")
    return hits[-1]


def backbone_heldout() -> dict[int, list[str]]:
    """{backbone fold -> held-out TEST cids}, parsed from that fold's train.log."""
    out = {}
    for f in range(5):
        log = Path(backbone_run_dir(f)) / "train.log"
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
        raise RuntimeError(f"antibody cids not held out by any {BACKBONE_NAME} fold: {missing}")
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
            "backbone_glob": str(C.HERE / (BACKBONE_RUN_GLOB.format(f=bbf) + "/best.pt")),
            "test_cids": sorted(tc), "test_antigens": held_antigens,
            "n_test": len(test_vars), "n_test_binders": sum(v["binding"] for v in test_vars),
            "n_train": len(train_vars), "n_train_binders": sum(v["binding"] for v in train_vars),
            "train_nmut_min": min(nm), "train_nmut_max": max(nm),
            "skempi_train_exclude_pdbs": sorted(excl_pdbs),
            "n_skempi_complexes_train": n_skempi_train,
        })

    out = {"k": len(present), "mode": "backbone_aligned",
           "group_unit": f"{BACKBONE_NAME} backbone held-out folds (matching leak-free backbone per fold)",
           "backbone_run_glob": BACKBONE_RUN_GLOB,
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
              f"{BACKBONE_NAME+'_f'+str(fo['backbone_fold']):>22}"
              f"{fo['n_test']:>7}{fo['n_train']:>8}{fo['n_skempi_complexes_train']:>10}")
        if fo["skempi_train_exclude_pdbs"]:
            print(f"       skempi-excluded PDBs: {fo['skempi_train_exclude_pdbs']}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
