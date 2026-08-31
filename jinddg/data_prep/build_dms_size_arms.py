#!/usr/bin/env python3
"""Build the arm manifest for the EXPERIMENTAL-DMS data-size ablation.

QUESTION the arms answer: how many antigen clusters of real DMS does a recipe need? Each arm names
the antigen clusters a run is ALLOWED to use as experimental data (train.dms_keep_clusters). The SAME
arm is consumed by both recipes -- L2RW meta (the clusters are the reweighting probe) and plain
supervised finetuning (the clusters ARE the training set) -- so the two curves are paired arm-for-arm
and their horizontal gap is the data-efficiency difference.

Per fold f: N_f = the antigen clusters NOT held out by that fold. For each seed, clusters are removed
one at a time in a random order, giving the NESTED chain k = N_f-1, N_f-2, ..., K_MIN. Nesting matters
twice: (a) it is the "drop one more each time" design, and (b) the k -> k-1 change in OOF performance
is then attributable to the single cluster removed at that step, which yields a per-cluster marginal
contribution ranking for free.

  MLGRAPH_NS is pinned to _ctx6 inside this script (never inherited) -- the DMS graph cache glob is
  the only generation-dependent input, and reading the wrong one would shift the fold assignment.

  srun -p cpu -c 2 --mem=8G -t 10 \
    pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
    python -u /home/psh/MetaLearning/data_prep/build_dms_size_arms.py
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from collections import defaultdict

os.environ["MLGRAPH_NS"] = "_ctx6"          # pinned: see docstring

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (jinddg/<pkg>/x.py)
import numpy as np
from jinddg import config as C
from jinddg.train.train_model_single_mut import group_kfold_by_cluster     # REUSED, never reimplemented: the fold map must be the
                                             # byte-identical function -m jinddg.train.train_model_single_mut itself calls

K_MIN = 4                                    # smallest kept-cluster count (user 2026-08-26)
SEEDS = (0, 1, 2, 3, 4)


def fold_map(cids: list[str], dac: dict[str, str], k: int) -> dict[str, int]:
    """train.py's own recipe for cid -> fold: unknown cids fall back to a singleton `local:` cluster."""
    return group_kfold_by_cluster({c: dac.get(c, f"local:{c}") for c in cids}, k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--k-min", type=int, default=K_MIN)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out", default=None, help="default cache/dms_size_arms.json (+ .tsv)")
    a = ap.parse_args()

    dac = json.loads(C.DMS_ANTIGEN_CLUSTER_JSON.read_text())

    # ---- universe: the two code paths in -m jinddg.train.train_model_single_mut must agree, or an arm built here would name
    # clusters that the run assigns to a different fold. meta side = split["val"] with labels;
    # finetune side = the DMS continuous-ΔΔG graph cache glob.
    labs = json.loads(C.REG_DMS_LABELS_JSON.read_text())
    labs = labs["labels"] if isinstance(labs, dict) else labs
    n_lab: dict[str, int] = defaultdict(int)
    for x in labs:
        if x.get("ddg") is not None:
            n_lab[x["cid"]] += 1
    split = json.loads(C.SPLIT_JSON.read_text())
    meta_universe = sorted(c for c in split.get("val", []) if n_lab.get(c))
    # C.dms_reg_cids(), not the raw cache glob: the graph of an EXCLUDED antibody is still on disk
    # (the exclusion is a data decision, not a cache rebuild), so the glob would put anti-GIPR in the
    # finetune universe while split["val"] keeps it out of the meta one -- the mismatch guard below
    # would fire, correctly, but the fix belongs here.
    ft_universe = C.dms_reg_cids()
    fm_meta = fold_map(meta_universe, dac, a.cv_folds)
    fm_ft = fold_map(ft_universe, dac, a.cv_folds)
    if set(meta_universe) != set(ft_universe):
        raise SystemExit(f"[FATAL] universe mismatch: meta {len(meta_universe)} vs finetune "
                         f"{len(ft_universe)}; symmetric diff "
                         f"{sorted(set(meta_universe) ^ set(ft_universe))}")
    if any(fm_meta[c] != fm_ft[c] for c in meta_universe):
        raise SystemExit("[FATAL] the meta-side and finetune-side fold maps disagree -- an arm's "
                         "keep-list would mean different folds in the two recipes")
    universe, folds = meta_universe, fm_meta
    print(f"[arms] universe {len(universe)} DMS complexes, {len(set(dac.values()))} antigen clusters, "
          f"{a.cv_folds}-fold (sizes {[sum(1 for v in folds.values() if v == i) for i in range(a.cv_folds)]})")

    cl_of = {c: dac.get(c, f'local:{c}') for c in universe}
    all_clusters = sorted(set(cl_of.values()))

    arms: list[dict] = []
    seen: set[tuple] = set()                 # (fold, frozenset(keep)) -> dedup identical keep-sets
    fold_meta: dict[str, dict] = {}
    for f in range(a.cv_folds):
        holdout = sorted(c for c in universe if folds[c] == f)
        held_cl = sorted({cl_of[c] for c in holdout})
        avail = [cl for cl in all_clusters if cl not in set(held_cl)]
        n_f = len(avail)
        fold_meta[str(f)] = {"holdout_cids": holdout, "holdout_clusters": held_cl,
                             "avail_clusters": avail, "n_avail_clusters": n_f,
                             "n_avail_complexes": len(universe) - len(holdout)}
        print(f"[arms] fold {f}: holdout {len(holdout)} cids / {len(held_cl)} clusters "
              f"-> N_f={n_f} clusters, {len(universe)-len(holdout)} complexes")

        def emit(keep: list[str], k: int, seed, removed_order: list[str], removed_now):
            key = (f, frozenset(keep))
            if key in seen:
                return None
            seen.add(key)
            kc = sorted(c for c in universe if cl_of[c] in set(keep))
            if set(kc) & set(holdout):
                raise SystemExit(f"[FATAL] arm leaks held-out cids: {sorted(set(kc) & set(holdout))}")
            if len(keep) != k or k < a.k_min:
                raise SystemExit(f"[FATAL] arm size mismatch: len(keep)={len(keep)} k={k}")
            arm = {"arm_id": (f"kfull_f{f}" if seed is None else f"k{k}_s{seed}_f{f}"),
                   "fold": f, "k": k, "seed": seed,
                   "keep_clusters": sorted(keep), "keep_cids": kc,
                   "removed_order": removed_order, "removed_at_this_step": removed_now,
                   "n_clusters": k, "n_complexes": len(kc),
                   "n_labels": int(sum(n_lab[c] for c in kc))}
            arms.append(arm)
            return arm

        emit(avail, n_f, None, [], None)                       # k = N_f: seed-independent
        for s in a.seeds:
            order = list(np.random.default_rng(s * 1000 + f).permutation(np.asarray(avail)))
            order = [str(x) for x in order]                     # removal order for this seed
            for k in range(n_f - 1, a.k_min - 1, -1):
                n_drop = n_f - k
                keep = [cl for cl in avail if cl not in set(order[:n_drop])]
                emit(keep, k, s, order[:n_drop], order[n_drop - 1])

    # ---- nesting self-test: inside one (fold, seed), the k-arm's keep-set must CONTAIN the
    # (k-1)-arm's. A broken removal order would silently turn the curve into unrelated random subsets.
    by_fs: dict[tuple, dict[int, set]] = defaultdict(dict)
    for arm in arms:
        if arm["seed"] is not None:
            by_fs[(arm["fold"], arm["seed"])][arm["k"]] = set(arm["keep_clusters"])
    for (f, s), ks in by_fs.items():
        for k in sorted(ks):
            if k - 1 in ks and not ks[k] > ks[k - 1]:
                raise SystemExit(f"[FATAL] non-nested chain at fold {f} seed {s}, k={k}")

    # NAMESPACED: the arms name antigen clusters, and the cluster set differs between data revisions
    # (12 with anti-GIPR, 11 without). One shared filename would let a live array read the other
    # revision's keep-lists -- every task reads the TSV when it starts.
    out = C.CACHE_DIR / f"dms_size_arms{C.GEN_NS}.json" if a.out is None else Path(a.out)
    payload = {"graph_ns": C.GRAPH_NS, "cv_folds": a.cv_folds, "k_min": a.k_min,
               "seeds": list(a.seeds), "universe": universe, "cluster_of": cl_of,
               "n_labels_per_cid": {c: int(n_lab[c]) for c in universe},
               "folds": fold_meta, "arms": arms}
    out.write_text(json.dumps(payload, indent=1))

    tsv = out.with_suffix(".tsv")            # shell-friendly view for the sbatch array driver
    lines = ["idx\tarm_id\tfold\tk\tseed\tn_clusters\tn_complexes\tn_labels\tkeep_csv"]
    for i, arm in enumerate(arms):
        lines.append("\t".join([str(i), arm["arm_id"], str(arm["fold"]), str(arm["k"]),
                                "-" if arm["seed"] is None else str(arm["seed"]),
                                str(arm["n_clusters"]), str(arm["n_complexes"]),
                                str(arm["n_labels"]), ",".join(arm["keep_clusters"])]))
    tsv.write_text("\n".join(lines) + "\n")

    per_k = defaultdict(int)
    for arm in arms:
        per_k[arm["k"]] += 1
    print(f"[arms] wrote {len(arms)} arms -> {out}  (+ {tsv})")
    print(f"[arms] arms per k: {dict(sorted(per_k.items()))}")
    print(f"[arms] label counts: min {min(x['n_labels'] for x in arms)} "
          f"max {max(x['n_labels'] for x in arms)}")


if __name__ == "__main__":
    main()
