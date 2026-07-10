# DMS single-point ΔΔG benchmark: `esm_reg` vs SOTA

Benchmarks the in-house best model (`esm_reg`) against published SOTA ΔΔG / inverse-folding
/ affinity models on **all DMS single-point mutations** (22 antibody–antigen complexes,
11,868 mapped mutations from `cache/dms_labels.json`; 10,780 with a finite measured ΔΔG).

Ground truth: `exp_ddg = −RT·ln(relative_affinity)`, RT=0.593 (`bench/lib/rows.py`, reusing
`foldx_vs_dms.dms_mutation_value`). **Higher = more destabilizing / weaker binding**; every
model column is sign-aligned to this. Correlation is on `exp_status=="measured"` rows;
`non_binding` (no finite ΔΔG) is scored separately by an "is-destabilizing" AUROC.

## Models

| model | type | ΔΔG signal | env | leak handling |
|---|---|---|---|---|
| **esm_reg** (ours) | supervised (FoldX+DMS) | reg head output | pixi | leak-free by 5-fold antigen-cluster **OOF** |
| FoldX | unsupervised (physics) | precomputed saturation ΔΔG | — | n/a |
| ProteinMPNN | unsupervised (inverse folding) | `logP(wt)−logP(mt)` (conditional) | ligandmpnn_env | n/a |
| RDE-linear | unsupervised (rotamer density) | entropy + linear params | RDE | n/a |
| RDE-network | supervised (SKEMPI) | native ΔΔG | RDE | per-cid leak-free fold (seed 2022) or flag |
| BA-cycle | unsupervised (ProteinMPNN cycle) | thermodynamic cycle | BA-DDG | n/a |
| BA-ddG | supervised (SKEMPI) | native ΔΔG | BA-DDG | per-cid leak-free fold (seed 3745754758) or flag |
| Prompt-DDG | supervised (SKEMPI) | native ΔΔG | Prompt-DDG | per-cid leak-free fold (seed 3745754758) or flag |
| CATH-ddG | supervised (SKEMPI, ProteinMPNN-based + ESM2 + FoldX) | native ΔΔG | CATH-ddG | CATH-split **ensemble** (3 models) → per-cid leak flag (see below) |
| USP-ddG | supervised (SKEMPI, inverse-folding + FoldX + geometric MoE) | native ΔΔG | USP-ddG | CATH-split **ensemble** (5 models) → per-cid leak flag (see below) |
| ~~AbRank (WALLE-Affinity)~~ | — | — | — | **EXCLUDED: no public affinity checkpoint released (training code only)** |

## Leakage control (supervised SKEMPI models)

`bench/build_leak_matrix.py`: cluster DMS antigen chains ∪ all SKEMPI complex chains at 40%
seq-id (mmseqs easy-cluster, `-c 0.8`). Each SKEMPI 3-fold model `f` is trained on the other
two folds, so it is leak-free for a DMS target only if every ≥40%-matching SKEMPI complex
falls in fold `f`'s held-out chunk. We reproduce each repo's exact fold split (RDE seed 2022;
BA-DDG/Prompt-DDG seed 3745754758) and, per DMS complex, predict with the leak-free fold(s)
when one exists; otherwise predict with all folds and set `leak=True`.

Result: 8/22 DMS antigens overlap SKEMPI at 40% (HER2, EGFR, VEGF, SARS-RBD); the rest are
leak-free. Per-model leak flags + chosen folds are in `bench/leakage/leak_matrix.json`.

**CATH-ddG / USP-ddG (ak422) leak handling differs.** These are NOT per-fold CV models: each is
an ENSEMBLE (CATH-ddG 3 members, USP-ddG 5 "sampler" members) trained on ONE fixed SKEMPI split
defined by CATH homologous-superfamily membership (`cath_fold` column, `num_cvfolds=1`; both repos
use the identical split — 340 common complexes, 0 disagreements). There is no held-out fold to
pick, so leak-awareness is BINARY per antibody: a DMS complex is leak-flagged iff any of its
≥40%-antigen-identical SKEMPI complexes is in the CATH **training** set (`cath_fold=='train'`);
complexes in the held-out CATH test set (val) or unassigned do not leak. Every antibody is scored
with the FULL ensemble; the 8 SKEMPI-overlapping antibodies carry `leak=True` (all their matches
fall in CATH-train), so `leakfree_rho` in the summary uses only the 14 clean antibodies.
`bench/leakage/augment_cath_usp.py` writes the `cath_ddg`/`usp_ddg` entries into `leak_matrix.json`.

## Layout

```
bench/
  lib/{rows,mut_spec,chains,build_extra_pdb}.py   # row universe, structure helpers
  predict_<model>.py                              # one driver per model -> per_model/<model>.csv
  build_leak_matrix.py                            # mmseqs 40% leak matrix
  assemble.py    -> predictions.csv               # master long table (one row per mutation)
  summarize.py   -> summary/{metrics.csv,metrics.md,per_target_spearman_violin.png}
  per_model/<model>.csv  leakage/  weights/  repos/  inputs/
```

## Reproduce

```bash
# each via srun on a compute node; envs per the table above
python -m bench.predict_esm_reg          # pixi (GPU)
python -m bench.predict_foldx            # pixi (CPU)
python -m bench.predict_proteinmpnn      # ligandmpnn_env (GPU)
python -m bench.build_leak_matrix        # pixi (CPU, mmseqs)
python -m bench.predict_rde   --mode rdenet|rdelinear   # RDE env (GPU)
python -m bench.predict_ba    --mode ba_ddg|ba_cycle    # BA-DDG env (GPU)
python -m bench.predict_prompt_ddg                      # Prompt-DDG env (GPU)
# CATH-ddG / USP-ddG (ak422): 2-stage. Stage 1 = shared, model-independent FoldX mutant cache
# (RepairPDB->BuildModel->Optimize->AnalyseComplex per mutation, ~12 s/mut); Stage 2 = GPU inference
# reading the cache with ESM2-650M + the released CATH-split ensemble (3 / 5 members).
sbatch --array=0-21 bench/sbatch_foldx_cache.sh repair   # per-cid RepairPDB (once)
sbatch --array=0-39 bench/sbatch_foldx_cache.sh mut      # per-mutation FoldX (afterok:repair)
sbatch --array=0-7  bench/sbatch_predict.sh cath         # CATH-ddG env (GPU), _shards/cath_ddg.*.csv
sbatch --array=0-7  bench/sbatch_predict.sh usp          # USP-ddG env (GPU),  _shards/usp_ddg.*.csv
python -m bench.merge_pred_shards cath_ddg usp_ddg       # -> per_model/{cath,usp}_ddg.csv
python -m bench.assemble && python -m bench.summarize   # pixi (CPU)
python -m bench.enrichment --ef --thresh 0              # stabilizer enrichment vs filter ratio
python -m bench.memorization                            # position-blindness (eta2) + spread-fidelity
```

`enrichment.py`: pooled over the whole DMS set, rank by predicted ddG, keep top r% and report the
fraction (or enrichment factor) of retained mutations with exp_ddg < thresh. `memorization.py`:
how position-blind each model is — `eta2` = prediction variance explained by substitution identity
(wt→mut) alone (higher = more lookup-table-like; truth=0.128), and `spread-r` = Pearson r of each
substitution's within-group positional std vs truth (higher = captures real position effects).

Structure inputs: FoldX-cleaned complex PDBs (`config.complex_pdb_path`); the 3 locally-built
complexes (6oge_BC_A, 6oge_DE_A, 5tru_HL_C) are written to `bench/inputs/<cid>.pdb` in
label_seq numbering by `bench/lib/build_extra_pdb.py`. All external models address a mutation
by `(chain, label_seq, wt, mt)` and use antigen=receptor / antibody=ligand chains from the
complex JSON.
