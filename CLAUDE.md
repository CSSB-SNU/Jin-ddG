# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

EGNN that predicts, **per antibody residue and per target amino acid**, the 3-class
effect of a point mutation on antibody–antigen binding. Trained on FoldX
saturation ΔΔG over SAbDab complexes (`/home/psh/FoldX`); validated/evaluated on
real **DMS** point mutations. Classes are ordinal: `ΔΔG < −0.85` stabilizing(0),
`[−0.85, 0.85)` neutral(1), `≥ 0.85` destabilizing(2). DMS ΔΔG = `−RT·ln(relative_affinity)`, `RT=0.593`.

**CURRENT DEFAULT model (STANDING, user 2026-07-09) = `l2rwsr_l3`: nu15 distogram + no-ESM + IF(b+u) +
L2RW meta + λ=3 stab-tail ranking aux.** A **nu15 15-bin distogram head** (5 stab + 10 destab bins,
ΔΔG=0 hard edge; `data.label_mode=distribution`, `data.bin_scheme=nu15`, `model.n_classes=15`,
`train.loss=distribution_ce`, range [−4,8]) with **no ESM2** and the **ProteinMPNN IF logit, BOTH bound
& unbound**, trained with **L2RW meta-learning** (`train.use_metalearn=true`, `train.meta_method=l2rw`,
`train.meta_val_source=dms`) PLUS a **λ=3 stab-tail ranking aux loss** (`egnn.losses.masked_stab_rank_loss`;
`train.stab_rank_weight=3`, `stab_rank_thresh=-0.5`, `stab_rank_margin=0.1`, `stab_rank_neg_cap=20`).
Warm-started from the general-protein+SAbDab FoldX nu15 pretrain (`runs/gpnu15_ce_20260708_141527/ep1.pt`),
then trained on **SAbDab FoldX** (`data.label_source=foldx`). Settings: `model.use_esm=false`,
`model.use_if=true`, `model.if_unbound=true`; base config `configs/phase2_foldx_ml.yaml`, launched by
`scripts/sbatch_l2rwsr.sh` (λ=3 = array idx 10–14). Needs `cache/if_logits` (`build_if_logits.py`, both
bound & unbound). **Weights:** leak-free 5-fold OOF → `runs/l2rwsr_l3_cv_f{0..4}_20260708_*/`; OOF eval
uses ONE fixed epoch for all folds (`figures/l2rwsr_l3_oof/oof_report.json`: **`e_spearman=ep5`** for
bulk, **`e_ef=ep7`** for EF). **Why:** goal = raise bulk Spearman WITHOUT suppressing strong-stab
enrichment. Plain L2RW lifts bulk but kills EF; the λ=3 stab-rank aux (L2RW applies it to the real loss
AFTER reweighting) preserves/raises EF. vs no-ML baseline: bulk avg-ρ significantly up (paired Wilcoxon
p=2.4e-6), EF not hurt (McNemar ns). Evaluated in `figures/stabrank/` (ef_curves_l2rw_byEF,
spearman_violin, paired vs FT+sr, vs no-ML); judge bulk by AVERAGE per-antibody Spearman.

**MULTIPLE-mutation head DEFAULT (STANDING, user 2026-07-22) = distributional-ε PairformerEpi ENSEMBLE
(ε head trained on EACH ensemble backbone) + ENSEMBLE backbone** (`train_pairformer_epi.py --epi-output
distogram`; eval `analysis/multi_epi_ens_ef.py`). The ε is a RESIDUAL DISTOGRAM (not scalar): `--epi-output
distogram` trains a per-variant residual distribution (CE on binned `exp−Σŝ`, magnitude-reweighted, UNIFORM
15-bin over [−6,6]). **ε IS NOW ENSEMBLED (user 2026-07-22): a separate ε head is trained on EACH of the 4
nu15 ensemble backbones** (`default_nu15`,`d128/256/384_L12`); prediction = conv(4-member ENSEMBLE single
distograms) ⊛ (MEAN of the 4 members' residual-ε distograms) — i.e. both the singles AND the ε heads are
ensembled. Head ckpts: default_nu15 ε = `runs/pfepiDIST_f{0-3}_*/ep2.pt`; the 3 new = `runs/pfepiDIST_{d128L12,
d256L12,d384L12}_f{0-3}_*/ep1.pt` (backbone = each member's fold-f ckpt at its single-ρ epoch; trained by
`scripts/sbatch_pfepiDIST_ens.sh`). TWO usable scores: (1) **bulk/expectation = composed mean `E[ΔΔG]`** —
the ε-ensemble was chosen FOR THIS (user prioritizes bulk); (2) **stabilizer ENRICHMENT = composed tail-mass
`P[ΔΔG(M)<T]`**, gated to n≥3. Leak-free antigen-cluster 4-fold (5-fold single OOF f↔4-fold ε f aligned).
**WHY ep1 ε-ensemble = new default (vs the prior single-default-ε head):** BULK Spearman up at every epoch
(MULTI ep1 pooled **0.412** vs 0.387, avg-per-ab **0.322** vs 0.269) + moderate-tail EF T<−0.5 pooled 1.238
vs 1.211. **TRADE-OFF (honest):** the SHARP stab tail EF T<−1 pooled DROPS (1.117 vs the single-ε 1.445) —
so for MAXIMUM sharp-stabilizer enrichment the single-default-ε head (prior default, `multi_dist_ens_ef.py`)
is still better; the ε-ensemble default trades that for bulk. **POOLED cross-antibody variant** = `pfepiADA`
(rank-only augDB) further lifts POOLED sharp-tail EF at avg/bulk cost. See memory `epi-head-ensemble-result`
+ `within-ab-epistasis-extrapolation-result` (prior single-ε default, failed ε-loss tweaks, augDB notes).
**9-fold leave-one-antibody-out re-validation (user 2026-07-24):** k=4 gives only 4 held-out points, so the
same ε-ensemble was retrained LOO (each of the 9 antibodies its own held-out fold, backbone = the single
5-fold OOF ckpt that held THAT antigen out). Folds `data_prep/build_epistasis_cv_folds_k9.py` →
`cache/epistasis_cv_bb_folds_k9.json`; heads `scripts/sbatch_pfepiDIST_ens_k9.sh` (4 members × 9 folds);
shared-e* selection + ckpt prune `scripts/sbatch_pfepiDIST9_oof.sh` → `analysis/oof_pairformer_epi.py`
→ `figures/pfepi_oof/oof_k9[_{member}].json`. Eval:
`analysis/multi_epi_ens_ef.py --eps-prefix pfepiDIST9 --folds cache/epistasis_cv_bb_folds_k9.json
--oof-tag k9 --mode shared`. LOO CONFIRMS the default (shared ep1: bulk pooled **0.420** / avg-per-ab
**0.319**) and the sharp tail comes back UP (EF T<−1 pooled **1.235** vs 1.117 at k=4).

**PRIOR multi-mut head (SUPERSEDED 2026-07-21 by the distributional-ε head above) = scalar-ε `PairformerEpi`
(`egnn/pairformer_epi.py`):** pairwise-epistasis RESIDUAL on the FROZEN single default above. For a variant M={(i,a_i)},
`ΔΔG(M) = Σ_i s(i,a_i) + Σ_{i<j} g(d_ij)·ε(i,a_i;j,a_j)`: `s` = frozen `l2rwsr_l3` single conditional
mean (nu15); `ε` = team-gm Pairformer pair-rep `z_ij` → **scalar** head `MLP([z_ij, e(WT_i),e(a),e(WT_j),e(b)])`
(NOT a distogram — avoids central-bin collapse), symmetrised, × a learned **soft Cβ-distance gate** `g(d)`
(sigmoid soft-cutoff, τ≈10Å; strong-decay init → capacity on contacting pairs). Pairformer single track =
[EGNN embedding ‖ WT 1hot ‖ side 1hot], pair init = relpos + N/CA/C RBF, single→pair OuterProduct +
pair→single AttnPairBias per block; the full `[L,L,400]` is NEVER materialised (only queried pairs).
Trained PER-COMPLEX (EGNN+Pairformer forward ONCE/complex), DMS-supervised on ALL `|M|≥2` (double n=2 +
n≥3) with magnitude-reweighted Huber; leak-free antigen-cluster **4-fold** (`cache/epistasis_cv_bb_folds.json`),
frozen backbone fold-matched `ckpt/l2rwsr_l3_cv_f{f}_*/ep5.pt` (VERIFIED same group_kfold split as the
epistasis folds). `train_pairformer_epi.py` / `eval_pairformer_epi.py` / `analysis/oof_pairformer_epi.py`
(shared + per-fold best epoch); `analysis/epi_order_decomposition.py` = model-free ceiling. Ported
`egnn/_teamgm_import.py`+`egnn/pairformer_epistasis.py` from branch `epistasis-pairformer`; added pixi deps
einops/pydantic/jaxtyping/beartype/wandb. **Result (leak-free OOF, avg per-ab Spearman):** double TIES
additive Σs (~0.42, ns); n≥3 multi 0.302 vs 0.280 (shared e*, ns) / 0.334 vs 0.280 (per-fold), big per-antibody
wins where additive is blind (ABC101 0.02→0.24, ABC108 0.05→0.20). GOTCHA: never zero-init the ε-head last
layer (sole ε path → blocks all upstream gradient; use `eps_init_scale=0.1`). SUPERSEDES the OPM
`DoubleMutModel` (`egnn/double_mut.py`) and the set-head (`train_multiset.py`) as the default
multi-mutation predictor. Figures in `figures/pfepi_oof/`; see memory `pairformer-epi-residual-result`.

**Prior default (SUPERSEDED 2026-07-09) = `fbpp_ifbu_noesm`: no-ESM + IF(bound+unbound), 4-mixed, no-meta.**
Distogram head with no ESM2 and IF(b+u), trained single-stage on the 4-mixed pseudo-label set
(`data.label_source=foldx+baddg+promptddg+p1pred`, `train.use_metalearn=false`; `scripts/sbatch_fbpp_ifbu_noesm.sh`,
run dirs `runs/fbpp_ifbu_noesm_cv_f{0..4}_*/ep24.pt`). It beat the older ESM+IF-bound default on every
leak-free OOF metric (pooled ρ 0.5449→0.5474, avg ρ 0.5168→0.5299, EF@5%<−1 3.66→4.56, 14/22 wins);
now superseded by `l2rwsr_l3`. `attach_if` + eval auto-detect IF via `hasattr(model,'if_proj')`; with
`use_esm=false` the model has no `esm_proj` and ignores any attached `esm_feat`.

**`esm_reg` is the regression lineage** (its config file `configs/default.yaml` was pruned; reproduce
with `--set data.label_mode=reg --set train.loss=huber --set model.n_classes=1`), NOT the
current best model: the head predicts **continuous ΔΔG** (regression, Huber loss, `n_classes=1`)
instead of the 3 ordinal classes, with **ESM2 node features** (`use_esm`) and **L2RW meta-learning**
(`use_metalearn`, Ren et al. 2018, DMS-guided reweighting). Evaluated leak-free on a **DMS
antigen-cluster held-out 5-fold CV** (`cv_folds=5`, `group_kfold_by_cluster` — an antigen never spans
train-meta and held-out; OOF scoring = each antibody by the fold that held its antigen cluster out).
This beat every classification variant and the no-meta-learning baselines on DMS held-out (and beats
BA-DDG: pooled Spearman +0.57 vs +0.34), and was the default before the no-ESM+IF(b+u) ablation won.
The 3-class/ordinal lineage above is the older baseline (`mutation_mode=ala` = the original
alanine-only v3). `label_mode` ∈ {`ord3`,`ord3dms`,`reg`,`distribution`} selects the target encoding
(`distribution` = the current default; the `bin0` binary mode was removed 2026-08-04).

## Cluster topology (READ FIRST — non-obvious)

There are **two separate machines with separate `/home`** (not NFS-shared):

- **`cssb-master2`** — the login node Claude Code runs on (`hostname` confirms).
  Has the git repo + source, partition `h100`. Does **not** have the FoldX data,
  the built caches, or the training runs.
- **`cssb-master`** — reached via `ssh -i ~/.ssh/id_rsa cssb-master`. Has
  `/home/psh/FoldX` (all data), the built `cache/`, all `runs/`+checkpoints, and
  the **A6000** GPUs (partition `gpu`). **This is where training/eval must run.**

So checkpoints, `cache/`, and `runs/` referenced in conversation live on
**cssb-master**, not on the local node. Copy results back with `scp` (one file per
invocation — multi-file remote specs trip an OpenSSH protocol error).

## Running commands (the guard + how to wrap)

A PreToolUse hook (`~/.claude/hooks/login-node-guard.py`) **denies** any Bash
command containing a heavy-work token (`python`, `pixi run`, `pytest`, `make`/`gcc`/`nvcc`,
`pip install`) **unless** the command also contains a scheduler word
(`srun`/`sbatch`/`salloc`/`qlogin`/`qsub`) preceded by a boundary char
`(^|[\s;&|`(])`.

**Gotcha:** a single quote `'` is NOT a boundary char. So
`ssh cssb-master 'srun … python …'` is **blocked** (`srun` sits right after `'`).
Fix: put a **leading space inside the quote** so `srun` is space-preceded:

```bash
# canonical pattern — note the SPACE right after the opening quote
ssh -i ~/.ssh/id_rsa cssb-master ' srun -p gpu --gres=gpu:A6000:1 -c 8 --mem=32G -t 300 \
  pixi run --manifest-path /home/psh/MetaLearning/pixi.toml \
  python -u /home/psh/MetaLearning/train.py --config configs/phase2_foldx_ml.yaml --run-name myrun \
  > /home/psh/MetaLearning/runs/myrun.log 2>&1'
```

- Always pass `--manifest-path /home/psh/MetaLearning/pixi.toml` and **absolute
  paths** — the ssh/srun shell does not `cd` and does not persist `cd`.
- Diagnosing the model (any forward pass) should run on a **GPU** node
  (`--gres=gpu:A6000:1`), per standing user preference — not on CPU.
- `| tail` buffers until the job ends; use `python -u … > log 2>&1` and grep the log
  for live monitoring.

## Environment (pixi)

Install once on a login node (no GPU there, so force CUDA wheels), then everything
runs through SLURM:

```bash
export PATH=/home/psh/.pixi/bin:$PATH
CONDA_OVERRIDE_CUDA=12.0 pixi install --manifest-path /home/psh/MetaLearning/pixi.toml
```

Deps are pinned in `pixi.toml` + `pixi.lock` (committed); `.pixi/` (9.9G) is gitignored.

## Config system

YAML + dataclasses (`config.py`) + CLI overrides. **Nothing is hardcoded in
`train.py`** — model size, loss, alpha, epochs, etc. all come from config.

- **`configs/phase2_foldx_ml.yaml` is the ONLY shipped config file** (base for the current default
  `l2rwsr_l3`; the per-arm `--set` overrides live in `scripts/sbatch_l2rwsr.sh`). The older
  `configs/{default,v3_ala,all}.yaml` were pruned — `train.py` with no `--config` therefore falls
  back to the bare dataclass defaults (`ala` + `ord3` + `emd`), which no experiment uses: always
  pass `--config`.
- `--set section.key=value` overrides, type-coerced, e.g.
  `--set train.cv_fold=2 --set train.epochs=200 --set data.label_mode=reg`.
- Enums are validated (`config._ENUMS`); unknown YAML keys raise.
- Config sections: `data`, `model`, `train`, `eval`, `wandb`. **Removed 2026-08-04** (unused/
  unreachable options deleted): the whole `dg` section (AbRank dG-head fine-tune; its trainer was
  already pruned, `DGNet`/`AbRankPairDataset`/`collate_pairs`/`ABRANK_*` deleted with it), the whole
  `dpo` section (DPO trainer never existed in this tree), `model.use_ab_plm`/`ab_plm_model`/
  `ab_plm_dim` (ab-PLM node caches + builder gone), `data.test_source` (only `dms` remained; the SBE
  held-out path and `SBE_*` caches are gone), and `data.label_mode=bin0` (its `graphs_bin` cache +
  `--binary`/SBE label builders are gone). `build_model` raises a clear error if an OLD checkpoint
  still carries `use_ab_plm`. Note `model.use_dg_head` + `train.dg_*` (the JOINT graph-level dG head
  inside `train.py`) are still live — only the separate `dg:` fine-tune section went away.

## Data pipeline (order matters)

Inputs come from `/home/psh/FoldX` by absolute path (see `config.py` roots).
Outputs land in `cache/` (all gitignored, regenerable). Run in this order; rerun
the whole chain after FoldX data changes:

```bash
python -m data_prep.prepare_graphs --procs 16 [--force] [--sat|--no-sat]
python -m data_prep.build_dms_eval_graphs
python -m data_prep.dms_mapping --verbose
python -m data_prep.splits
# continuous-ΔΔG targets (needed by reg + distribution label modes = every current model)
python data_prep/build_binary_labels.py --reg    # cache/graphs_reg  (--reg is its ONLY mode now)
python -m data_prep.dms_mapping --reg            # cache/dms_labels_reg.json
python data_prep/build_if_logits.py              # cache/if_logits (bound + unbound; default model)
# then train: see scripts/sbatch_l2rwsr.sh for the full default-arm --set list
```

The ESM2 caches (`cache/esm2`, `cache/esm_graphs`, `cache/esm_dms_graphs`) still exist on disk but
their builders (`build_esm2_embeddings.py` / `build_esm_node_feats.py`) were pruned — the current
default is `use_esm=false`, so only re-derive them if you resurrect an ESM arm.

- `prepare_graphs`: FoldX ΔΔG → `cache/graphs/<cid>.pt` with `y[N,20]`, `mask[N,20]`.
  Uses `ddg_saturation.tsv` (all 20 AA) when present (`--sat` auto-detected), else
  falls back to alanine-only `ddg_results.tsv` filling column 0.
- `build_dms_eval_graphs`: expanded eval graphs = interface nodes **∪ every
  DMS-scanned CDR residue** (so eval isn't limited to interface) → `cache/dms_graphs/`.
- `dms_mapping`: aligns DMS VH/VL → structure → graph node; writes per-mutation
  labels → `cache/dms_labels.json`.
- `splits`: **no holdout (user decision)** — ALL FoldX-labelled graphs → `train`;
  ALL DMS complexes → `val == test`. The 19 SAbDab DMS structures appear in BOTH
  train (supervised by FoldX) and eval (scored on DMS); only the 3 label-less
  locally-built override complexes are kept out of train.

`label_version: 2` on every cached graph makes a stale (old `[N,3]`) cache fail
loud rather than silently mis-train.

## Architecture & invariants (don't regress these)

- **Mutation axis is fixed `AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"`** (A = column 0).
  The head always emits `[N, 20, 3]` (`egnn/model.py`). The WT self-column is always
  masked (no WT→WT mutation). `mutation_mode` is a **consumption-time switch**, not a
  model change: `dataset.mode_mask(mask, mode)` keeps only column 0 for `ala`, all
  measured non-WT columns for `all`. So `ala` and `all` share one checkpoint shape.
- **EGNN coordinate update uses `(dist2 + 1).sqrt()`, NOT `sqrt(dist2)`**
  (`egnn/model.py`). `sqrt(dist2)` has an infinite gradient at `dist2==0` (coincident
  nodes) → NaN grads. This was a real, hard-won fix — do not "simplify" it back.
- **Pure-PyTorch EGNN** (no torch_geometric): aggregation is `Tensor.index_add_`, so
  a flat concatenated batch with offset edge indices works directly (`dataset.collate`).
- **Losses** (`egnn/losses.py`): `masked_emd_loss` (ordinal squared-EMD, the default —
  penalises by class-order distance, so destab→stab costs ~2 vs destab→neutral ~1)
  and `masked_focal_loss` (order-blind baseline). Both `_flatten` `[N,20,3]→[N*20,3]`
  and only score `mask==1` entries. Class imbalance via `inverse_freq_alpha(counts,
  …, power=alpha_power)` — `power=1` full inverse-freq, `0.5` (sqrt) milder.
- **Fail fast on non-finite loss** — `train.py` raises (never silently skips), per
  user instruction.
- Best checkpoint chosen by **DMS-val** `select_metric` (default `macro_f1`); each run
  writes `runs/<name>_<ts>/{config.json,train.log,best.pt,history.json}`; wandb optional.

## DMS mapping subtleties

- `config.DMS_PDB` maps antibody→PDB; `resolve_cid` globs the FoldX cache.
  `config.DMS_CID_OVERRIDE` handles 3 antibodies whose structures are built locally
  (`build_complex.py`): `6oge_DE_A`=Trastuzumab, `6oge_BC_A`=Pertuzumab (6oge holds
  both Fabs; chain A = HER2), `5tru_HL_C`=Ipilimumab. These have DMS labels but **no
  FoldX labels** (eval-only).
- `data_prep/dms_mapping.cdr_offsets()` does **per-CDR Kabat/IMGT numbering-offset
  detection** to correct DMS position→structure mapping; verified by identity
  (graph node aatype == DMS wild-type). Keep it — removing it remaps residues wrong.
- `config.EXCLUDE_CIDS` = 4 scFv complexes with a FoldX builder bug (duplicate chain →
  coincident nodes / `dist2==0`); excluded from training.

## Evaluation / analysis scripts

All take `--ckpt … --config … [--set …]` and respect `mutation_mode`:

- `eval_dms.py` — residue-wise 3-class metrics (acc, ordinal-MAE, macro-F1, per-class,
  confusion, AUROC destab/stab) + per-target-AA breakdown; used inline for early stopping.
- `eval_correlation.py` — model score `P[destab]−P[stab]` (at the mutation's AA column)
  vs DMS ΔΔG; pooled + per-antibody Spearman/Pearson; `--plot` / `--plot-total` write
  scatter figures.
- `analyze_results.py` — per-antibody table (Spearman/Pearson, AUROC/AUPRC stab,
  EF@25/50, recall@K, acc/ordMAE/macroF1).
- `foldx_vs_dms.py` — FoldX ΔΔG vs DMS ΔΔG per antibody (validates the training signal
  itself; no model).
