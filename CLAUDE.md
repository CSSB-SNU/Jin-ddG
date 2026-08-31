# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

EGNN that predicts, **per antibody residue and per target amino acid**, the 3-class
effect of a point mutation on antibody–antigen binding. Trained on FoldX
saturation ΔΔG over SAbDab complexes (`/home/psh/FoldX`); validated/evaluated on
real **DMS** point mutations. Classes are ordinal: `ΔΔG < −0.85` stabilizing(0),
`[−0.85, 0.85)` neutral(1), `≥ 0.85` destabilizing(2). DMS ΔΔG = `−RT·ln(relative_affinity)`, `RT=0.593`.

## DEFAULT SPLIT + DEFAULT GENERATION — read this before anything else

**STANDING (user 2026-08-29): the default MODEL is the `ctx6_nogipr` generation —
`MLGRAPH_NS=_ctx6 MLRUN_NS=_nogipr`.** Two namespace axes, both required: `MLGRAPH_NS` picks the
GRAPHS (unchanged ctx6 caches) and `MLRUN_NS` picks the RESULTS revision (`runs/ctx6_nogipr/`,
`figures/agseq40_wcontext_nogipr/`, `bench/per_model_ctx6_nogipr/`). Retrained after three data
corrections: **ABC173 anti-GIPR dropped from single AND multi** (22→21 DMS antibodies, 9→8
epistasis antibodies), **multi capped at n_mut ≤ 9** (inclusive; `C.MULTI_MAX_NMUT`), and
**Pembrolizumab AbFlow de-novo designs excluded** (`Origin_Struct=sample_*`). Gate:
`analysis/verify_nogipr_multi_data.py` (25/25). Note the AbFlow exclusion is belt-and-braces —
all 208 AbFlow signatures are n_mut ≥ 10, so the cap alone would already remove them.

**SINGLE-mutation read-out = the 4-member ENSEMBLE mean at USER-FIXED epochs (user 2026-08-29).**
The epochs were chosen by hand off the epoch-tracking OOF curves, NOT by argmax, and live in
`figures/agseq40_wcontext_nogipr/size_sweep/<sweep>/oof_report.json` — ask
`config.member_epochs("e_spearman")`, never hardcode:

| member | epoch | avg per-ab ρ | pooled ρ | EF@10 <−0.5 / <−1 |
|---|---|---|---|---|
| `default_nu15` (d128×L4) | **5** | 0.5342 | 0.5515 | 2.15 / 2.33 |
| `d128L12` | **0** | 0.5487 | 0.5648 | 2.08 / 3.30 |
| `d256L12` | **0** | 0.5394 | 0.5485 | 1.70 / 2.20 |
| `d384L12` | **0** | 0.5510 | 0.5730 | 1.89 / 2.52 |
| **4-member ensemble (SHIPPED)** | — | **0.5617** | **0.5762** | **2.16 / 2.35** |

Ensemble Δ+0.0275 over `default_nu15` alone, paired Wilcoxon p=0.0014 over 21 antibodies
(`figures/agseq40_wcontext_nogipr/ensemble_oof/ensemble_report.json`). The retired ctx6 ensemble was
0.5674/0.5826 over 22 — the small drop is anti-GIPR leaving, not a regression.

**MULTI-mutation read-out = the ε head at e\* = 1** (`runs/ctx6_nogipr/pfepiDIST_default_nu15_f{0-4}_*/ep1.pt`),
selected over all 120 epochs by the standing criterion — highest **avg per-antibody Spearman**
(double+multi combined), leak-free 5-fold OOF, ONE shared epoch for all folds
(`figures/agseq40_wcontext_nogipr/pfepi_oof/oof_k5.json`). Combined **0.3180 vs additive 0.3010**
(Δ+0.0170, Wilcoxon p=0.46, n_ab=8); doubles 0.4134 vs 0.4073 (a tie, as in every generation);
n≥3 avg 0.2341 vs 0.2264, pooled 0.3250 vs 0.2722. Per-antibody the ε wins where additive is blind
(Adalimumab 0.120→0.225, Ipilimumab 0.172→0.235, Avelumab 0.203→0.257) and loses on Bamlanivimab
(0.549→0.496) and Trastuzumab (0.351→0.316). Still **the default member ONLY** end to end — the
singles it composes and the ε it composes them with are both `default_nu15`; the 4-member mean is
the SINGLE-mutation read-out only. **SKEMPI is not used anywhere in this path** — verified: all four
gates (`skempi_cv`, `use_skempi`, `use_skempi_aug`, `skempi_aug_only`) are off in every fold's
`config.json`, the trainer's own accounting prints `0 SKEMPI + 0 SKEMPI-AUG + 0 DDGSRC`, and the
frozen backbone is `label_source=foldx` with a DMS meta-val.

**STILL PENDING in this generation** (do not quote retired numbers for these): every benchmark in
`bench_v2/`, the multi-mutation dumps, and the `docs/results/figs_nogipr/` figure set. Only the
tables above and the two OOF reports they cite are current.

**STANDING (user 2026-08-17): the default GRAPH GENERATION is `ctx6` — `MLGRAPH_NS=_ctx6`.** Same
target nodes as before plus a **6 Å context shell**; every path in `config.py` keys off the env var
(`C.GRAPH_NS`), so a driver launched WITHOUT it silently reads the retired base generation and exits
0 with a plausible-but-wrong number. Set it in the environment or at the top of the script
(`os.environ.setdefault("MLGRAPH_NS", "_ctx6")`), never rely on inheriting it.

**STANDING (user 2026-08-15): the default DATASET SPLIT is `agseq40`** — unchanged by ctx6, which
swapped the graphs and the weights, not the split. The DMS CV split is **antigen SEQUENCE IDENTITY
ONLY** — no iAlign IS-score
condition — at **40 % of the SHORTER antigen** (local BLOSUM62 SW), giving **12 clusters over the 22
DMS complexes** and a 5-fold that never splits an antigen. Built by
`data_prep/build_dms_antigen_seqid_clusters.py`, installed as `cache/dms_antigen_cluster.json`
(the previous FoldX `antigen40_cluster.tsv` map is kept at `cache/dms_antigen_cluster_oldsplit.json`).

**Why the old split was wrong:** its mmseqs clustering applied a BIDIRECTIONAL coverage constraint, so
an antigen split across folds whenever two structures resolved different slices of the same chain —
PD-L1 (Atezolizumab 99 aa vs Durvalumab/Avelumab 206/213 aa), EGFR (Cetuximab 613 aa vs Panitumumab
186 aa) and HER2 (both 6oge Fabs, absent from the FoldX antigen index). That is same-antigen leakage.
Audit: `analysis/audit_dms_seqid_clusters.py` — same-antigen-different-cluster cases **0**, and the
only name-crossing merge is EGFR+HER2 (real ERBB paralogy, id/short 0.445 over the full ectodomain).

| | agseq40 5-fold |
|---|---|
| fold 0 | Trastuzumab, Pertuzumab, Cetuximab, Panitumumab, Dupilumab |
| fold 1 | Pembrolizumab, Camrelizumab, Cemiplimab, Dostarlimab, anti-IL2 |
| fold 2 | Atezolizumab, Durvalumab, Avelumab, anti-HIV-gp41 |
| fold 3 | Bevacizumab, Adalimumab, Infliximab, Ipilimumab |
| fold 4 | Bamlanivimab, Tixagevimab, Ustekinumab, anti-GIPR |

**Where everything lives now (ctx6).** Weights → `runs/ctx6/`. Figures/reports →
`figures/agseq40_wcontext/` (`config.FIG_DIR` switches on `GRAPH_NS`; use it, never
`HERE/"figures"`). Benchmarks → `figures/agseq40_wcontext/bench_v2/`, with the repo-root `bench_v2`
a SYMLINK to it so every driver's `bench_v2/...` path still resolves — check `readlink bench_v2`
before touching either tree. The base generation's `runs/agseq40/` and `figures/agseq40/` no longer
exist (deleted 2026-08-28), so `FIG_DIR` with `MLGRAPH_NS` unset now points at a directory that is
not there: a driver that forgets the env var fails on a missing input instead of quietly reading
last generation's numbers.

**Selected epochs (ONE fixed epoch per member, all folds; `config.member_epochs(key)` reads them
from `figures/agseq40_wcontext/size_sweep/<sweep>/oof_report.json`, so never hardcode them):**

| member | run dir | `e_spearman` (bulk) | `e_ef` (enrichment) |
|---|---|---|---|
| `default_nu15` (d128×L4) | `runs/ctx6/l2rwsr_default_nu15_cv_f{0..4}_*` | **7** | 25 |
| `d128L12` | `runs/ctx6/l2rwsr_d128L12_cv_f{0..4}_*` | 0 | 22 |
| `d256L12` | `runs/ctx6/l2rwsr_d256L12_cv_f{0..4}_*` | 1 | 26 |
| `d384L12` | `runs/ctx6/l2rwsr_d384L12_cv_f{0..4}_*` | 1 | 4 |

Leak-free OOF over the 22 DMS antibodies (`figures/agseq40_wcontext/ensemble_oof/ensemble_report.json`):
4-member ensemble **avg per-ab ρ 0.5674** / all-variant 0.5826 · EF@10 (<−0.5) 1.87, (<−1) 2.43;
the `default_nu15` member alone 0.5450 / 0.5644 · EF 2.06, 1.72. The base generation's ensemble was
0.5572 / 0.5643, i.e. **the context shell bought ~+0.010 avg-ρ**.

**Every pre-ctx6 generation is GONE, not archived (user 2026-08-28).** `runs/agseq40/`,
`figures/agseq40/`, all 431 loose pre-generation run dirs and the whole `archive/` tree were deleted
outright — no tarball, no fallback. So there is exactly ONE set of weights in the repo
(`runs/ctx6/`) and exactly one figure tree (`figures/agseq40_wcontext/`). Anything that cannot be
rebuilt from those is not recoverable; the retired numbers quoted in this file are kept only as
prose, and a script that still globs an old path must be repointed or deleted, never resurrected.

**Traps that actually bit during the migration** — check these when adding any consumer: a missing
`MLGRAPH_NS=_ctx6` reads the retired base generation and exits 0; a stale file at an OLD path is read
silently and produces a plausible-but-wrong figure (this happened with `figures/topk_score/`,
`figures/ensemble_oof/`, `figures/pfepi_oof/`); an old EPOCH on new weights is equally silent
(`predict_l2rwsr_skempi` ran ep5/ep7 → pooled ρ 0.567 vs the then-correct 0.548); and
`predict_default_single.py` has no `--universe`, so pointing it at an external leaf silently scores
the DMS set instead. `analysis/verify_ctx6_predictions.py` is the gate for the first of these.

---

**CURRENT DEFAULT model (STANDING, user 2026-07-09; retrained on the agseq40 split 2026-08-14, then
on the ctx6 graphs 2026-08-17) = `l2rwsr`: nu15 distogram + no-ESM + IF(b+u) +
L2RW meta + λ=3 stab-tail ranking aux.** A **nu15 15-bin distogram head** (5 stab + 10 destab bins,
ΔΔG=0 hard edge; `data.label_mode=distribution`, `data.bin_scheme=nu15`, `model.n_classes=15`,
`train.loss=distribution_ce`, range [−4,8]) with **no ESM2** and the **ProteinMPNN IF logit, BOTH bound
& unbound**, trained with **L2RW meta-learning** (`train.use_metalearn=true`, `train.meta_method=l2rw`,
`train.meta_val_source=dms`) PLUS a **λ=3 stab-tail ranking aux loss** (`egnn.losses.masked_stab_rank_loss`;
`train.stab_rank_weight=3`, `stab_rank_thresh=-0.5`, `stab_rank_margin=0.1`, `stab_rank_neg_cap=20`).
Warm-started from the general-protein+SAbDab FoldX nu15 pretrain (ctx6: `runs/ctx6/gpnu15_ce_*/ep1.pt`),
then trained on **SAbDab FoldX** (`data.label_source=foldx`). Settings: `model.use_esm=false`,
`model.use_if=true`, `model.if_unbound=true`; base config `configs/phase2_foldx_ml.yaml`, launched by
`scripts/sbatch_ctx6_l2rwsr.sh` (λ=3 fixed there). Needs `cache/if_logits` (`build_if_logits.py`, both
bound & unbound). **Weights:** leak-free 5-fold OOF → `runs/ctx6/l2rwsr_default_nu15_cv_f{0..4}_*/`,
plus the three larger members in the table above. OOF eval uses ONE fixed epoch for all folds — ask
`config.member_epochs("e_spearman")` / `("e_ef")` rather than writing a number down, because the
selection differs per generation (ctx6 default_nu15 = **ep7 / ep25**; the retired base generation was
ep18 / ep8). **The single-mutation read-out that ships is the 4-member MEAN, not one backbone.**
EF-epoch selection has a **floor of >=ep1** (user 2026-08-14): ep0 IS the
warm-start pre-train, so it may not win EF, but every fine-tuned epoch is eligible
(`analysis/scratch_abieg_oof.py` MINEP default 1, `oof_size_sweep.py --min-ef-epoch`,
`bench/ablation_single_oof.MIN_EF_EPOCH`). **Why:** goal = raise bulk Spearman WITHOUT suppressing strong-stab
enrichment. Plain L2RW lifts bulk but kills EF; the λ=3 stab-rank aux (L2RW applies it to the real loss
AFTER reweighting) preserves/raises EF. vs no-ML baseline: bulk avg-ρ significantly up (paired Wilcoxon
p=2.4e-6), EF not hurt (McNemar ns). Evaluated in `figures/stabrank/` (ef_curves_l2rw_byEF,
spearman_violin, paired vs FT+sr, vs no-ML); judge bulk by AVERAGE per-antibody Spearman.

**MULTIPLE-mutation head DEFAULT (STANDING, user 2026-08-23) = distributional-ε PairformerEpi on the
DEFAULT MEMBER ONLY (d128×L4) — A SINGLE MODEL END TO END, no ensembling anywhere in the multi path:
the singles it composes AND the ε it composes them with both come from `default_nu15` alone**
(`-m jinddg.training.train_pairformer_epi --epi-output distogram`; eval `analysis/multi_epi_ens_ef.py`). This is the
one place the pipeline does NOT ensemble — the single-mutation read-out still ships the 4-member mean,
so "our model" means two different objects in the two tables and the distinction is load-bearing.
The ε is a RESIDUAL DISTOGRAM (not scalar): `--epi-output
distogram` trains a per-variant residual distribution (CE on binned `exp−Σŝ`, magnitude-reweighted, UNIFORM
15-bin over [−6,6]). **ε IS NOT ENSEMBLED (STANDING, user 2026-08-23 — SUPERSEDES the 2026-07-22 ε-ensemble default):
the ε head of the DEFAULT member (`default_nu15` = d128×L4) alone is deployed.** Prediction =
conv(DEFAULT-member single distograms) ⊛ r_M(default member) — the singles in the MULTI path are NOT
ensembled either (the single-mut read-out still is). **GOTCHA: `analysis/multi_epi_ens_ef.py --members`
narrows BOTH loops** (global `ENS` drives `per_member_singles()` AND the ε dict), and its CLI DEFAULT is the
full 4-member set, so any rerun WITHOUT `--members default_nu15` silently reproduces the retired
full-ensemble arm. Every manuscript multi panel comes from `scripts/sbatch_default_nu15_multi_dumps.sh`
(`--members default_nu15`); live leaf 0.38848/0.31485 = the paper numbers, `_ens_backup` 0.38161/0.28493 =
the full-ensemble arm. A head is still TRAINED on each
backbone (`sbatch_ctx6_pfepi.sh`), but the FULL 4-member arm (mean singles composed with each
member ε) was measured and HURT: SPID multi
avg-per-ab 0.382 / pooled 0.285 vs 0.388 / 0.315 for default-member-only, and on
the influenza landscapes 0.454 vs 0.557 (Methods_revised.md §2.4). Composition order (average residuals
before the convolution vs convolve per member then average) is indistinguishable on SPID (0.318 either
way), so this is a single-head choice, NOT a statement about composition order. **AGSEQ40 GENERATION (STANDING, user 2026-08-15): the ε folds are now the SAME 5-fold as the
singles — k=5, NOT the retired 9-fold LOO.** Under this split every backbone fold holds >=1 epistasis
antibody, so `build_epistasis_cv_folds.py` yields `k=5` with `cid_fold == cid_backbone_fold` (IDENTITY),
which is why `--fold $f` pairs directly with `l2rwsr_*_cv_f{f}` and the old hardcoded `BBFOLD` array is
gone. **Head ckpts (ctx6): the DEPLOYED one is `runs/ctx6/pfepiDIST_default_nu15_f{0-4}_*`**; heads are
still trained on the three larger backbones (`runs/ctx6/pfepiDIST_{d128L12,d256L12,d384L12}_f{0-4}_*`,
`scripts/sbatch_ctx6_pfepi.sh`) but none of them is in the shipped path. Shared e* per member from
`figures/agseq40_wcontext/pfepi_oof/oof_k5[_{member}].json` (**ctx6 default_nu15 e\* = 1**), selected by
`scripts/sbatch_ctx6_pfepi_oof.sh`. NOTE the run-name shape changed with the generation — base was
`pfepiDIST_f0`, ctx6 is `pfepiDIST_default_nu15_f0`; `multi_epi_ens_ef._build_eps_glob` accepts both, so a
wrong `--eps-prefix` finds nothing and dies rather than scoring the other generation. **Eval
invocation:** `MLGRAPH_NS=_ctx6 analysis/multi_epi_ens_ef.py --members default_nu15 --eps-prefix
ctx6/pfepiDIST --folds cache/epistasis_cv_bb_folds.json --oof-tag k5 --mode shared`.
**Result (ctx6, `figures/agseq40_wcontext/pfepi_oof/oof_k5.json`, e\*=1, 9 epistasis antibodies):**
n≥3 multi ρ avg **0.326** / all-variant **0.396** vs additive Σŝ 0.295 / 0.335; all-|M| combined avg
0.391 vs 0.362. **The ε gain is confined to n≥3** — on DOUBLES it ties additive (avg 0.427 vs 0.428,
all-variant 0.391 vs 0.395, Wilcoxon p=0.74), so the head buys nothing at n=2 and the honest claim is
about higher-order variants only. Per-antibody the wins are where additive is blind (Adalimumab
0.119→0.257, Trastuzumab 0.036→0.115) and it LOSES on Bamlanivimab (0.602→0.525) and anti-GIPR
(0.787→0.755); with n_ab=9 the paired Wilcoxon is ns (p=0.43), so report it as a per-antibody pattern,
not a significant aggregate win. (Base generation, for comparison: 0.317 / 0.386 vs 0.288 / 0.344.)
TWO usable scores: (1) **bulk/expectation = composed mean `E[ΔΔG]`** (user prioritizes bulk); (2) **stabilizer ENRICHMENT = composed tail-mass
`P[ΔΔG(M)<T]`**, gated to n≥3.
**HISTORY — the ε-ENSEMBLE was default 2026-07-22..2026-08-22, now SUPERSEDED (see the ε IS NOT ENSEMBLED
block above). Its case then was:** BULK Spearman up at every epoch
(MULTI ep1 pooled **0.412** vs 0.387, avg-per-ab **0.322** vs 0.269) + moderate-tail EF T<−0.5 pooled 1.238
vs 1.211. **TRADE-OFF (honest):** the SHARP stab tail EF T<−1 pooled DROPS (1.117 vs the single-ε 1.445) —
so for MAXIMUM sharp-stabilizer enrichment the single-default-ε head (prior default, `multi_dist_ens_ef.py`)
is still better; the ε-ensemble traded that for bulk — and on SPID/flu the 4-head average lost outright,
which is why the default is now the single d128×L4 head. **POOLED cross-antibody variant** = `pfepiADA`
(rank-only augDB) further lifts POOLED sharp-tail EF at avg/bulk cost. See memory `epi-head-ensemble-result`
+ `within-ab-epistasis-extrapolation-result` (prior single-ε default, failed ε-loss tweaks, augDB notes).
**RETIRED 2026-08-14 — the 9-fold leave-one-antibody-out ε set (`pfepiDIST9`, k9).** It existed because
the OLD split's k=4 gave only 4 held-out points (its fold 4 held no epistasis antibody). The agseq40
split spreads the 9 epistasis antibodies over all 5 folds, so k=5 is both the natural and the aligned
choice and the LOO variant is gone: `data_prep/build_epistasis_cv_folds_k9.py`,
`scripts/sbatch_pfepiDIST_ens_k9.sh` and `scripts/sbatch_pfepiDIST9_oof.sh` were archived in 2026-08
and DELETED with the rest of `archive/` on 2026-08-28. Do NOT reintroduce `--oof-tag k9` / `pfepiDIST9` /
`epistasis_cv_bb_folds_k9.json` — several consumers hardcoded them and each one silently pointed at a
missing or stale artifact until repointed. (Old-split k9 numbers, for the record: bulk pooled 0.420 /
avg-per-ab 0.319, EF T<−1 pooled 1.235.)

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
  `l2rwsr`; the per-arm `--set` overrides live in `scripts/sbatch_ctx6_l2rwsr.sh`). The older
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
Outputs land in `cache/` (all gitignored, regenerable). **Export `MLGRAPH_NS=_ctx6` for the whole
chain** — it namespaces every cache (`cache/graphs_ctx6/`, …), so a step run without it writes into
the retired base generation's caches and the next step reads a mixture without complaining. Run in
this order; rerun the whole chain after FoldX data changes:

```bash
export MLGRAPH_NS=_ctx6                          # the DEFAULT generation; never omit it
python -m jinddg.data_prep.prepare_graphs --procs 16 [--force] [--sat|--no-sat]
python -m jinddg.data_prep.build_dms_eval_graphs
python -m jinddg.data_prep.dms_mapping --verbose
python -m jinddg.data_prep.splits
# continuous-ΔΔG targets (needed by reg + distribution label modes = every current model)
python -m jinddg.data_prep.build_binary_labels --reg    # cache/graphs_reg  (--reg is its ONLY mode now)
python -m jinddg.data_prep.dms_mapping --reg            # cache/dms_labels_reg.json
python -m jinddg.data_prep.build_if_logits              # cache/if_logits (bound + unbound; default model)
# then train: see scripts/sbatch_ctx6_l2rwsr.sh for the full default-arm --set list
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

## Substitution-type nu15 REFERENCE distribution (2026-08-18)

`analysis/build_wtmt_ref_dist.py` builds a `(20, 20, 15)` background distribution
`ref[WT_aa, MUT_aa, nu15_bin]` — the default model's own prior for each substitution type —
by running the 4-member ctx6 ensemble over the whole FoldX distillation set and summing the
predicted 15-bin distributions per (WT, MUT), then L1-normalising. **Three variants from one
forward pass:** `ab` (antibody-side target nodes), `ag` (antigen-side), `all` (pooled).
The WT→WT diagonal is structurally empty (the WT self-column is zeroed before accumulation —
it was never supervised). Cells = **ALL non-WT cells**; the FoldX `mask` is deliberately NOT
applied (`count_masked` reports what it would have kept, as a diagnostic only).

- **Universe = `split.json["train"]` (4964 cids), NOT the graph-cache glob (4971).** The extra 7
  are `EXCLUDE_CIDS` (4, no `if_logits`) + the 3 locally-built label-less DMS complexes.
- **Per-complex checkpoint routing.** Each complex is scored by ONE fold, `f*(X) = argmin_f max{
  seqid(ag(X), ag(A)) : A ∈ metaval(f) }` where `metaval(f)` = the 22 DMS complexes minus fold f's
  holdout = exactly what fold f's model saw as EXPERIMENTAL supervision (L2RW probe + epoch
  selection). This resolves to "the fold that held out X's nearest DMS antigen". **It does NOT make
  X out-of-sample w.r.t. FoldX** — all 4964 are in every member's FoldX training set
  (`train_cids = list(split["train"])`); it only keeps the meta-reweighter away from similar
  antigens' DMS cells. Swappable via `--fold-rule` (the `[4964×5]` score matrix is dumped, so a
  rule change costs stage `folds` + stage `predict`, never re-alignment).
- Stages: `--stage {agseq,seqid,folds,predict,accumulate,verify,figures,all}`; `MLGRAPH_NS=_ctx6`
  is pinned INSIDE the script (never inherited). `--profile-target R,W` draws per-WT 15-bin
  profile grids into those AAs. GPU pass = `scripts/sbatch_wtmt_ref.sh` (4-shard
  array). `--limit N` namespaces every artifact with `_limN` so a smoke run can't be reused.
- Besides `prior`, the tensor carries `expected_ddg`, `tail05`, and the SPREAD: `var`/`sd` plus the
  law-of-total-variance split `var_within` (the model's own per-cell uncertainty) / `var_between`
  (position-to-position heterogeneity) / `var_between_frac`. Measured: SD median 1.125, and SD
  correlates with E at ρ=0.879 — the SD map mostly restates the mean map, so the informative
  object is `var_between_frac` (median 0.266, i.e. ~3/4 of the spread is model uncertainty).
- Artifacts: `cache/wtmt_ref_{agseq,seqid,folds,nu15}_ctx6.pt`, raw per-complex dumps
  `cache/wtmt_ref_raw_ctx6/<cid>.pt` (`prob` = 4-member mean + `prob_members` `[4,n_core,20,15]`
  f32, 2.0 GB), figures/report `figures/agseq40_wcontext/wtmt_ref/`.
- **Verified 2026-08-18** (13/13 gates, `report.json`): 338,464 target nodes (171,393 ab /
  167,071 ag), all 380 substitution types populated in all three variants, fold histogram
  [530, 814, 929, 1267, 1424]. The load-bearing self-test: the **19 DMS complexes that are
  themselves in `split["train"]` must each route to their OWN DMS fold** — an inverted rule, a
  transposed `S`, or a fold-set mixup all die there. The seq-id path is regression-tested against
  the 231 pairs in `cache/dms_antigen_seqid_pairs.tsv` (max|Δ| = 0). E[ΔΔG] vs BLOSUM62
  Spearman −0.392 (negative = conservative substitutions cost less); ab vs ag mean TV 0.126.
