# Jin-ddG

## What it predicts

Jin-ddG predicts the change in antibody–antigen binding free energy (**ΔΔG**) caused by mutating
the antibody. From one complex structure it scores every substitution at every interface residue
in a single forward pass — a full saturation scan — and it scores whole multi-mutation variants.

Every prediction is a **distribution** over ΔΔG rather than a point estimate, which gives two
read-outs:

| read-out | column | what it is for |
|---|---|---|
| `E[ΔΔG]` | `pred_ddg` | ranking by expected effect; the model's correlation read-out |
| `E[ΔΔG < T]` | `e_ddg_lt_-0.1` | **picking stabilizers**; the model's selection read-out |

Both are kcal/mol and more negative is more stabilizing.

## Install


### 1. Clone

The Pairformer blocks are a submodule, so clone recursively:

```bash
git clone --recurse-submodules git@github.com:CSSB-SNU/Jin-ddG.git
cd Jin-ddG
```

### 2. Install the environment with [pixi](https://pixi.sh)

```bash
export PATH="$HOME/.pixi/bin:$PATH"
CONDA_OVERRIDE_CUDA=12.0 pixi install 
```


Almost all of that is the PyTorch CUDA runtime — libtorch, MAGMA, cuDNN, cuBLAS, NCCL and Triton
alone are 2.8 GB of the 3.7 — so the environment cannot be made much smaller while keeping GPU
support. Install onto local disk if you can, and if the checkout must live on NFS, point
`PIXI_CACHE_DIR` at a local path.

**A lab does not need one copy per person.** Nothing is written to the environment at scoring
time, so one shared read-only checkout serves everyone: install it once, then call that
environment's interpreter directly instead of going through `pixi run`.

```bash
/shared/path/Jin-ddG/.pixi/envs/default/bin/python /shared/path/Jin-ddG/score.py --pdbfile ...
```

**Every command below runs inside that environment.** Either prefix with `pixi run`:

```bash
pixi run --manifest-path /path/to/Jin-ddG/pixi.toml python score.py ...
```

or enter it once with `pixi shell`. A bare `python score.py` uses whatever Python is on `PATH` and
will fail on imports.

### 3. Get the ProteinMPNN weights

They supply the inverse-folding node feature and are **read at inference time, on every run** —
this is not a one-off setup step. They are not redistributed here:

```bash
git clone https://github.com/dauparas/ProteinMPNN
export JINDDG_MPNN_REPO=$PWD/ProteinMPNN
```

`JINDDG_MPNN_REPO` must be exported in **every shell and every batch job** that scores. Without
it the package looks for `./ProteinMPNN` next to the repository and otherwise fails with a message
naming the file it wanted. The file actually loaded is
`soluble_model_weights/v_48_020.pt`, which the run echoes as
`[if] ProteinMPNN v_48_020 loaded on cuda (k=48, augment_eps=0)`.

### 4. Get the model weights

The weights are **not in this repository** — they are ~600 MB and are published separately on
Zenodo.

<!-- Zenodo DOI and download URL: fill in at release. -->

Unpack them so they land in `ckpt/` **next to `score.py`**:

```bash
cd /path/to/Jin-ddG
tar xzf jinddg-weights.tar.gz        # unpacks into ckpt/
```

That is the directory the defaults are anchored to, and it must end up holding exactly:

```
ckpt/single_mut/d128L4/fold{0..4}.pt     the single-mutation ensemble: 4 members x 5 folds,
ckpt/single_mut/d128L12/fold{0..4}.pt    one fixed epoch each. Scoring averages all 20 of
ckpt/single_mut/d256L12/fold{0..4}.pt    their predicted distributions -- that mean IS the
ckpt/single_mut/d384L12/fold{0..4}.pt    single-mutation read-out.
ckpt/multi_mut/fold{0..4}.pt             the epsilon (epistasis) head, used only with --multi_mut
ckpt/MANIFEST.json                       epoch, byte size and sha256 of all 25 files (tracked in git)
```

**To keep 600 MB off an NFS home, or to share one copy across checkouts and pipeline jobs, set
`JINDDG_CKPT_DIR`** to the directory holding `single_mut/`, `multi_mut/` and `MANIFEST.json`:

```bash
export JINDDG_CKPT_DIR=/scratch/$USER/jinddg_ckpt
```

It overrides the default for all three weight flags at once.

### 5. Verify the download

A partial unpack is the one failure that does **not** announce itself: scoring averages however
many checkpoints it finds, so 12 of 20 produces a plausible, wrong number. Check before you trust
anything:

```bash
pixi run python score.py --verify_weights
```

```
[verify] 25/25 checkpoints match /path/to/Jin-ddG/ckpt/MANIFEST.json
```

Anything other than `25/25` means a broken download — the command names every missing or corrupt
file and exits non-zero. Checkpoints are unpickled on load, so this also matters for provenance:
run it before the first scoring run, and only on an archive from the Zenodo record.

Scoring itself refuses an obviously partial set (it compares the number of checkpoints found
against the manifest) and loads each one strictly, so a file that is not the model it claims to be
fails instead of scoring with randomly initialised weights. Neither check replaces `--verify_weights`,
which is the only one that reads the actual bytes.

## Scoring

### Quick start — and the install acceptance test

PDB 1A2Y is the D1.3 Fv bound to hen egg-white lysozyme (D18A mutant): chain A is the light chain,
B the heavy chain, C the antigen.

```bash
curl -O https://files.rcsb.org/download/1A2Y.pdb
pixi run python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C --out ddg.csv
```

```
[if] ProteinMPNN v_48_020 loaded on cuda (k=48, augment_eps=0)
[score] 1A2Y: 57 interface targets (+84 context), 591 edges, 57 residues at the interface
[score] single member: d128L12/fold0.pt
...                                      (one line per checkpoint, 20 in all)
[score] 20 checkpoints averaged; bin scheme ddg15 (15 bins)
[score] wrote ddg.csv  (1083 substitutions over 57 residues)
```

**Treat this as the acceptance test.** A correct install reproduces every number in that log —
`57 interface targets`, `591 edges`, `20 checkpoints averaged`, `1083 substitutions` — and these
first rows:

```
chain,position,wt_aa,mt_aa,pred_ddg,side,e_ddg_lt_-0.1
A,30,H,A,0.7174,ab,-0.0338
A,30,H,C,0.6457,ab,-0.0358
A,30,H,D,0.8710,ab,-0.0323
```

Expect agreement to **3 decimal places, not 4**: CUDA's `index_add_` is non-deterministic, so one
or two of the 1083 rows drift in the last digit between runs and between CPU and GPU. A different
checkpoint count means a broken download (step 5); a different residue or edge count means the
chain ids are wrong.

A full scan takes **~4 s on an A6000**, almost all of it loading 20 checkpoints and ProteinMPNN.

### Choosing the chains

The chain ids are the one input you have to get right, and a wrong-but-valid choice produces
numbers rather than an error. Any chain you do **not** name is excluded from the interface graph
*and* from the ProteinMPNN input, so the choice changes the predictions.

```bash
grep ^COMPND 1A2Y.pdb                            # what each chain is
awk '/^ATOM/ && substr($0,13,4)==" CA " {print substr($0,22,1)}' 1A2Y.pdb | uniq -c
```

The first prints the molecule names per chain; the second gives residue counts, where an Fv shows
as two chains of ~110–120 residues. Name the antibody chains (usually VH and VL) in `--ab_chains`
and the antigen in `--ag_chains`. If the file holds two copies of the complex, name **one** copy.

### Input requirements

- **PDB format only** — mmCIF is not read. Convert first.
- **Single-character chain ids.**
- **No insertion codes.** Residues are keyed by (chain, residue number), so `H100` and `H100A`
  would merge. Kabat and Chothia numbering put insertion codes in CDR-H3, so `score.py` refuses
  such a file rather than scoring a residue that does not exist. Renumber sequentially first
  (e.g. `pdb_reres` from pdb-tools) and map the output positions back yourself.
- **`ATOM` records of the 20 standard residues only.** `HETATM` is skipped, so selenomethionine
  (MSE) and other modified residues vanish from both the graph and the ProteinMPNN sequence —
  convert MSE to MET first. Hydrogens are dropped; the first altloc of each atom is kept.
- `chain` and `position` in the output are the **input file's own** chain id and residue number.

### Which residues get scored

Not every CDR residue. Targets are the residues passing the interface rule the model was trained
on — a heavy atom within 6 Å across the interface, or Cα within 10 Å. The `(+84 context)` in the
log is a 6 Å shell that informs the prediction but is never scored, and a CDR residue that does
not contact the antigen is simply absent from the table.

To force a specific residue in, name it chain-qualified in `--multi_mut` (see below); it is added
to the target set with all 19 of its substitutions. Doing so adds graph edges, so the other rows
shift slightly — a table from a plain run is not byte-identical to one from a `--multi_mut` run.

### Arguments

| flag | default | meaning |
|---|---|---|
| `--pdbfile` | required | the antibody–antigen complex |
| `--ab_chains` / `--ag_chains` | required | chain ids per side, e.g. `H,L` and `A` |
| `--out` | `ddg.csv` | per-substitution table, relative to the working directory |
| `--antibody_only` | off | keep antibody-side rows only |
| `--stab_thresh` | `-0.1` | thresholds `T` for `E[ΔΔG < T]`; one column per value |
| `--device` | `cuda` if available | `cuda`, `cuda:N` or `cpu` |
| `--verify_weights` | off | sha256 the checkpoints against `MANIFEST.json` and exit |
| `--single_ddG_weights` | all 20 members | checkpoints to average; globs accepted |
| `--multi_mut` | — | a variant to score, repeatable |
| `--multi_ddG_weights` | — | the epistasis head; enables the epistasis term |
| `--multi_single_weights` | `d128L4` × 5 folds | the singles a *variant* is composed from |
| `--multi_out` | `<out stem>_multi.csv` | per-variant table |

On a multi-GPU node the default is device 0; pin with `CUDA_VISIBLE_DEVICES` or `--device cuda:N`.
`--device cpu` is supported and costs little here (~6.8 s vs ~4.1 s for 1A2Y), agreeing with the
GPU to the last printed decimal.

### Output

One row per (residue, target amino acid). The wild-type self-substitution is never emitted.

```
chain,position,wt_aa,mt_aa,pred_ddg,side,e_ddg_lt_-0.1
A,30,H,A,0.7174,ab,-0.0338
```

- `pred_ddg` — `E[ΔΔG]`, the mean of the whole predicted distribution, kcal/mol.
- `e_ddg_lt_-0.1` — the **partial** expectation `E[ΔΔG < T] = Σ_{c < T} p·c` over the bins below
  `T`. Also kcal/mol, **not** a probability. It is bounded above by 0, and exactly `0.0` means no
  predicted mass below `T` at all. It falls as either more mass moves below `T` or that mass sits
  further below it.
- `side` — `ab` or `ag`. **The default table contains both sides.** The model was validated on
  antibody mutations, so treat antigen-side rows as exploratory; pass `--antibody_only` or filter
  `side == "ab"` for design.

The column name follows the threshold: `--stab_thresh -0.1 -0.5` gives `e_ddg_lt_-0.1` and
`e_ddg_lt_-0.5`.

### Ranking candidates

Sort **ascending on the stabilizer column** — most negative first:

```bash
(head -1 ddg.csv; tail -n +2 ddg.csv | sort -t, -k7,7g) | head -20
```

That column is the score the model's own stabilizer-enrichment and top-k evaluation uses;
`pred_ddg` is the bulk read-out judged by per-antibody Spearman. **The two orderings disagree** —
pick one deliberately rather than sorting by whichever is handy.

### A note on the stabilizer thresholds

The sum runs over bins whose *centre* is below `T`, so it steps at the centres rather than varying
continuously. The stabilizing centres are **−0.39, −0.18, −0.05**, so the default `T = −0.1`
selects two bins, any `T` in `(−0.18, −0.05]` gives a byte-identical single-substitution column,
and any `T` at or below −0.39 selects none and reports 0 everywhere. `score.py` warns in the last
case. Thresholds separate more finely for a variant, where the convolution spreads mass across a
fine grid.

### Multiple mutations

Give a variant as `<WT><position><MT>` tokens joined by `_`, chain-qualified when a position is
ambiguous. Without `--multi_ddG_weights` the variant is scored as independent mutations.

```bash
pixi run python score.py --pdbfile 1A2Y.pdb --ab_chains A,B --ag_chains C \
    --multi_ddG_weights ckpt/multi_mut/fold0.pt \
    --multi_mut A:H30A_A:Y32A_A:Y50A
```

```
variant,n_mut,additive_ddg,pred_ddg,e_ddg_lt_-0.1
A:H30A_A:Y32A_A:Y50A,3,3.2357,2.8535,-0.5071
```

`additive_ddg` is reported beside `pred_ddg` so the size of the epistasis term is visible. Three
things about this table are easy to misread:

- **It is a different model from the table above.** The multi-mutation read-out is the `d128L4`
  member alone, end to end: the singles a variant is composed from and the epsilon that composes
  them both come from that one member, whereas the per-substitution table is the 20-checkpoint
  ensemble. So `additive_ddg` is **not** the sum of the variant's rows in `ddg.csv`. That is the
  deployed decomposition — pristine backbone singles ⊛ the epsilon residual — and it is what the
  reported multi-mutation numbers were measured with. `--multi_single_weights` overrides it.
- **The epsilon head is for |M| ≥ 2**, and it only improves on the additive baseline at n ≥ 3; at
  n = 2 it ties. For a single substitution, drop `--multi_ddG_weights` and read the
  per-substitution table instead — `score.py` warns if you do not. Variants are bounded at
  |M| ≤ 9, the range the head was trained and evaluated on.
- **`e_ddg_lt_*` is much larger here than for a single substitution.** The epsilon residual lives
  on a coarse uniform grid over [−6, 6], so convolving it broadens the variant's distribution. The
  mean is barely moved; the stabilizing partial expectation is. Compare values only within a table.

The wild-type letter in each token is checked against the structure, so a mis-numbered spec fails
instead of scoring the wrong residue — the cheap way to confirm your numbering before a batch:

```
B:30 is T in the structure, not H -- check the numbering of your mutation spec.
```

### Running it on a Slurm cluster

`run.slurm` wraps the scheduler call and the environment:

```bash
bash run.slurm score --pdbfile complex.pdb --ab_chains H,L --ag_chains A --out ddg.csv
```

It passes every flag through to `score.py`. For a batch job, note that the job shell inherits
neither your `cd` nor your exports, so use absolute paths and set both variables:

```bash
#!/bin/bash
#SBATCH -p gpu --gres=gpu:1 -c 4 --mem=16G -t 00:30:00
export PATH="$HOME/.pixi/bin:$PATH"
export JINDDG_MPNN_REPO=/path/to/ProteinMPNN
export JINDDG_CKPT_DIR=/scratch/$USER/jinddg_ckpt     # optional
pixi run --manifest-path /path/to/Jin-ddG/pixi.toml \
  python /path/to/Jin-ddG/score.py \
    --pdbfile /abs/path/complex.pdb --ab_chains H,L --ag_chains A \
    --out /abs/path/out/complex.csv
```

One GPU and 16 GB is enough for any interface.

### Scoring many structures

**There is no batch mode.** One process scores one `--pdbfile`; the model is loaded inside the
scoring call, so every structure pays for 20 checkpoint loads plus a ProteinMPNN load. For 1A2Y
that fixed cost dominates the ~4 s run. There is no `--pdblist` and no supported importable entry
point for reusing a loaded model across structures.

So a pipeline runs one job per structure, which parallelises cleanly as a job array:

```bash
#SBATCH --array=1-100%8
pdb=$(sed -n "${SLURM_ARRAY_TASK_ID}p" pdblist.txt)
pixi run --manifest-path /path/to/Jin-ddG/pixi.toml python /path/to/Jin-ddG/score.py \
  --pdbfile "$pdb" --ab_chains H,L --ag_chains A \
  --out "/abs/path/out/$(basename "$pdb" .pdb).csv"
```

Give each structure its own `--out`; the default `ddg.csv` is relative to the working directory, so
concurrent jobs in one directory overwrite each other. Keep the concurrency limit (`%8` above)
within your share of the queue.

### Not supported

- **Insertions and deletions** — substitutions only.
- **Non-antibody protein–protein complexes** — the code will run and produce numbers, but they are
  outside the domain the model was trained and validated on.
- **Per-prediction uncertainty** — the distribution's spread is not calibrated as a confidence.
- **In-process batch scoring** — see above.
- **mmCIF input**, insertion codes, and multi-character chain ids.

### When it fails

Every failure is a message on stderr and a non-zero exit, so `set -e` is enough for a wrapper to
branch on.

| message | cause | fix |
|---|---|---|
| `nothing matches '.../ckpt/single_mut/*/fold*.pt'` | weights not unpacked | install step 4, or set `JINDDG_CKPT_DIR` |
| `found N single-mutation checkpoints ... MANIFEST.json lists 20` | partial unpack | re-extract, then `--verify_weights` |
| `Error(s) in loading state_dict` | a checkpoint is corrupt or not this model | re-download, then `--verify_weights` |
| `members disagree on bin_scheme` | checkpoints from different generations mixed | unpack one archive, not two |
| `no MANIFEST.json under ...` | `--verify_weights` pointed at the wrong directory | check `JINDDG_CKPT_DIR` |
| `ProteinMPNN weights not found at ...` | `JINDDG_MPNN_REPO` unset in this shell or job | install step 3 |
| `no such file` | wrong `--pdbfile` path | — |
| `no standard-residue ATOM records read` | mmCIF, or an all-`HETATM` file | convert to PDB |
| `carries an insertion code` | Kabat/Chothia numbering | renumber sequentially |
| `--ab_chains and --ag_chains overlap` | a chain named on both sides | — |
| `B:30 is T in the structure, not H` | `--multi_mut` numbering does not match the file | check the spec against the structure |
| `[score] warning: ... at or below the lowest bin centre` | `--stab_thresh` below −0.39 | the column is 0 everywhere; raise `T` |

## Training

The shipped recipe lives in `configs/{data,model,train,wandb}.yaml`, so a plain run needs no
`--config`; per-run tweaks go through `--set`. Both trainers run as modules from the repository
root.

The single-mutation model is trained in two stages, with the held-out antigen-cluster CV fold
given by `train.cv_fold`:

```bash
# 1. pretrain on SAbDab + general-protein FoldX saturation
pixi run python -m jinddg.train.train_model_single_mut --run-name pretrain_f0 \
    --set data.label_source=foldx+gp --set train.cv_fold=0

# 2. fine-tune on SAbDab alone, L2RW-reweighted against DMS
pixi run python -m jinddg.train.train_model_single_mut --run-name single_f0 \
    --set train.cv_fold=0 --set train.init_ckpt=runs/pretrain_f0_<ts>/ep1.pt
```

The multi-mutation epsilon head trains on a **frozen** single-mutation backbone:

```bash
pixi run python -m jinddg.train.train_model_multi_mut --fold 0 \
    --init-ckpt runs/single_f0_<ts>/ep5.pt --run-name epsilon_f0 \
    --epi-output distogram --epi-reweight 3 --save-epoch-ckpts --max-l 900
```

The released ensemble is four encoder sizes, and **each uses different epochs in both stages** —
the encoders are the `members` block of `configs/model.yaml`, the epochs the `member_epochs` block
of `configs/train.yaml`:

| member | dim | layers | pretrain (warm-start from) | fine-tune (deployed) |
|---|---|---|---|---|
| `d128L4` (the default member) | 128 | 4 | ep1 | **ep5** |
| `d128L12` | 128 | 12 | ep0 | ep1 |
| `d256L12` | 256 | 12 | ep0 | ep1 |
| `d384L12` | 384 | 12 | ep0 | ep1 |
| epsilon head (on the frozen `d128L4`) | — | — | — | ep1 |

Both stages run the same fixed `epochs: 30` schedule; the numbers above are the epochs the
release takes out of it. They are not interchangeable — the small default member warm-starts one
epoch later and peaks four epochs later than the three deeper ones, which are deployed straight
out of their first fine-tune epoch. `ckpt/MANIFEST.json` records the fine-tune epoch per file and
`score.py --verify_weights` checks that the two still agree, so a retrained member with a stale
epoch is caught rather than scored.

**Both trainers run a fixed schedule and select nothing.** They train for exactly `train.epochs`
(`--epochs` for the epsilon head), write `ep{e}.pt` every epoch and the per-epoch metrics to
`history.json`, and stop. There is no `best.pt` and no early stopping, because the deployed epoch
is not a quantity the trainer can see: it is chosen afterwards, one epoch per member, from the
leak-free out-of-fold curves. The metrics printed each epoch — including the held-out fold — are a
record of the run, not a criterion applied to it.

Evaluate a given epoch against the DMS measurements with
`pixi run python -m jinddg.evaluation.eval_dms --ckpt runs/<run>/ep5.pt`.

> **Training needs prepared caches that are not in this repository yet.** Both trainers read
> finished caches (`cache/graphs_reg`, `cache/dms_graphs`, `cache/dms_labels_reg.json`,
> `cache/split.json`, `cache/if_logits`, `cache/dms_antigen_cluster.json`,
> `cache/leakfree_pretrain/fold*.json`). The code that builds them from raw FoldX/DMS input, and
> the caches themselves, will be released after publication. **Scoring needs none of it** —
> `score.py` featurises a PDB file on its own, which is why it is the only part of this package
> that works from a plain release checkout.

Point the package at your data roots with environment variables or a gitignored
`configs/local.yaml`; the package itself carries no absolute paths. The relevant ones are
`MLDDG_CACHE` (the prepared caches), `MLDDG_FOLDX` (the raw FoldX tree) and `JINDDG_MPNN_REPO`.

Set `MLGRAPH_NS=_ctx6` for anything that touches the caches — it namespaces every cache directory,
and the shipped model was trained on that generation.

## Repository layout

```
score.py                            PDB -> ΔΔG table, self-contained inference
run.slurm                           scheduler wrapper: score | smoke | train | eval
configs/                            the shipped recipe, one file per domain
jinddg/config.py                    paths, namespaces, the YAML loader and its schema
jinddg/dataset.py                   graph loading, collation, ProteinMPNN features
jinddg/model/model_single_mut.py    the EGNN (single mutations)
jinddg/model/model_multi_mut.py     the PairformerEpi epsilon head (multi mutations)
jinddg/train/                       the two trainers, the loss, the L2RW reweighter
jinddg/evaluation/                  the DMS evaluators and the multi-mutation data layer
ckpt/MANIFEST.json                  epoch, size and sha256 of the released weights
```

## Model summary

| | single mutation | multiple mutations |
|---|---|---|
| architecture | EGNN over the interface residue graph + a 6 Å context shell | PairformerEpi residual on a frozen EGNN backbone |
| node features | AA identity, side, ProteinMPNN inverse-folding log-probs (bound **and** unbound) | inherited from the backbone |
| head | 15-bin ΔΔG distogram per (residue, target AA) | 15-bin residual distogram per variant |
| training signal | FoldX saturation ΔΔG, L2RW-reweighted against DMS | DMS variants with \|M\| ≥ 2 |
| read-out | mean of 4 members × 5 folds | the `d128L4` member alone, end to end |

Bins are `ddg15`: widths grow geometrically outward from a hard ΔΔG = 0 edge, by a factor of 1.6
over three stabilizing bins and 1.2 over twelve destabilizing ones, starting from 0.10 kcal/mol on
each side. Nothing in the output discretisation is fitted to the data the model is scored on.

## Citation

<!-- Fill in once the paper is out. -->
